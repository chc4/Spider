//! Merges a loop into the loop around it when both begin at the same place.
//!
//! ```text
//! do { do { BODY } while p; REST } while q
//! do { BODY; if p { again = path 1 } else { REST; again = q ? path 1 : path 0 } } while again
//! ```
//!
//! With nothing in front of the inner loop, the jumps back of both go to the start of `BODY`. Restructuring
//! jumps gives one loop for each place that they go back to, so the second form is the one it gives.
//!
//! Nothing is in front when the inner loop starts with values that the outer one carries. One that it starts
//! with and never reads does not count.

use alloc::sync::Arc;

use hashbrown::HashSet;
use parking_lot::Mutex;

use ir_graph::{
	Link, Node,
	operation::{
		Identity,
		integer::{CompareOperation, CompareOperator, Type},
	},
	region::{Match, Repeat},
	tracer::identity_source,
};

use crate::{
	analysis::kinds::is_path,
	simplify::{known_bits::Simplified, path_numbering::reads_carry},
};

/// What the inner loop starts a carry with.
enum Start {
	/// This carry of the outer loop.
	Carry(u16),
	/// A constant that no round reads.
	Unread(Node),
}

/// The nodes of a region that `links` need, and the arguments, without what `except` needs.
fn reached(nodes: &[Node], mut links: Vec<Link>, except: u32) -> (HashSet<u32>, HashSet<u16>) {
	let mut found = HashSet::new();
	let mut arguments = HashSet::new();

	while let Some(Link(id, port)) = links.pop() {
		if id == Repeat::ARGUMENTS_ID {
			arguments.insert(port);
		}
		if found.insert(id) && id != except {
			nodes[usize::try_from(id).unwrap()].for_each_outer(|link| links.push(link));
		}
	}

	(found, arguments)
}

/// The results of a loop's body, and then its condition.
fn results(repeat: &Repeat) -> Vec<Link> {
	let results = repeat.results();

	results.sources.iter().copied().chain([results.condition]).collect()
}

/// Adds a match on whether a loop with this condition goes on, which is a path or an integer that is not 0.
fn add_match(nodes: &mut Vec<Node>, condition: Link, is_on_path: bool, create: impl FnOnce(Link) -> Arc<Mutex<Match>>) -> u32 {
	let condition = if is_on_path {
		condition
	} else {
		let zero = Node::add_i32_into(nodes, 0);

		CompareOperation::add_into(nodes, condition, zero, Type::I32, CompareOperator::NotEqual)
	};
	let matcher = create(condition);

	matcher.lock().is_on_path = is_on_path;
	nodes.push(Node::Match(matcher));

	u32::try_from(nodes.len() - 1).unwrap()
}

/// Where the merged loop carries what the outer one does.
struct Carries {
	/// The carries of the outer loop that are apart from those of the inner one, after which they come.
	apart: Vec<u16>,
	/// The carry of the merged loop for each one of the outer loop.
	places: Vec<u16>,
}

impl Carries {
	/// The inner loop goes on with a carry that it starts with, so there is one for both unless `read`, the
	/// carries read after the inner loop, has it.
	fn new(count: u16, starts: &[Start], read: &HashSet<u16>) -> Self {
		let mut apart = Vec::new();
		let places = (0..count).map(|carry| {
			let taken = starts.iter().position(|start| matches!(*start, Start::Carry(taken) if taken == carry));

			if let Some(taken) = taken && !read.contains(&carry) {
				taken
			} else {
				apart.push(carry);

				starts.len() + apart.len() - 1
			}
		});
		let places = places.map(|place| u16::try_from(place).expect("a match gives all of them")).collect();

		Self { apart, places }
	}
}

/// What `inner`, at a node of the body of `outer`, starts its carries with, if nothing is in front of it.
fn starts(outer: &Repeat, inner: &Repeat) -> Option<Vec<Start>> {
	(0..)
		.zip(&inner.arguments)
		.map(|(port, &argument)| {
			let argument = identity_source(&outer.nodes, argument);

			match &outer.nodes[usize::try_from(argument.0).unwrap()] {
				Node::RepeatArguments(_) => Some(Start::Carry(argument.1)),
				constant @ (Node::I32(_) | Node::Path(_)) if !reads_carry(inner, port) => {
					Some(Start::Unread(constant.duplicate_operation()))
				}
				_ => None,
			}
		})
		.collect()
}

fn passed(sources: impl Iterator<Item = Link>) -> Node {
	Node::Identity(Identity { sources: sources.collect() })
}

/// Copies the nodes of a loop's body that its results need to the end of `target`, with `arguments` for the
/// body's: the copies of its results and of its condition. In place of what `replaced` gives, by its node,
/// come the links with it.
fn copy_body(target: &mut Vec<Node>, repeat: &Repeat, arguments: &[Link], replaced: Option<(u32, &[Link])>) -> (Vec<Link>, Link) {
	let offset = u32::try_from(target.len()).unwrap();
	let replaced = replaced.unwrap_or((Repeat::ARGUMENTS_ID, arguments));
	let (needed, _) = reached(&repeat.nodes, results(repeat), replaced.0);

	for (id, node) in (0..).zip(&repeat.nodes) {
		target.push(if id == replaced.0 {
			passed(replaced.1.iter().copied())
		} else if id == Repeat::ARGUMENTS_ID {
			passed(arguments.iter().copied())
		} else if needed.contains(&id) {
			let mut copy = node.duplicate_operation();

			copy.for_each_mut_outer(|link| link.0 += offset);

			copy
		} else {
			// The copies keep the distances between them.
			Node::Null
		});
	}

	let copied = |link: Link| Link(link.0 + offset, link.1);

	let results = repeat.results();

	(results.sources.iter().copied().map(copied).collect(), copied(results.condition))
}

/// The loop that does what `outer` and `inner` do, which is at node `id` of the other's body.
fn merged(
	outer: &Repeat,
	(id, inner): (u32, &Repeat),
	starts: &[Start],
	carries: &Carries,
	arguments: Vec<Link>,
	[inner_is_on_path, outer_is_on_path]: [bool; 2],
) -> Arc<Mutex<Repeat>> {
	let (inner_count, count) = (inner.argument_count(), u16::try_from(arguments.len()).unwrap());
	let ports = |node: u32| move |port: u16| Link(node, port);

	Repeat::create(arguments, |nodes, carried| {
		let taken: Vec<Link> = (0..inner_count).map(ports(carried)).collect();
		let (given, goes_on) = copy_body(nodes, inner, &taken, None);
		// A branch gets what the round gives, and then the carries that are apart.
		let arguments = given.into_iter().chain((inner_count..count).map(ports(carried))).collect();
		let rest = |nodes: &mut Vec<Node>, arguments: u32| {
			let given: Vec<Link> = (0..inner_count).map(ports(arguments)).collect();
			let around: Vec<Link> = carries.places.iter().copied().map(ports(arguments)).collect();
			let (results, goes_on) = copy_body(nodes, outer, &around, Some((id, &given)));
			let again = if outer_is_on_path {
				goes_on
			} else {
				let path = |path: u16| move |nodes: &mut Vec<Node>, _| vec![Node::add_path_into(nodes, Some(path))];

				Link(add_match(nodes, goes_on, false, |goes_on| Match::create_if(Vec::new(), goes_on, path(0), path(1))), 0)
			};
			let next = starts.iter().zip(&given).map(|(start, &given)| match *start {
				Start::Carry(carry) => results[usize::from(carry)],
				Start::Unread(_) => given,
			});

			next.chain(carries.apart.iter().map(|&carry| results[usize::from(carry)])).chain([again]).collect()
		};
		let again = |nodes: &mut Vec<Node>, arguments: u32| {
			let path = Node::add_path_into(nodes, Some(1));

			(0..count).map(ports(arguments)).chain([path]).collect()
		};
		let id = add_match(nodes, goes_on, inner_is_on_path, |goes_on| Match::create_if(arguments, goes_on, rest, again));

		((0..count).map(ports(id)).collect(), Link(id, count))
	})
}

/// Merges the loop at node `id` with the one that it begins with, if it begins with one.
fn merge(nodes: &mut Vec<Node>, id: usize) -> Option<Arc<Mutex<Repeat>>> {
	let Node::Repeat(outer) = &nodes[id] else {
		return None;
	};
	let outer = Arc::clone(outer);
	let outer = outer.lock();
	let (inner_id, inner, starts, read) = (0..).zip(&outer.nodes).find_map(|(id, node)| {
		let Node::Repeat(inner) = node else {
			return None;
		};
		let starts = starts(&outer, &inner.lock())?;

		let (needed, read) = reached(&outer.nodes, results(&outer), id);

		needed.contains(&id).then_some((id, inner, starts, read))
	})?;

	let outside = |port: u16| is_path(nodes, outer.arguments[usize::from(port)], &|_| None);
	// The condition can come from the inner loop, which this locks.
	let outer_is_on_path = is_path(&outer.nodes, outer.results().condition, &outside)?;

	let inner = inner.lock();
	let around = |port: u16| is_path(&outer.nodes, inner.arguments[usize::from(port)], &outside);
	let inner_is_on_path = is_path(&inner.nodes, inner.results().condition, &around)?;

	// A branch of the match also gives whether the loop goes on.
	let count = usize::from(inner.argument_count()) + usize::from(outer.argument_count());
	u16::try_from(count + 1).ok()?;

	let carries = Carries::new(outer.argument_count(), &starts, &read);
	let mut arguments = Vec::with_capacity(count);
	for start in &starts {
		arguments.push(match start {
			Start::Carry(carry) => outer.arguments[usize::from(*carry)],
			Start::Unread(constant) => {
				nodes.push(constant.duplicate_operation());

				Link(u32::try_from(nodes.len() - 1).unwrap(), 0)
			}
		});
	}
	arguments.extend(carries.apart.iter().map(|&carry| outer.arguments[usize::from(carry)]));

	let merged = merged(&outer, (inner_id, &inner), &starts, &carries, arguments, [inner_is_on_path, outer_is_on_path]);
	let position = u32::try_from(nodes.len()).unwrap();

	nodes.push(Node::Repeat(Arc::clone(&merged)));
	nodes[id] = passed(carries.places.iter().map(|&place| Link(position, place)));

	Some(merged)
}

/// Merges each loop of a region with the loop that it begins with.
pub fn run(nodes: &mut Vec<Node>) -> Simplified {
	let repeats: Vec<_> = (0..nodes.len()).filter_map(|id| merge(nodes, id)).collect();

	Simplified { changed: !repeats.is_empty(), matches: Vec::new(), repeats }
}
