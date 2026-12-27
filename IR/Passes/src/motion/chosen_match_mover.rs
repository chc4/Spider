//! Moves a match into the branches of an earlier match that decide which branch it takes.
//!
//! The earlier match, and the matches nested at the ends of its branches, are a set of places that the
//! later match can run from. A place that gives a path, or a constant that the condition tests, runs
//! the branch that it decides. One place can leave the condition open, and keeps the match. Two matches
//! on one condition are the plainest case: each branch of the first decides the same one of the second.
//! `decided` does the same where only what the conditions mean tells which branch is taken.
//!
//! Work is never copied, so a match stays where it is when several places take a branch that does
//! work. It also stays when a value that it uses is made from the outputs of the earlier match. When no
//! match can move, `first_match` moves one that a branch begins with, and `place_work` moves work the
//! other way.

use alloc::sync::{Arc, Weak};

use hashbrown::{HashMap, HashSet};
use parking_lot::Mutex;
use set::Set;

use ir_graph::{
	Link, Node,
	operation::Identity,
	region::{Branch, Match},
	tracer::identity_source,
};

use crate::{
	analysis::{
		interpret::order,
		work::{is_test, is_value},
	},
	simplify::{
		control_folder::{self, inline::inline_once},
		known_bits::{self, Bits, Simplified},
		memory_chain::live_nodes,
	},
};

pub(crate) mod decided;
mod first_match;
mod place_work;

fn index(id: u32) -> usize {
	usize::try_from(id).unwrap()
}

/// The argument by which the branches of a match have `link`, whose source this is. A value has one
/// argument, so that branches that pass it on are seen to give the same.
pub(super) fn argument(matcher: &mut Match, link: Link) -> Link {
	let port = matcher.arguments.iter().position(|&argument| argument == link).unwrap_or_else(|| {
		matcher.arguments.push(link);

		matcher.arguments.len() - 1
	});

	Link(Branch::ARGUMENTS_ID, u16::try_from(port).unwrap())
}

/// Whether the value of `link` is made from an output of the node `id`.
fn depends_on(nodes: &[Node], link: Link, id: u32) -> bool {
	let mut seen = Set::new();
	let mut work = alloc::vec![link.0];

	while let Some(next) = work.pop() {
		if next == id {
			return true;
		}

		if !seen.grow_insert(index(next)) {
			nodes[index(next)].for_each_outer(|link| work.push(link.0));
		}
	}

	false
}

/// The nodes that `id` depends on, and itself.
fn ancestors(nodes: &[Node], id: usize) -> HashSet<usize> {
	let mut found = HashSet::new();
	let mut work = Vec::from([id]);

	while let Some(id) = work.pop() {
		if found.insert(id) {
			nodes[id].for_each_outer(|link| work.push(index(link.0)));
		}
	}

	found
}

/// The path or the integer that is written at `link`.
fn constant_at(nodes: &[Node], link: Link) -> Option<u32> {
	control_folder::constant_at(nodes, link).map(i32::cast_unsigned)
}

/// A value that the condition of a match is computed from.
#[derive(Clone, Copy)]
pub(crate) enum Operand {
	/// One of the values that move with the match.
	Input(usize),
	/// The result of an earlier step.
	Step(usize),
}

/// The condition of a match, as the steps that compute it.
pub(crate) struct Condition {
	/// Each operation and its operands, which the operation's links count.
	steps: Vec<(Node, Vec<Operand>)>,
	result: Operand,
}

impl Condition {
	/// How `link` is computed. The values that it is computed from are added to `inputs`.
	pub(crate) fn of(nodes: &[Node], link: Link, inputs: &mut Vec<Link>) -> Self {
		let mut steps = Vec::new();
		let mut seen = HashMap::new();
		let result = Self::operand(nodes, link, inputs, &mut steps, &mut seen);

		Self { steps, result }
	}

	fn operand(
		nodes: &[Node],
		link: Link,
		inputs: &mut Vec<Link>,
		steps: &mut Vec<(Node, Vec<Operand>)>,
		seen: &mut HashMap<Link, Operand>,
	) -> Operand {
		let link = identity_source(nodes, link);

		if let Some(&operand) = seen.get(&link) {
			return operand;
		}

		let node = &nodes[index(link.0)];
		let operand = if is_test(node) || matches!(node, Node::I32(_)) {
			let mut operation = node.duplicate_operation();
			let mut operands = Vec::new();

			operation.for_each_mut_outer(|link| {
				operands.push(Self::operand(nodes, *link, inputs, steps, seen));
				*link = Link(u32::try_from(operands.len() - 1).unwrap(), 0);
			});
			steps.push((operation, operands));

			Operand::Step(steps.len() - 1)
		} else {
			inputs.push(link);

			Operand::Input(inputs.len() - 1)
		};

		seen.insert(link, operand);

		operand
	}

	/// The value of the condition when these are the inputs that are known.
	fn value(&self, known: &[Option<u32>]) -> Option<u32> {
		let mut results: Vec<Bits> = Vec::new();
		let value = |results: &[Bits], operand| match operand {
			Operand::Input(input) => known[input].map_or(Bits::TOP, Bits::constant),
			Operand::Step(step) => results[step],
		};

		for (operation, operands) in &self.steps {
			let bits = known_bits::operation(operation, 0, |link| value(&results, operands[index(link.0)]));

			results.push(bits);
		}

		value(&results, self.result).value()
	}

	/// Adds the nodes that compute the condition from these inputs.
	fn build(&self, nodes: &mut Vec<Node>, inputs: &[Link]) -> Link {
		self.build_with(inputs, |node| {
			nodes.push(node);

			Link(u32::try_from(nodes.len() - 1).unwrap(), 0)
		})
	}

	/// The condition of these inputs, where `add` gives the value of each operation.
	pub(crate) fn build_with(&self, inputs: &[Link], mut add: impl FnMut(Node) -> Link) -> Link {
		let mut results = Vec::new();
		let link = |results: &[Link], operand| match operand {
			Operand::Input(input) => inputs[input],
			Operand::Step(step) => results[step],
		};

		for (operation, operands) in &self.steps {
			let mut operation = operation.duplicate_operation();

			operation.for_each_mut_outer(|operand| *operand = link(&results, operands[index(operand.0)]));
			results.push(add(operation));
		}

		link(&results, self.result)
	}
}

/// What is known in a place that a match can run from.
struct Place {
	/// The branch that it takes there.
	taken: Option<u32>,
	/// The arguments that are constants there.
	arguments: Vec<Option<u32>>,
}

/// A match that can move, and its condition.
struct Moved<'a> {
	matcher: &'a Match,
	condition: Condition,
}

/// A match that decides or passes on values, and the output that gives each of them. A value without
/// one comes from outside the match.
struct Earlier {
	id: u32,
	matcher: Arc<Mutex<Match>>,
	outputs: Vec<Option<u16>>,
}

impl Earlier {
	/// The match `id`, if these values are its outputs or do not depend on it.
	fn of(nodes: &[Node], id: u32, inputs: &[Option<Link>]) -> Option<Self> {
		let Node::Match(matcher) = &nodes[index(id)] else {
			return None;
		};
		let sources = inputs.iter().map(|link| link.map(|link| identity_source(nodes, link)));
		let mut outputs = Vec::with_capacity(inputs.len());

		for source in sources {
			outputs.push(match source {
				Some(Link(from, port)) if from == id => Some(port),
				Some(link) if depends_on(nodes, link, id) => return None,
				Some(_) | None => None,
			});
		}

		Some(Self { id, matcher: Arc::clone(matcher), outputs })
	}

	/// Puts what `put` adds for each branch at its end, given what `inputs` are there, and gives its
	/// outputs.
	fn extend(
		&self,
		nodes: &[Node],
		inputs: &[Link],
		mut put: impl FnMut(usize, &mut Vec<Node>, &[Link]) -> Vec<Link>,
	) -> Vec<Link> {
		let mut matcher = self.matcher.lock();
		let first_output = matcher.result_count();
		let outside: Vec<Option<Link>> = self
			.outputs
			.iter()
			.zip(inputs)
			.map(|(port, &link)| port.is_none().then(|| argument(&mut matcher, identity_source(nodes, link))))
			.collect();

		let argument_count = matcher.argument_count();

		for (id, branch) in matcher.branches.iter().enumerate() {
			let mut branch = branch.lock();

			branch.set_argument_count(argument_count);

			// They stay last, since the branch may be copied next.
			let results_index = branch.results_index();
			let Node::BranchResults(mut results) = core::mem::take(&mut branch.nodes[results_index]) else {
				unreachable!("the results of a branch are its results")
			};
			let inputs: Vec<Link> = self
				.outputs
				.iter()
				.zip(&outside)
				.map(|(port, outside)| outside.unwrap_or_else(|| results.sources[usize::from(port.unwrap())]))
				.collect();

			results.sources.extend(put(id, &mut branch.nodes, &inputs));
			branch.nodes.push(Node::BranchResults(results));
		}

		(first_output..matcher.result_count()).map(|port| Link(self.id, port)).collect()
	}
}

/// Adds what a branch does with these arguments, and gives its results.
pub(super) fn copy_branch(nodes: &mut Vec<Node>, branch: &Mutex<Branch>, arguments: &[Link]) -> Vec<Link> {
	let branch = branch.lock();
	let copy = branch.duplicate(Weak::clone(&branch.parent));
	let body = core::mem::take(&mut copy.lock().nodes);
	let id = Node::add_null_into(nodes).0;

	inline_once(nodes, index(id), body, arguments);

	(0..branch.result_count()).map(|port| Link(id, port)).collect()
}

impl Moved<'_> {
	/// The branch to take where these are the values that move, and what is known of the values. A
	/// value that is `None` comes from outside the region.
	fn taken(&self, nodes: &[Node], inputs: &[Option<Link>]) -> (Option<u32>, Vec<Option<u32>>) {
		let known: Vec<_> = inputs.iter().map(|&link| constant_at(nodes, link?)).collect();

		(self.condition.value(&known), known)
	}

	/// The matches before this one that give a value its condition is computed from.
	fn earlier(&self, nodes: &[Node], inputs: &[Option<Link>]) -> impl Iterator<Item = Earlier> {
		inputs[self.matcher.arguments.len()..]
			.iter()
			.flatten()
			.filter_map(|&link| Earlier::of(nodes, identity_source(nodes, link).0, inputs))
	}

	/// The places at the ends of the branches of `earlier`.
	fn places_in(&self, earlier: &Earlier, places: &mut Vec<Place>) {
		for branch in &earlier.matcher.lock().branches {
			let branch = branch.lock();
			let sources = &branch.results().sources;
			let inputs: Vec<_> = earlier.outputs.iter().map(|&port| Some(sources[usize::from(port?)])).collect();

			self.add_places(&branch.nodes, &inputs, places);
		}
	}

	fn add_places(&self, nodes: &[Node], inputs: &[Option<Link>], places: &mut Vec<Place>) {
		let (taken, mut arguments) = self.taken(nodes, inputs);

		if taken.is_none()
			&& let Some(earlier) = self.earlier(nodes, inputs).next()
		{
			self.places_in(&earlier, places);
		} else {
			arguments.truncate(self.matcher.arguments.len());
			places.push(Place { taken, arguments });
		}
	}

	/// Puts a copy of the match in each place, and gives its outputs.
	fn put(&self, nodes: &mut Vec<Node>, inputs: &[Link]) -> Vec<Link> {
		let known: Vec<_> = inputs.iter().copied().map(Some).collect();
		let arguments = &inputs[..self.matcher.arguments.len()];

		if let (Some(taken), _) = self.taken(nodes, &known) {
			copy_branch(nodes, &self.matcher.branches[index(taken)], arguments)
		} else if let Some(earlier) = self.earlier(nodes, &known).next() {
			earlier.extend(nodes, inputs, |_, nodes, inputs| self.put(nodes, inputs))
		} else {
			let copy = self.matcher.duplicate();
			let condition = self.condition.build(nodes, inputs);
			let id = u32::try_from(nodes.len()).unwrap();

			{
				let mut copy = copy.lock();

				copy.arguments = arguments.to_vec();
				copy.condition = condition;
			}

			nodes.push(Node::Match(copy));

			(0..self.matcher.result_count()).map(|port| Link(id, port)).collect()
		}
	}
}

/// The match before `matcher` on the same condition.
fn on_same_condition(nodes: &[Node], id: usize, matcher: &Match) -> Option<Earlier> {
	let condition = identity_source(nodes, matcher.condition);
	let arguments: Vec<_> = matcher.arguments.iter().copied().map(Some).collect();

	(0..nodes.len()).filter(|&other| other != id).find_map(|other| {
		let Node::Match(earlier) = &nodes[other] else {
			return None;
		};
		let other = u32::try_from(other).unwrap();
		let is_same = {
			let earlier = earlier.lock();

			identity_source(nodes, earlier.condition) == condition && earlier.branches.len() == matcher.branches.len()
		};
		let is_later = || depends_on(nodes, Link(other, 0), u32::try_from(id).unwrap());

		if is_same && !is_later() { Earlier::of(nodes, other, &arguments) } else { None }
	})
}

/// Whether running a match from these places would copy work.
fn match_copies_work(matcher: &Match, places: &[Place]) -> bool {
	let is_taken = |place: &Place, branch: usize| place.taken.is_none_or(|taken| index(taken) == branch);

	// A place that does not decide the condition tests it.
	places.iter().filter(|place| place.taken.is_none()).count() > 1
		|| matcher.branches.iter().enumerate().any(|(id, branch)| {
			let arguments: Vec<_> =
				places.iter().filter(|place| is_taken(place, id)).map(|place| place.arguments.as_slice()).collect();

			arguments.len() > 1 && branch_copies_work(&branch.lock().nodes, &arguments)
		})
}

/// Whether running a branch with each of these arguments does work that the arguments do not decide.
fn branch_copies_work(nodes: &[Node], arguments: &[&[Option<u32>]]) -> bool {
	let live = live_nodes(nodes);
	let mut known: Vec<HashMap<Link, u32>> = arguments
		.iter()
		.map(|arguments| {
			(0..)
				.zip(*arguments)
				.filter_map(|(port, &value)| Some((Link(Branch::ARGUMENTS_ID, port), value?)))
				.collect()
		})
		.collect();
	let value = |known: &HashMap<Link, u32>, link| {
		constant_at(nodes, link).or_else(|| known.get(&identity_source(nodes, link)).copied())
	};

	order(nodes).into_iter().filter(|&id| live[id]).any(|id| match &nodes[id] {
		node if is_value(node) => false,
		Node::Match(matcher) => {
			let matcher = matcher.lock();
			let places: Vec<Place> = known
				.iter()
				.map(|known| Place {
					taken: value(known, matcher.condition),
					arguments: matcher.arguments.iter().map(|&link| value(known, link)).collect(),
				})
				.collect();

			match_copies_work(&matcher, &places)
		}
		node if is_test(node) => {
			let link = Link(u32::try_from(id).unwrap(), 0);

			known.iter_mut().any(|known| {
				let bits = known_bits::operation(node, 0, |link| value(known, link).map_or(Bits::TOP, Bits::constant));

				bits.value().is_none_or(|result| {
					known.insert(link, result);

					false
				})
			})
		}
		_ => true,
	})
}

/// The match that `moved` can move into without copying work, if what the match leaves decides it and
/// `is_case` holds for the places.
fn deciding(
	nodes: &[Node],
	moved: &Moved<'_>,
	inputs: &[Link],
	is_case: impl Fn(&[Place]) -> bool,
) -> Option<Earlier> {
	let inputs: Vec<_> = inputs.iter().copied().map(Some).collect();

	moved.earlier(nodes, &inputs).find(|earlier| {
		let mut places = Vec::new();

		moved.places_in(earlier, &mut places);

		let mut taken = places.iter().filter_map(|place| place.taken).peekable();

		taken.peek().is_some()
			&& taken.all(|taken| index(taken) < moved.matcher.branches.len())
			&& is_case(&places)
			&& !match_copies_work(moved.matcher, &places)
	})
}

/// Moves work into the match `id` from the places that it runs from.
fn move_work(nodes: &mut Vec<Node>, id: usize) -> Option<Simplified> {
	let Node::Match(matcher) = &nodes[id] else {
		return None;
	};
	// The match itself is changed in place.
	let shape = {
		let matcher = matcher.lock();

		Match {
			arguments: matcher.arguments.clone(),
			condition: matcher.condition,
			is_on_path: matcher.is_on_path,
			branches: matcher.branches.clone(),
		}
	};
	let mut inputs = shape.arguments.clone();
	let condition = Condition::of(nodes, shape.condition, &mut inputs);
	let moved = Moved { matcher: &shape, condition };

	place_work::run(nodes, id, &moved, &inputs)
}

/// Moves the match `id` into an earlier one.
fn move_match(nodes: &mut Vec<Node>, id: usize) -> Option<Simplified> {
	let Node::Match(matcher) = &nodes[id] else {
		return None;
	};
	let matcher = Arc::clone(matcher);
	let matcher = matcher.lock();
	let (earlier, sources) = if let Some(earlier) = on_same_condition(nodes, id, &matcher) {
		let sources = earlier.extend(nodes, &matcher.arguments, |taken, nodes, arguments| {
			copy_branch(nodes, &matcher.branches[taken], arguments)
		});

		(earlier, sources)
	} else {
		let mut inputs = matcher.arguments.clone();
		let condition = Condition::of(nodes, matcher.condition, &mut inputs);
		let moved = Moved { matcher: &matcher, condition };
		let earlier = deciding(nodes, &moved, &inputs, |_| true)?;
		let sources = earlier.extend(nodes, &inputs, |_, nodes, inputs| moved.put(nodes, inputs));

		(earlier, sources)
	};

	nodes[id] = Node::Identity(Identity { sources: sources.into_iter().collect() });

	Some(Simplified { changed: true, matches: alloc::vec![earlier.matcher], repeats: Vec::new() })
}

/// Moves one match, since the regions that it goes into must be put in order before the next.
pub fn run(nodes: &mut Vec<Node>) -> Simplified {
	let ids = 0..nodes.len();

	ids.clone()
		.find_map(|id| move_match(nodes, id))
		.or_else(|| ids.clone().find_map(|id| first_match::run(nodes, id)))
		.or_else(|| ids.clone().find_map(|id| move_work(nodes, id)))
		.unwrap_or_default()
}
