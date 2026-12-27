//! Moves the work that a loop does only on its way out to after the loop.
//!
//! ```text
//! do { BODY; if p { again = path 1 } else { WORK; again = path 0 } } while again
//! do { BODY } while p; WORK
//! ```
//!
//! Restructuring jumps puts in a loop only what can lead to another round, so the second form is the one it
//! gives. That is so of values that are only chosen there as well as of what is computed. When there are several ways out, the loop gives a path that says which one it took, and a match on
//! it after the loop does the work.
//!
//! The work needs values of the round that it was in. A loop hands on an earlier state in the carry that had
//! the state after the work, so that no state gets a carry of its own.

use alloc::sync::{Arc, Weak};

use hashbrown::{HashMap, HashSet};
use parking_lot::Mutex;

use ir_graph::{
	Link, Node,
	operation::Identity,
	region::{Branch, Match, Repeat},
	state_source,
	tracer::identity_source,
};

use super::chosen_match_mover::{argument, copy_branch};
use crate::{
	analysis::kinds::{is_path, is_state},
	simplify::{control_folder::constant_at, known_bits::Simplified, memory_chain::live_nodes},
};

fn index(id: u32) -> usize {
	usize::try_from(id).unwrap()
}

fn next_id(nodes: &[Node]) -> u32 {
	u32::try_from(nodes.len()).unwrap()
}

const fn is_constant(node: &Node) -> bool {
	matches!(node, Node::Null | Node::Path(_) | Node::I32(_) | Node::I64(_) | Node::F32(_) | Node::F64(_))
}

/// A branch, and the match that it is of at a node of the region around it.
#[derive(Clone)]
struct Step {
	id: u32,
	matcher: Arc<Mutex<Match>>,
	branch: usize,
}

impl Step {
	fn region(&self) -> Arc<Mutex<Branch>> {
		Arc::clone(&self.matcher.lock().branches[self.branch])
	}
}

/// A value of a loop's body, or of a branch that many steps into it, where it is made.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Origin {
	depth: usize,
	link: Link,
}

/// The branch at the end of these steps from a loop's body. A round that gets there does nothing after it that
/// depends on whether the loop goes on.
struct End {
	steps: Vec<Step>,
	/// Whether the loop always or never goes on from there. It is `None` when that depends on a test.
	goes_on: Option<bool>,
}

impl End {
	fn depth(&self) -> usize {
		self.steps.len()
	}

	fn branch(&self) -> Arc<Mutex<Branch>> {
		self.steps.last().expect("an end is in a match").region()
	}

	/// Reads the nodes of the region that is `depth` steps in.
	fn read<T>(&self, body: &Repeat, depth: usize, read: impl FnOnce(&[Node]) -> T) -> T {
		match depth.checked_sub(1) {
			None => read(&body.nodes),
			Some(step) => read(&self.steps[step].region().lock().nodes),
		}
	}

	/// Where the value of `link`, in the region that is `depth` steps in, is made.
	fn origin(&self, body: &Repeat, mut depth: usize, mut link: Link) -> Origin {
		loop {
			link = self.read(body, depth, |nodes| identity_source(nodes, link));

			if depth == 0 || link.0 != Branch::ARGUMENTS_ID {
				return Origin { depth, link };
			}

			depth -= 1;
			link = self.steps[depth].matcher.lock().arguments[usize::from(link.1)];
		}
	}

	/// Where the loop's result `port` is made in a round that ends here, and the output of the branch that
	/// gives it, if one does.
	fn given(&self, body: &Repeat, port: u16) -> (Option<u16>, Origin) {
		let mut link = body.results().sources[usize::from(port)];
		let mut output = None;

		for (depth, step) in self.steps.iter().enumerate() {
			link = self.read(body, depth, |nodes| identity_source(nodes, link));

			if link.0 != step.id {
				return (None, self.origin(body, depth, link));
			}

			output = Some(link.1);
			link = step.region().lock().results().sources[usize::from(link.1)];
		}

		(output, self.origin(body, self.depth(), link))
	}

	/// Whether two values are the same in a round that ends here: they are made at one place, or one is the
	/// constant that a match on the other has for the branch taken.
	fn is_same(&self, body: &Repeat, value: Origin, other: Origin) -> bool {
		value == other || self.constant(body, value).is_some_and(|constant| self.taken(body, other) == Some(constant))
	}

	fn constant(&self, body: &Repeat, value: Origin) -> Option<i32> {
		self.read(body, value.depth, |nodes| match nodes[index(value.link.0)] {
			Node::Path(None) => None,
			_ => constant_at(nodes, value.link),
		})
	}

	/// What a value is by the branch that a match on it takes on the way here.
	fn taken(&self, body: &Repeat, value: Origin) -> Option<i32> {
		self.steps.iter().enumerate().find_map(|(depth, step)| {
			let condition = step.matcher.lock().condition;

			(self.origin(body, depth, condition) == value).then(|| i32::try_from(step.branch).unwrap())
		})
	}

	/// Whether these outputs of the branch are results of the loop, and nothing in the loop reads them.
	fn only_leave(&self, body: &Repeat, mut outputs: HashSet<u16>) -> bool {
		(0..self.depth()).rev().all(|depth| {
			let next = self.read(body, depth, |nodes| results_of(nodes, self.steps[depth].id, &outputs));

			next.is_some_and(|next| {
				outputs = next;

				true
			})
		})
	}

	/// Passes a value of the loop's body on to the branch.
	fn bring(&self, link: Link) -> Link {
		self.steps.iter().fold(link, |link, step| {
			let mut matcher = step.matcher.lock();
			let link = argument(&mut matcher, link);
			let count = matcher.argument_count();

			for branch in &matcher.branches {
				branch.lock().set_argument_count(count);
			}

			link
		})
	}
}

/// The results of a region that are these outputs of the node `id`, if each is one and nothing else reads it.
fn results_of(nodes: &[Node], id: u32, outputs: &HashSet<u16>) -> Option<HashSet<u16>> {
	let output = |link| Some(identity_source(nodes, link)).filter(|link| link.0 == id && outputs.contains(&link.1));
	let mut results = HashSet::new();
	let mut found = HashSet::new();
	let mut is_read = false;

	for (node, _) in nodes.iter().zip(live_nodes(nodes)).filter(|&(_, is_live)| is_live) {
		match node {
			Node::Identity(_) => {}
			Node::BranchResults(ends) => note_results(&ends.sources, output, &mut results, &mut found),
			Node::RepeatResults(ends) => {
				note_results(&ends.sources, output, &mut results, &mut found);
				is_read |= output(ends.condition).is_some();
			}
			_ => node.for_each_outer(|link| is_read |= output(link).is_some()),
		}
	}

	(!is_read && found.len() == outputs.len()).then_some(results)
}

fn note_results(
	sources: &[Link],
	output: impl Fn(Link) -> Option<Link>,
	results: &mut HashSet<u16>,
	found: &mut HashSet<u16>,
) {
	for (port, &source) in (0..).zip(sources) {
		if let Some(link) = output(source) {
			results.insert(port);
			found.insert(link.1);
		}
	}
}

/// What of a match says whether the loop goes on.
#[derive(Clone, Copy)]
enum Decision {
	Output(u16),
	Condition,
}

/// Adds the ends of the rounds that go through the match `id`, after these steps.
fn add_ends(id: u32, matcher: &Arc<Mutex<Match>>, decision: Decision, steps: &mut Vec<Step>, ends: &mut Vec<End>) {
	for (number, branch) in matcher.lock().branches.iter().enumerate() {
		let branch = branch.lock();

		steps.push(Step { id, matcher: Arc::clone(matcher), branch: number });

		let goes_on = match decision {
			Decision::Condition => Some(number != 0),
			Decision::Output(port) => {
				let source = identity_source(&branch.nodes, branch.results().sources[usize::from(port)]);

				if let Node::Match(inner) = &branch.nodes[index(source.0)] {
					add_ends(source.0, inner, Decision::Output(source.1), steps, ends);
					steps.pop();

					continue;
				}

				constant_at(&branch.nodes, source).map(|condition| condition != 0)
			}
		};

		ends.push(End { steps: steps.clone(), goes_on });
		steps.pop();
	}
}

/// The ends of the rounds of a loop, by each match that says whether it goes on.
fn ends(body: &Repeat) -> Vec<Vec<End>> {
	let condition = identity_source(&body.nodes, body.results().condition);
	let live = live_nodes(&body.nodes);

	(0..)
		.zip(&body.nodes)
		.zip(live)
		.filter_map(|((id, node), is_live)| {
			let Node::Match(matcher) = node else {
				return None;
			};
			let decision = if id == condition.0 {
				Decision::Output(condition.1)
			} else if is_live && identity_source(&body.nodes, matcher.lock().condition) == condition {
				Decision::Condition
			} else {
				return None;
			};
			let mut ends = Vec::new();

			add_ends(id, matcher, decision, &mut Vec::new(), &mut ends);

			Some(ends)
		})
		.collect()
}

/// The argument of the branch with these nodes whose state, some way on, `link` is.
fn earlier_state(nodes: &[Node], mut link: Link) -> Option<u16> {
	loop {
		link = match &nodes[index(link.0)] {
			Node::BranchArguments(_) => return Some(link.1),
			Node::Apply(apply) if link.1 + 1 == apply.result_count => *apply.arguments.last()?,
			Node::Match(matcher) => {
				let matcher = matcher.lock();
				let port = matcher.branches.iter().find_map(|branch| {
					let branch = branch.lock();

					earlier_state(&branch.nodes, branch.results().sources[usize::from(link.1)])
				})?;

				matcher.arguments[usize::from(port)]
			}
			Node::Repeat(repeat) => repeat.lock().arguments[usize::from(link.1)],
			node => state_source(node, link.1)?,
		};
	}
}

/// The arguments of a region that these links of it need, in their order.
fn needed_arguments(nodes: &[Node], mut links: Vec<Link>) -> Vec<u16> {
	let mut seen = HashSet::new();
	let mut arguments = Vec::new();

	while let Some(link) = links.pop() {
		if link.0 == Branch::ARGUMENTS_ID {
			arguments.push(link.1);
		} else if seen.insert(link.0) {
			nodes[index(link.0)].for_each_outer(|link| links.push(link));
		}
	}

	arguments.sort_unstable();
	arguments.dedup();

	arguments
}

/// Adds an output to the match that all of these steps begin with: at the end of each the link with it, and
/// `other` everywhere else.
fn add_output(ends: &[(&[Step], Link)], other: &Node) -> u16 {
	let matcher = ends[0].0[0].matcher.lock();
	let port = matcher.result_count();

	for (number, branch) in matcher.branches.iter().enumerate() {
		let inside: Vec<_> = ends.iter().copied().filter(|(steps, _)| steps[0].branch == number).collect();
		let link = match inside[..] {
			[] => {
				let nodes = &mut branch.lock().nodes;

				nodes.push(other.duplicate_operation());

				Link(next_id(nodes) - 1, 0)
			}
			[([_], link)] => link,
			_ => {
				let inside: Vec<_> = inside.iter().map(|&(steps, link)| (&steps[1..], link)).collect();

				Link(inside[0].0[0].id, add_output(&inside, other))
			}
		};

		branch.lock().results_mut().sources.push(link);
	}

	port
}

/// What the work is given after the loop.
enum Input {
	/// This output of the loop.
	Carry(u16),
	Constant(Node),
}

/// Work to do after a loop.
struct Work {
	branch: Arc<Mutex<Branch>>,
	/// Each argument of the branch that the work reads.
	inputs: Vec<(u16, Input)>,
	/// The result of the branch to use in place of each output that the loop had when the work was taken.
	results: Vec<Option<u16>>,
}

impl Work {
	/// Adds the work to a region where `carried` has the outputs of the loop, and gives what the first `count`
	/// are after it.
	fn add(&self, nodes: &mut Vec<Node>, carried: u32, count: u16) -> Vec<Link> {
		let unread = Node::add_null_into(nodes);
		let mut arguments = alloc::vec![unread; self.branch.lock().argument_count().into()];

		for (argument, input) in &self.inputs {
			arguments[usize::from(*argument)] = match input {
				Input::Carry(port) => Link(carried, *port),
				Input::Constant(constant) => {
					nodes.push(constant.duplicate_operation());

					Link(next_id(nodes) - 1, 0)
				}
			};
		}

		let given = copy_branch(nodes, &self.branch, &arguments);

		let result = |port: u16| self.results.get(usize::from(port)).copied().flatten();

		(0..count).map(|port| result(port).map_or(Link(carried, port), |result| given[usize::from(result)])).collect()
	}
}

/// Adds a carry that no round reads. `unread` is for before the first one.
fn add_carry(nodes: &mut Vec<Node>, body: &mut Repeat, unread: Node, link: Link) -> u16 {
	let port = body.argument_count();

	nodes.push(unread);
	body.arguments.push(Link(next_id(nodes) - 1, 0));
	body.set_argument_count(port + 1);
	body.results_mut().sources.push(link);

	port
}

/// What the rounds that go on give for the loop's result `port`, when it is one value of the round.
fn going_on_with(body: &Repeat, going_on: &[&End], port: u16) -> Option<Link> {
	let mut given = going_on.iter().map(|end| end.given(body, port).1);
	let first = given.next()?;

	let is_one = first.depth == 0 && !is_constant(&body.nodes[index(first.link.0)]) && given.all(|other| other == first);

	is_one.then_some(first.link)
}

/// Whether each argument of a region is of a kind.
type Kinds = Vec<bool>;

/// `is_path` or `is_state`.
type IsKind = fn(&[Node], Link, &dyn Fn(u16) -> Option<bool>) -> Option<bool>;

/// Which carries of a loop in a region with these nodes are of a kind.
fn kinds_of_carries(nodes: &[Node], body: &Repeat, is_kind: IsKind) -> Kinds {
	let first = |port: u16| is_kind(nodes, body.arguments[usize::from(port)], &|_| None);
	let is_one = |port: u16| {
		first(port) == Some(true) || is_kind(&body.nodes, body.results().sources[usize::from(port)], &first) == Some(true)
	};

	(0..body.result_count()).map(is_one).collect()
}

/// The kinds of the arguments of each region on the way to an end, given those of the loop's carries.
fn kinds_on_the_way(body: &Repeat, end: &End, carries: &Kinds, is_kind: IsKind) -> Vec<Kinds> {
	let mut kinds = Vec::from([carries.clone()]);

	for (depth, step) in end.steps.iter().enumerate() {
		let arguments = step.matcher.lock().arguments.clone();
		let known = |port: u16| Some(kinds[depth][usize::from(port)]);
		let next = end.read(body, depth, |nodes| {
			arguments.iter().map(|&argument| is_kind(nodes, argument, &known) == Some(true)).collect()
		});

		kinds.push(next);
	}

	kinds
}

/// Which carries of a loop are states, and which are paths.
struct Carried {
	states: Kinds,
	paths: Kinds,
}

/// The outputs of the branch at an end that can be made after the loop instead, which is when nothing in the
/// loop reads them. There are none when that is so of only some of what it computes, or when that needs a state
/// that no carry has or can have.
///
/// One that it does not compute goes too, unless that is what the loop would carry anyway: the value that the
/// other rounds give, or that of the round before. A value made on the way to the branch stays, since it is not
/// there in every round to be carried from. A state stays in its carry. So does a path when there are `several`
/// ways out, since it can be the one that says which.
fn movable(body: &Repeat, end: &End, going_on: &[&End], carried: &Carried, several: bool) -> HashSet<u16> {
	if end.goes_on != Some(false) {
		return HashSet::new();
	}

	let mut computed = HashSet::new();
	let mut others = HashSet::new();
	let branch = end.branch();
	// Finding an origin locks the branch.
	let sources = branch.lock().results().sources.clone();

	for (port, source) in (0..).zip(sources) {
		let origin = end.origin(body, end.depth(), source);
		let is_constant = end.read(body, origin.depth, |nodes| is_constant(&nodes[index(origin.link.0)]));

		if origin.depth == end.depth() && !is_constant {
			computed.insert(port);
		} else if is_constant || origin.depth == 0 {
			others.insert(port);
		}
	}

	if !end.only_leave(body, computed.clone()) {
		return HashSet::new();
	}

	for port in 0..body.result_count() {
		let (Some(output), origin) = end.given(body, port) else {
			continue;
		};
		let is_carried = [Some(Link(Repeat::ARGUMENTS_ID, port)), going_on_with(body, going_on, port)]
			.into_iter()
			.flatten()
			.any(|link| end.is_same(body, origin, end.origin(body, 0, link)));
		let is_kept = carried.states[usize::from(port)] || several && carried.paths[usize::from(port)];

		if is_carried || is_kept {
			others.remove(&output);
		}
	}

	let (needed, states) = {
		let branch = branch.lock();
		let sources: Vec<Link> = computed.iter().map(|&output| branch.results().sources[usize::from(output)]).collect();
		let states: HashSet<u16> =
			sources.iter().filter_map(|&source| earlier_state(&branch.nodes, identity_source(&branch.nodes, source))).collect();

		(needed_arguments(&branch.nodes, sources), states)
	};
	let is_state = kinds_on_the_way(body, end, &carried.states, is_state).pop().expect("an end is in a match");
	let has_carry = |argument: u16| {
		let origin = end.origin(body, end.depth(), Link(Branch::ARGUMENTS_ID, argument));

		(0..body.result_count()).any(|port| {
			let (output, given) = end.given(body, port);

			given == origin && output.is_none_or(|output| !computed.contains(&output) && !others.contains(&output))
		})
	};

	if needed.into_iter().any(|argument| is_state[usize::from(argument)] && !states.contains(&argument) && !has_carry(argument)) {
		return HashSet::new();
	}

	computed.extend(others.into_iter().filter(|&port| end.only_leave(body, HashSet::from([port]))));

	computed
}

/// Takes the work of an end out of the loop. The outputs that it gave have what it needs in their place, and
/// what does not fit there gets a carry. `work` is a copy of the branch, and `going_on` are the ends of the
/// rounds that go on.
fn take(
	nodes: &mut Vec<Node>,
	body: &mut Repeat,
	(end, outputs): (&End, &HashSet<u16>),
	work: Arc<Mutex<Branch>>,
	going_on: &[&End],
	carried: &Carried,
) -> Work {
	let is_on_path = kinds_on_the_way(body, end, &carried.paths, is_path).pop().expect("an end is in a match");
	let count = body.result_count();
	let results: Vec<Option<u16>> =
		(0..count).map(|port| end.given(body, port).0.filter(|output| outputs.contains(output))).collect();
	let branch = end.branch();
	let mut carries = HashMap::new();

	for port in (0..count).filter(|&port| results[usize::from(port)].is_none()) {
		carries.entry(end.given(body, port).1).or_insert(port);
	}

	let mut replaced = HashSet::new();

	for (port, output) in (0..).zip(&results).filter_map(|(port, &output)| Some((port, output?))) {
		if !replaced.insert(output) {
			continue;
		}

		let state = {
			let work = work.lock();
			let link = identity_source(&work.nodes, work.results().sources[usize::from(output)]);

			// What the branch only passes on is no state.
			Some(link).filter(|link| link.0 != Branch::ARGUMENTS_ID).and_then(|link| earlier_state(&work.nodes, link))
		};
		let link = state.map_or_else(
			|| {
				// Nothing reads it, so it can be what the other rounds give.
				end.bring(going_on_with(body, going_on, port).unwrap_or(Link(Repeat::ARGUMENTS_ID, port)))
			},
			|state| Link(Branch::ARGUMENTS_ID, state),
		);

		branch.lock().results_mut().sources[usize::from(output)] = link;
		carries.entry(end.origin(body, end.depth(), link)).or_insert(port);
	}

	let read = {
		let work = work.lock();
		let sources = &work.results().sources;

		needed_arguments(&work.nodes, replaced.iter().map(|&output| sources[usize::from(output)]).collect())
	};
	let inputs = read.into_iter().map(|argument| {
		let origin = end.origin(body, end.depth(), Link(Branch::ARGUMENTS_ID, argument));
		let constant = end.read(body, origin.depth, |nodes| {
			Some(&nodes[index(origin.link.0)]).filter(|node| is_constant(node)).map(Node::duplicate_operation)
		});

		if let Some(constant) = constant {
			return (argument, Input::Constant(constant));
		}

		let port = *carries.entry(origin).or_insert_with(|| {
			let unread = if is_on_path[usize::from(argument)] { Node::Path(None) } else { Node::I32(0) };
			let link = if origin.depth == 0 {
				origin.link
			} else {
				Link(end.steps[0].id, add_output(&[(&end.steps[..origin.depth], origin.link)], &unread))
			};

			add_carry(nodes, body, unread, link)
		});

		(argument, Input::Carry(port))
	});
	let inputs = inputs.collect();

	Work { branch: work, inputs, results }
}

/// Moves the work of the loop at node `id` that only runs on its way out.
fn move_work(nodes: &mut Vec<Node>, id: usize, result: &mut Simplified) {
	let Node::Repeat(repeat) = &nodes[id] else {
		return;
	};
	let repeat = Arc::clone(repeat);
	let mut body = repeat.lock();
	let carried =
		Carried { states: kinds_of_carries(nodes, &body, is_state), paths: kinds_of_carries(nodes, &body, is_path) };
	let movable = |ends: &[End]| {
		let (going_on, leaving): (Vec<_>, Vec<_>) = ends.iter().partition(|end| end.goes_on == Some(true));

		ends.iter().map(|end| movable(&body, end, &going_on, &carried, leaving.len() > 1)).collect::<Vec<_>>()
	};
	let Some((ends, outputs)) = ends(&body)
		.into_iter()
		.map(|ends| {
			let outputs = movable(&ends);

			(ends, outputs)
		})
		.find(|(_, outputs)| outputs.iter().any(|outputs| !outputs.is_empty()))
	else {
		return;
	};
	let count = body.result_count();
	let going_on: Vec<&End> = ends.iter().filter(|end| end.goes_on == Some(true)).collect();
	// A round that may leave is a way out as well.
	let (moved, others): (Vec<_>, Vec<_>) =
		ends.iter().zip(&outputs).filter(|(end, _)| end.goes_on != Some(true)).partition(|(_, outputs)| !outputs.is_empty());
	// Taking the work of one end adds outputs to the branches of the others.
	let copies: Vec<_> = moved
		.iter()
		.map(|(end, _)| {
			let branch = end.branch();
			let branch = branch.lock();

			branch.duplicate(Weak::clone(&branch.parent))
		})
		.collect();
	let work: Vec<Work> =
		moved.iter().zip(copies).map(|(&moved, copy)| take(nodes, &mut body, moved, copy, &going_on, &carried)).collect();
	let is_only = work.len() == 1 && others.is_empty();
	let taken = (!is_only).then(|| {
		// The others leave with nothing to do, on one path.
		let first = usize::from(!others.is_empty());
		let paths = others.iter().map(|other| (other, 0)).chain(moved.iter().zip(first..));
		let ways: Vec<_> = paths
			.map(|((end, _), path)| {
				let path = Node::add_path_into(&mut end.branch().lock().nodes, Some(u16::try_from(path).unwrap()));

				(end.steps.as_slice(), path)
			})
			.collect();
		let output = Link(ways[0].0[0].id, add_output(&ways, &Node::Path(None)));

		add_carry(nodes, &mut body, Node::Path(None), output)
	});
	let position = next_id(nodes);

	nodes.push(Node::Repeat(Arc::clone(&repeat)));

	let given = if let Some(taken) = taken {
		let passed = (0..body.result_count()).map(|port| Link(position, port)).collect();
		let matcher = Match::create(passed, Link(position, taken), |parent, passed| {
			let leave = (!others.is_empty()).then(|| {
				Branch::create(Weak::clone(parent), passed, |_, carried| (0..count).map(|port| Link(carried, port)).collect())
			});
			let work = work.iter().map(|work| Branch::create(Weak::clone(parent), passed, |nodes, carried| work.add(nodes, carried, count)));

			leave.into_iter().chain(work).collect()
		});

		matcher.lock().is_on_path = true;
		result.matches.push(Arc::clone(&matcher));
		nodes.push(Node::Match(matcher));

		(0..count).map(|port| Link(next_id(nodes) - 1, port)).collect()
	} else {
		work[0].add(nodes, position, count)
	};

	nodes[id] = Node::Identity(Identity { sources: given.into_iter().collect() });
	drop(body);
	result.repeats.push(repeat);
	result.changed = true;
}

/// Moves the work that each loop of a region does only on its way out to after it.
pub fn run(nodes: &mut Vec<Node>) -> Simplified {
	let mut result = Simplified::default();

	for id in 0..nodes.len() {
		move_work(nodes, id, &mut result);
	}

	result
}
