//! Moves a match by what the conditions of an earlier one mean for its own.
//!
//! ```text
//! match a { 1: 0: match b { 1: 0: WORK } }
//! match a | b { 1: SHARED, 0: REST }
//! ```
//!
//! No value that the earlier match gives says which branch the later one takes, but its branches do. Each
//! is made to give a path that says so, and the later match is then moved as any other on a path. The
//! paths are only added when it moves.

use alloc::sync::Arc;

use ir_graph::{Link, Node, region::Match, tracer::identity_source};

use super::{Earlier, argument, depends_on, first_match, index, move_match, move_work};
use crate::simplify::known_bits::Simplified;

/// What a branch of an earlier match says of a later one on a Boolean.
pub enum Decision {
	Taken(bool),
	/// The later condition is still to be tested.
	Open,
	/// A match in the branch says more.
	Nested(Decisions),
}

/// The decision of each branch of the match `id`.
pub struct Decisions {
	pub id: u32,
	pub branches: Vec<Decision>,
}

impl Decisions {
	fn has_open(&self) -> bool {
		self.branches.iter().any(|branch| match branch {
			Decision::Taken(_) => false,
			Decision::Open => true,
			Decision::Nested(decisions) => decisions.has_open(),
		})
	}

	/// Makes each branch of `matcher` give the path of its decision, and gives the new output. `condition`
	/// is the later match's, around `matcher`, where a branch has to test it.
	fn add_paths(&self, matcher: &mut Match, condition: Option<Link>) -> u16 {
		let port = matcher.result_count();
		let condition = condition.map(|condition| argument(matcher, condition));
		let argument_count = matcher.argument_count();

		for (branch, decision) in matcher.branches.iter().zip(&self.branches) {
			let mut branch = branch.lock();

			branch.set_argument_count(argument_count);

			// They stay last, since the branch may be copied next.
			let Some(Node::BranchResults(mut results)) = branch.nodes.pop() else {
				unreachable!("a branch in order ends with its results")
			};
			let path = match decision {
				Decision::Taken(taken) => Node::add_path_into(&mut branch.nodes, Some(u16::from(*taken))),
				Decision::Open => {
					let condition = condition.expect("an open branch has the condition to test");
					let id = Match::add_if_into(
						&mut branch.nodes,
						Vec::new(),
						condition,
						|nodes, _| Vec::from([Node::add_path_into(nodes, Some(0))]),
						|nodes, _| Vec::from([Node::add_path_into(nodes, Some(1))]),
					);

					Link(id, 0)
				}
				Decision::Nested(decisions) => {
					let Node::Match(nested) = &branch.nodes[index(decisions.id)] else {
						unreachable!("decisions are of a match")
					};

					Link(decisions.id, decisions.add_paths(&mut nested.lock(), condition))
				}
			};

			results.sources.push(path);
			branch.nodes.push(Node::BranchResults(results));
		}

		port
	}
}

/// Whether the match `id` runs from the ends of the branches of the match `earlier`.
pub fn is_after(nodes: &[Node], id: usize, earlier: u32) -> bool {
	let Node::Match(matcher) = &nodes[id] else {
		return false;
	};
	let inputs: Vec<_> = matcher.lock().arguments.iter().copied().map(Some).collect();

	Earlier::of(nodes, earlier, &inputs).is_some_and(|earlier| earlier.outputs.iter().any(Option::is_some))
}

/// Moves the match `id`, which is on a Boolean, by what an earlier match says of it.
pub fn run(nodes: &mut Vec<Node>, id: usize, decisions: &Decisions) -> Option<Simplified> {
	let (Node::Match(later), Node::Match(earlier)) = (&nodes[id], &nodes[index(decisions.id)]) else {
		unreachable!("decisions are of one match for another")
	};
	let (later, earlier) = (Arc::clone(later), Arc::clone(earlier));
	let condition = identity_source(nodes, later.lock().condition);

	if decisions.has_open() && depends_on(nodes, condition, decisions.id) {
		return None;
	}

	let with_paths = earlier.lock().duplicate();
	let port = decisions.add_paths(&mut with_paths.lock(), decisions.has_open().then_some(condition));

	nodes[index(decisions.id)] = Node::Match(with_paths);

	{
		let mut later = later.lock();

		later.condition = Link(decisions.id, port);
		later.is_on_path = true;
	}

	let moved = move_match(nodes, id).or_else(|| first_match::run(nodes, id)).or_else(|| move_work(nodes, id));

	if moved.is_none() {
		let mut later = later.lock();

		later.condition = condition;
		later.is_on_path = false;
		nodes[index(decisions.id)] = Node::Match(earlier);
	}

	moved
}
