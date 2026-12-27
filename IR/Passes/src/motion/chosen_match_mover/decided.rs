//! Moves a match by what the conditions of an earlier one mean for its own.
//!
//! ```text
//! match a { 1: 0: match b { 1: 0: WORK } }
//! match a | b { 1: SHARED, 0: REST }
//! ```
//!
//! No constant that the earlier match gives says which branch the later one takes, but what holds in its
//! branches does. Each is made to give a constant that says so, and the later match is then moved as any
//! other on a constant. The constants are only added when it moves.

use alloc::sync::Arc;

use ir_graph::{Link, Node, region::Match};
use parking_lot::Mutex;

use super::{Condition, Earlier, first_match, index, move_match, move_work};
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

/// A match on a Boolean, and how that is computed.
pub struct Later {
	id: usize,
	matcher: Arc<Mutex<Match>>,
	condition: Condition,
	/// The values that the condition is computed from.
	inputs: Vec<Link>,
}

fn add_choice(nodes: &mut Vec<Node>, is_taken: bool) -> Link {
	Node::add_i32_into(nodes, i32::from(is_taken))
}

impl Later {
	/// The match `id`, if it has two branches and is on an integer.
	pub fn of(nodes: &[Node], id: usize) -> Option<Self> {
		let Node::Match(matcher) = &nodes[id] else {
			return None;
		};
		let guard = matcher.lock();

		if guard.is_on_path || guard.branches.len() != 2 {
			return None;
		}

		let mut inputs = Vec::new();
		let condition = Condition::of(nodes, guard.condition, &mut inputs);

		Some(Self { id, matcher: Arc::clone(matcher), condition, inputs })
	}

	pub fn inputs(&self) -> &[Link] {
		&self.inputs
	}

	/// The condition when these are the inputs, where `add` gives the value of each operation.
	pub fn condition(&self, inputs: &[Link], add: impl FnMut(Node) -> Link) -> Link {
		self.condition.build_with(inputs, add)
	}

	/// Whether it uses what the match `earlier` gives, and nothing that is made from that.
	pub fn is_after(&self, nodes: &[Node], earlier: u32) -> bool {
		let arguments = &self.matcher.lock().arguments;
		let used: Vec<_> = arguments.iter().chain(&self.inputs).copied().map(Some).collect();

		Earlier::of(nodes, earlier, &used).is_some_and(|earlier| earlier.outputs.iter().any(Option::is_some))
	}

	/// Makes each branch of an earlier match give its decision, given what the inputs are around it. Gives
	/// the new output, unless an input is made from what the match gives.
	fn add_decisions(&self, nodes: &[Node], inputs: &[Link], decisions: &Decisions) -> Option<Link> {
		let known: Vec<_> = inputs.iter().copied().map(Some).collect();
		let earlier = Earlier::of(nodes, decisions.id, &known)?;
		let given = earlier.extend(nodes, inputs, |branch, nodes, inputs| {
			let nested = match &decisions.branches[branch] {
				&Decision::Taken(is_taken) => Some(add_choice(nodes, is_taken)),
				Decision::Nested(decisions) => self.add_decisions(nodes, inputs, decisions),
				Decision::Open => None,
			};
			// Tested here, so that each of its branches is a place that decides.
			Vec::from([nested.unwrap_or_else(|| {
				let condition = self.condition.build(nodes, inputs);
				let add = |is_taken| move |nodes: &mut Vec<Node>, _| Vec::from([add_choice(nodes, is_taken)]);

				Link(Match::add_if_into(nodes, Vec::new(), condition, add(false), add(true)), 0)
			})])
		});

		Some(given[0])
	}

	/// Moves the match by what an earlier one says of it.
	pub fn move_by(&self, nodes: &mut Vec<Node>, decisions: &Decisions) -> Option<Simplified> {
		let Node::Match(earlier) = &nodes[index(decisions.id)] else { unreachable!("decisions are of a match") };
		let earlier = Arc::clone(earlier);
		let deciding = Node::Match(earlier.lock().duplicate());

		nodes[index(decisions.id)] = deciding;

		let id = self.id;
		let moved = self.add_decisions(nodes, &self.inputs, decisions).and_then(|decision| {
			let condition = core::mem::replace(&mut self.matcher.lock().condition, decision);
			let moved = move_match(nodes, id).or_else(|| first_match::run(nodes, id)).or_else(|| move_work(nodes, id));

			if moved.is_none() {
				self.matcher.lock().condition = condition;
			}

			moved
		});

		if moved.is_none() {
			nodes[index(decisions.id)] = Node::Match(earlier);
		}

		moved
	}
}
