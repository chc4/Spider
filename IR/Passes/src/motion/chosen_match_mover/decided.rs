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

/// The number that each argument of a later match is, if that is known.
pub type Numbers = Vec<Option<u32>>;

/// What a branch of an earlier match says of a later one on a Boolean.
pub enum Decision {
	/// The branch that the later match takes, and what is known there.
	Taken(bool, Numbers),
	/// The later condition is still to be tested. What is known where it does not hold, and where it does.
	Open([Numbers; 2]),
	/// A match in the branch says more.
	Nested(Decisions),
}

/// The decision of each branch of the match `id`.
pub struct Decisions {
	pub id: u32,
	pub branches: Vec<Decision>,
}

impl Decisions {
	/// Adds what is known in each place.
	fn known<'a>(&'a self, known: &mut Vec<&'a Numbers>) {
		for branch in &self.branches {
			match branch {
				Decision::Taken(_, numbers) => known.push(numbers),
				Decision::Open(sides) => known.extend(sides),
				Decision::Nested(decisions) => decisions.known(known),
			}
		}
	}
}

/// A match on a Boolean, and how that is computed.
pub struct Later {
	id: usize,
	matcher: Arc<Mutex<Match>>,
	condition: Condition,
	/// The arguments, and then the values that the condition is computed from.
	inputs: Vec<Link>,
	argument_count: usize,
}

/// Adds the choice of a place, and gives it with the arguments `kept`, by the numbers known there.
fn add_place(nodes: &mut Vec<Node>, is_taken: bool, known: &Numbers, kept: &[usize], arguments: &[Link]) -> Vec<Link> {
	let mut given = Vec::from([Node::add_i32_into(nodes, i32::from(is_taken))]);

	for (&port, &argument) in kept.iter().zip(arguments) {
		given.push(known[port].map_or(argument, |number| Node::add_i32_into(nodes, number.cast_signed())));
	}

	given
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

		let mut inputs = guard.arguments.clone();
		let argument_count = inputs.len();
		let condition = Condition::of(nodes, guard.condition, &mut inputs);

		Some(Self { id, matcher: Arc::clone(matcher), condition, inputs, argument_count })
	}

	/// The arguments, and then the values that the condition is computed from.
	pub fn inputs(&self) -> &[Link] {
		&self.inputs
	}

	/// The arguments among `inputs`.
	pub fn arguments<'a, T>(&self, inputs: &'a [T]) -> &'a [T] {
		&inputs[..self.argument_count]
	}

	/// The condition when these are the inputs, where `add` gives the value of each operation.
	pub fn condition(&self, inputs: &[Link], add: impl FnMut(Node) -> Link) -> Link {
		self.condition.build_with(inputs, add)
	}

	/// Whether it uses what the match `earlier` gives, and nothing that is made from that.
	pub fn is_after(&self, nodes: &[Node], earlier: u32) -> bool {
		let used: Vec<_> = self.inputs.iter().copied().map(Some).collect();

		Earlier::of(nodes, earlier, &used).is_some_and(|earlier| earlier.outputs.iter().any(Option::is_some))
	}

	/// Makes each branch of an earlier match give the choice that it decides and the arguments `kept`, by
	/// the numbers known there, given what the inputs are around it. Gives the new outputs, unless an input
	/// is made from what the match gives.
	fn add_decisions(&self, nodes: &[Node], inputs: &[Link], decisions: &Decisions, kept: &[usize]) -> Option<Vec<Link>> {
		let known: Vec<_> = inputs.iter().copied().map(Some).collect();
		let earlier = Earlier::of(nodes, decisions.id, &known)?;

		Some(earlier.extend(nodes, inputs, |branch, nodes, inputs| {
			let arguments: Vec<_> = kept.iter().map(|&port| inputs[port]).collect();
			let nothing = || alloc::vec![None; self.argument_count];
			let sides = match &decisions.branches[branch] {
				Decision::Taken(is_taken, known) => return add_place(nodes, *is_taken, known, kept, &arguments),
				Decision::Nested(decisions) => {
					if let Some(given) = self.add_decisions(nodes, inputs, decisions, kept) {
						return given;
					}

					&[nothing(), nothing()]
				}
				Decision::Open(sides) => sides,
			};
			// It is tested here, so that each branch of the test is a place that decides.
			let condition = self.condition.build(nodes, inputs);
			let side = |is_taken| {
				move |nodes: &mut Vec<Node>, passed: u32| {
					let arguments: Vec<_> = (0..).zip(kept).map(|(port, _)| Link(passed, port)).collect();

					add_place(nodes, is_taken, &sides[usize::from(is_taken)], kept, &arguments)
				}
			};
			let id = Match::add_if_into(nodes, arguments, condition, side(false), side(true));

			(0..).zip(0..=kept.len()).map(|(port, _)| Link(id, port)).collect()
		}))
	}

	/// Moves the match by what an earlier one says of it.
	pub fn move_by(&self, nodes: &mut Vec<Node>, decisions: &Decisions) -> Option<Simplified> {
		let Node::Match(earlier) = &nodes[index(decisions.id)] else { unreachable!("decisions are of a match") };
		let earlier = Arc::clone(earlier);
		let deciding = Node::Match(earlier.lock().duplicate());
		let mut known = Vec::new();

		decisions.known(&mut known);

		let kept: Vec<_> = (0..self.argument_count).filter(|&port| known.iter().any(|numbers| numbers[port].is_some())).collect();

		nodes[index(decisions.id)] = deciding;

		let id = self.id;
		let moved = self.add_decisions(nodes, &self.inputs, decisions, &kept).and_then(|given| {
			let condition = {
				let mut later = self.matcher.lock();

				for (&port, &link) in kept.iter().zip(&given[1..]) {
					later.arguments[port] = link;
				}

				core::mem::replace(&mut later.condition, given[0])
			};
			let moved = move_match(nodes, id).or_else(|| first_match::run(nodes, id)).or_else(|| move_work(nodes, id));

			if moved.is_none() {
				let mut later = self.matcher.lock();

				later.arguments = self.arguments(&self.inputs).to_vec();
				later.condition = condition;
			}

			moved
		});

		if moved.is_none() {
			nodes[index(decisions.id)] = Node::Match(earlier);
		}

		moved
	}
}
