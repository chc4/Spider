//! Invariant port motion.
//!
//! A value that no round of a loop changes, or that every branch of a match passes on, is taken from
//! outside of it. Two ports that give one value become one.

use alloc::sync::Arc;

use hashbrown::HashMap;
use parking_lot::Mutex;
use set::Set;

use ir_graph::{
	Link, Node, Shape,
	region::{Branch, Match, Repeat},
	tracer,
};

use crate::{analysis::congruence::Values, simplify::known_bits::Simplified};

/// Moves invariant ports out of control flow regions.
pub struct InvariantPortMover {
	replacements: HashMap<Link, Link>,
	visited: Set,
}

/// Makes a region whose node `arguments` is its arguments read the one at `first[port]` in place of each at
/// `port`. Returns whether it read any other.
fn merge_arguments(nodes: &mut [Node], arguments: u32, first: &[u16]) -> bool {
	let mut changed = false;

	for node in nodes {
		node.for_each_mut_outer(|link| {
			if link.0 == arguments && first[usize::from(link.1)] != link.1 {
				link.1 = first[usize::from(link.1)];
				changed = true;
			}
		});
	}

	changed
}

/// For each output of a loop, the output to use for it. A loop gives what its last round hands on, so
/// outputs that every round hands one value on to are one value, wherever their carries start. The one
/// used is the first whose carry the body reads, which leaves the others without a use.
fn output_holders(repeat: &Repeat, values: &Values) -> Vec<u16> {
	let first = values.first_ports(&repeat.results().sources);
	let mut holders: Vec<Option<u16>> = vec![None; first.len()];
	let mut is_read = vec![false; first.len()];

	for node in &repeat.nodes {
		node.for_each_outer(|link| {
			if link.0 == Repeat::ARGUMENTS_ID {
				is_read[usize::from(link.1)] = true;
			}
		});
	}

	for (port, &first) in (0_u16..).zip(&first) {
		if is_read[usize::from(port)] {
			holders[usize::from(first)].get_or_insert(port);
		}
	}

	first.iter().map(|&first| holders[usize::from(first)].unwrap_or(first)).collect()
}

impl InvariantPortMover {
	/// Creates a new invariant port mover.
	#[must_use]
	pub fn new() -> Self {
		Self {
			replacements: HashMap::new(),
			visited: Set::new(),
		}
	}

	fn resolve_replacement(&self, link: Link) -> Link {
		self.replacements.get(&link).copied().unwrap_or(link)
	}

	fn collect_match_replacements(&mut self, values: &Values, identifier: u32, match_region: &Arc<Mutex<Match>>) -> bool {
		let guard = match_region.lock();
		let first = values.first_ports(&guard.arguments);
		let mut changed = false;

		for branch in &guard.branches {
			changed |= merge_arguments(&mut branch.lock().nodes, Branch::ARGUMENTS_ID, &first);
		}

		for port in 0..guard.result_count() {
			if let Some(origin) = tracer::trace_match(&guard, port) {
				self.replacements
					.insert(Link(identifier, port), self.resolve_replacement(origin));
			} else {
				let output = Link(identifier, port);
				let first = values.get(output);

				if first != output {
					self.replacements.insert(output, self.resolve_replacement(first));
				}
			}
		}

		changed
	}

	fn collect_repeat_replacements(
		&mut self,
		values: &Values,
		identifier: u32,
		repeat_region: &Arc<Mutex<Repeat>>,
	) -> bool {
		let mut guard = repeat_region.lock();
		let mut changed = false;

		for port in 0..guard.result_count() {
			let Some(origin) = tracer::trace_repeat(&mut self.visited, &guard, port) else {
				continue;
			};

			let canonical_port = self.visited.ascending().next().unwrap();
			let canonical_port = u16::try_from(canonical_port).unwrap();

			self.replacements
				.insert(Link(identifier, port), self.resolve_replacement(origin));

			let replacement = Link(0, canonical_port);
			let source = guard.results().sources[usize::from(port)];

			if tracer::identity_source(&guard.nodes, source) != replacement {
				guard.results_mut().sources[usize::from(port)] = replacement;
				changed = true;
			}
		}

		let (carries, inner) = values.of_loop(&guard);

		changed |= merge_arguments(&mut guard.nodes, Repeat::ARGUMENTS_ID, &carries);

		for (port, holder) in (0_u16..).zip(output_holders(&guard, &inner)) {
			if holder != port {
				let holder = self.resolve_replacement(Link(identifier, holder));

				self.replacements.entry(Link(identifier, port)).or_insert(holder);
			}
		}

		changed
	}

	/// Finds what to use for each port, and changes what the nested regions read. Gives the changed ones.
	fn collect_replacements(&mut self, nodes: &[Node]) -> Simplified {
		let values = Values::of(nodes, &[]);
		let mut simplified = Simplified::default();

		self.replacements.clear();

		for (index, node) in nodes.iter().enumerate() {
			let identifier = u32::try_from(index).unwrap();

			match node.shape() {
				Shape::Plain
				| Shape::Function(_)
				| Shape::BranchResults(_)
				| Shape::RepeatResults(_) => {}
				Shape::Match(match_region) => {
					if self.collect_match_replacements(&values, identifier, match_region) {
						simplified.matches.push(Arc::clone(match_region));
					}
				}
				Shape::Repeat(repeat_region) => {
					if self.collect_repeat_replacements(&values, identifier, repeat_region) {
						simplified.repeats.push(Arc::clone(repeat_region));
					}
				}
			}
		}

		simplified
	}

	fn apply_replacement(&self, link: &mut Link) -> bool {
		let Some(&replacement) = self.replacements.get(link) else {
			return false;
		};
		let changed = *link != replacement;

		*link = replacement;

		changed
	}

	fn apply_replacements(&self, nodes: &mut [Node]) -> bool {
		let mut changed = false;

		for node in nodes.iter_mut() {
			node.for_each_mut_outer(|link| changed |= self.apply_replacement(link));
		}

		changed
	}

	/// Runs invariant port motion on the region.
	pub fn run(&mut self, nodes: &mut [Node]) -> Simplified {
		let mut simplified = self.collect_replacements(nodes);
		let is_replaced = self.apply_replacements(nodes);

		simplified.changed = is_replaced || !simplified.matches.is_empty() || !simplified.repeats.is_empty();

		simplified
	}
}

impl Default for InvariantPortMover {
	fn default() -> Self {
		Self::new()
	}
}
