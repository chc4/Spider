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
	region::{Match, Repeat},
	tracer,
};

use crate::simplify::Signature;

/// Moves invariant ports out of control flow regions.
pub struct InvariantPortMover {
	replacements: HashMap<Link, Link>,
	visited: Set,
}

/// Whether two links of a region are one value: one output, or outputs of equal operations.
fn is_same(nodes: &[Node], a: Link, b: Link) -> bool {
	let [a, b] = [a, b].map(|link| tracer::identity_source(nodes, link));
	let signature = |link: Link| Signature::of(&nodes[usize::try_from(link.0).unwrap()]);

	a == b || a.1 == b.1 && signature(a).is_some() && signature(a) == signature(b)
}

/// The first output that gives the same value as output `port` in every branch.
fn earlier_twin_output(matcher: &Match, port: u16) -> Option<u16> {
	(0..port).find(|&other| {
		matcher.branches.iter().all(|branch| {
			let branch = branch.lock();
			let sources = &branch.results().sources;

			is_same(&branch.nodes, sources[usize::from(other)], sources[usize::from(port)])
		})
	})
}

/// The first carry that has the same value as carry `port` in every round: both start as one value, and
/// each round hands on one value for both or changes neither.
fn earlier_twin_carry(nodes: &[Node], repeat: &Repeat, port: u16) -> Option<u16> {
	let results = &repeat.results().sources;
	let initial = |port: u16| repeat.arguments[usize::from(port)];
	let next = |port: u16| results[usize::from(port)];
	let is_kept = |port: u16| tracer::identity_source(&repeat.nodes, next(port)) == Link(Repeat::ARGUMENTS_ID, port);

	(0..port).find(|&other| {
		is_same(nodes, initial(other), initial(port))
			&& (is_same(&repeat.nodes, next(other), next(port)) || is_kept(other) && is_kept(port))
	})
}

/// Uses the first of the carries that are one value in place of each other one. Gives those, with the
/// one that each is, and whether the body used any.
fn merge_twins(nodes: &[Node], repeat: &mut Repeat) -> (Vec<(u16, u16)>, bool) {
	let mut twins = Vec::new();
	let mut changed = false;

	for port in 1..repeat.argument_count() {
		let Some(twin) = earlier_twin_carry(nodes, repeat, port) else {
			continue;
		};

		for node in &mut repeat.nodes {
			node.for_each_mut_outer(|link| {
				if *link == Link(Repeat::ARGUMENTS_ID, port) {
					link.1 = twin;
					changed = true;
				}
			});
		}

		twins.push((port, twin));
	}

	(twins, changed)
}

/// For each output of a loop, the output to use for it. A loop gives what its last round hands on, so
/// outputs that every round hands one value on to are one value, wherever their carries start. The one
/// used is the first whose carry the body reads, which leaves the others without a use.
fn output_holders(repeat: &Repeat) -> Vec<u16> {
	let results = &repeat.results().sources;
	let mut is_read = vec![false; results.len()];

	for node in &repeat.nodes {
		node.for_each_outer(|link| {
			if link.0 == Repeat::ARGUMENTS_ID {
				is_read[usize::from(link.1)] = true;
			}
		});
	}

	let next = |port: u16| results[usize::from(port)];
	let ports = 0..repeat.result_count();

	ports
		.clone()
		.map(|port| {
			let mut same = ports.clone().filter(|&other| is_same(&repeat.nodes, next(other), next(port)));

			same.clone().find(|&other| is_read[usize::from(other)]).or_else(|| same.next()).unwrap_or(port)
		})
		.collect()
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

	fn collect_match_replacements(&mut self, identifier: u32, match_region: &Arc<Mutex<Match>>) {
		let guard = match_region.lock();

		for port in 0..guard.result_count() {
			if let Some(origin) = tracer::trace_match(&guard, port) {
				self.replacements
					.insert(Link(identifier, port), self.resolve_replacement(origin));
			} else if let Some(twin) = earlier_twin_output(&guard, port) {
				self.replacements.insert(Link(identifier, port), Link(identifier, twin));
			}
		}
	}

	fn collect_repeat_replacements(
		&mut self,
		nodes: &[Node],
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
			let source = &mut guard.results_mut().sources[usize::from(port)];

			if *source != replacement {
				*source = replacement;
				changed = true;
			}
		}

		let (twins, is_merged) = merge_twins(nodes, &mut guard);

		for (port, holder) in (0_u16..).zip(output_holders(&guard)) {
			if holder != port {
				let holder = self.resolve_replacement(Link(identifier, holder));

				self.replacements.entry(Link(identifier, port)).or_insert(holder);
			}
		}

		for (port, twin) in twins {
			let twin = self.resolve_replacement(Link(identifier, twin));

			self.replacements.entry(Link(identifier, port)).or_insert(twin);
		}

		changed || is_merged
	}

	fn collect_replacements(&mut self, nodes: &[Node]) -> bool {
		self.replacements.clear();
		let mut changed = false;

		for (index, node) in nodes.iter().enumerate() {
			let identifier = u32::try_from(index).unwrap();

			match node.shape() {
				Shape::Plain
				| Shape::Function(_)
				| Shape::BranchResults(_)
				| Shape::RepeatResults(_) => {}
				Shape::Match(match_region) => {
					self.collect_match_replacements(identifier, match_region);
				}
				Shape::Repeat(repeat_region) => {
					changed |= self.collect_repeat_replacements(nodes, identifier, repeat_region);
				}
			}
		}

		changed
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

	/// Run invariant port motion on the region, reporting whether any link changed.
	#[must_use = "propagate whether this pass changed the graph"]
	pub fn run(&mut self, nodes: &mut [Node]) -> bool {
		let nested_regions_changed = self.collect_replacements(nodes);

		self.apply_replacements(nodes) || nested_regions_changed
	}
}

impl Default for InvariantPortMover {
	fn default() -> Self {
		Self::new()
	}
}
