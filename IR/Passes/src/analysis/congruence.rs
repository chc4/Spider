//! Which outputs of a region are one value.
//!
//! This is optimistic value numbering. Carries of a loop that start as one value are taken to stay one,
//! and are told apart when a round hands different values on to them. Two carries that a round leaves as
//! they are, on some of its branches, are only found equal this way.

use alloc::{collections::BTreeMap, vec::Vec};

use hashbrown::HashMap;

use ir_graph::{Link, Node, region::Repeat};

use crate::simplify::Signature;

/// For each output of a region, the first one that is the same value.
#[derive(Default)]
pub(crate) struct Values {
	first: HashMap<Link, Link>,
}

/// For each of `keys`, the position of the first one equal to it.
fn first_equal<K: Ord>(keys: impl Iterator<Item = K>) -> Vec<u16> {
	let mut seen = BTreeMap::new();

	(0_u16..).zip(keys).map(|(port, key)| *seen.entry(key).or_insert(port)).collect()
}

impl Values {
	/// The values of a region where argument `port` is the same value as argument `arguments[port]`, and
	/// the arguments past those are each their own.
	pub(crate) fn of(nodes: &[Node], arguments: &[u16]) -> Self {
		let mut values = Self::default();
		let mut operations = HashMap::new();

		for (port, &first) in (0_u16..).zip(arguments) {
			values.first.insert(Link(Repeat::ARGUMENTS_ID, port), Link(Repeat::ARGUMENTS_ID, first));
		}

		for (id, node) in (0_u32..).zip(nodes) {
			match node {
				Node::Identity(identity) => {
					for (port, &source) in (0_u16..).zip(&identity.sources) {
						values.first.insert(Link(id, port), values.get(source));
					}
				}
				Node::Match(matcher) => {
					let matcher = matcher.lock();
					let arguments = values.first_ports(&matcher.arguments);
					let results = matcher.branches.iter().map(|branch| {
						let branch = branch.lock();
						let inner = Self::of(&branch.nodes, &arguments);

						inner.all(&branch.results().sources)
					});
					let results: Vec<Vec<Link>> = results.collect();
					let given = |port: usize| results.iter().map(|branch| branch[port]).collect::<Vec<_>>();
					let count = usize::from(matcher.result_count());

					values.add_outputs(id, &first_equal((0..count).map(given)));
				}
				Node::Repeat(repeat) => {
					let repeat = repeat.lock();
					let (_, inner) = values.of_loop(&repeat);

					values.add_outputs(id, &inner.first_ports(&repeat.results().sources));
				}
				_ if Signature::of(node).is_some() => {
					let mut operation = node.duplicate_operation();

					operation.for_each_mut_outer(|link| *link = values.get(*link));

					let first = *operations.entry(Signature::of(&operation)).or_insert(id);

					if first != id {
						values.first.insert(Link(id, 0), Link(first, 0));
					}
				}
				_ => {}
			}
		}

		values
	}

	/// The first carry that is the same value as each carry of a loop in this region, in every round, and
	/// the values of the loop's body.
	pub(crate) fn of_loop(&self, repeat: &Repeat) -> (Vec<u16>, Self) {
		let mut carries = self.first_ports(&repeat.arguments);

		loop {
			let inner = Self::of(&repeat.nodes, &carries);
			let next = inner.all(&repeat.results().sources);
			let kept = first_equal(carries.iter().zip(next));

			if kept == carries {
				return (carries, inner);
			}

			carries = kept;
		}
	}

	fn add_outputs(&mut self, id: u32, first: &[u16]) {
		for (port, &first) in (0_u16..).zip(first) {
			self.first.insert(Link(id, port), Link(id, first));
		}
	}

	/// The first output that is the same value as `link`.
	pub(crate) fn get(&self, link: Link) -> Link {
		self.first.get(&link).copied().unwrap_or(link)
	}

	fn all(&self, links: &[Link]) -> Vec<Link> {
		links.iter().map(|&link| self.get(link)).collect()
	}

	/// For each of `links`, the position of the first one that is the same value.
	pub(crate) fn first_ports(&self, links: &[Link]) -> Vec<u16> {
		first_equal(links.iter().map(|&link| self.get(link)))
	}
}
