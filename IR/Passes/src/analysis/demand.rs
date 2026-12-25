//! Which values a graph's results need.
//!
//! A value is needed when something reached from the results takes it. Going from the results back, through
//! the matches and loops on the way, never gets to values that only feed each other, such as one that each
//! round of a loop makes from that of the round before.


use hashbrown::{HashMap, HashSet};
use ir_graph::{
	Link, Node, Shape,
	region::{Branch, Match, Repeat},
};

/// What is needed of a region.
#[derive(Default)]
struct Needed {
	values: HashSet<Link>,
	nodes: HashSet<u32>,
	/// What is needed of the regions in a match or a loop, by its node.
	nested: HashMap<u32, Vec<Self>>,
}

impl Needed {
	/// Adds `values` and all that they need: the arguments of the region among those added.
	fn add(&mut self, nodes: &[Node], mut values: Vec<Link>) -> Vec<u16> {
		let mut arguments = Vec::new();

		while let Some(value) = values.pop() {
			if !self.values.insert(value) {
				continue;
			}
			if value.0 == Branch::ARGUMENTS_ID {
				arguments.push(value.1);
				continue;
			}

			let node = &nodes[value.0 as usize];
			let is_new = self.nodes.insert(value.0);

			match node.shape() {
				Shape::Match(matcher) => {
					let matcher = matcher.lock();
					let nested = self.nested.entry(value.0).or_default();

					if is_new {
						values.push(matcher.condition);
						nested.resize_with(matcher.branches.len(), Self::default);
					}
					stacker::maybe_grow(0x1_0000, 0x10_0000, || add_output(&matcher, nested, value.1, &mut values));
				}
				Shape::Repeat(repeat) => {
					let repeat = repeat.lock();
					let nested = self.nested.entry(value.0).or_default();

					if is_new {
						nested.push(Self::default());
					}

					let body = &mut nested[0];
					let carries = stacker::maybe_grow(0x1_0000, 0x10_0000, || body.add_outputs(&repeat, &[value.1]));

					values.extend(carries.into_iter().map(|port| repeat.arguments[usize::from(port)]));
				}
				_ if is_new => node.for_each_outer(|link| values.push(link)),
				_ => {}
			}
		}

		arguments
	}

	/// Adds what a loop needs, of which this is the body, to give the outputs `ports`: the carries among
	/// those added.
	fn add_outputs(&mut self, repeat: &Repeat, ports: &[u16]) -> Vec<u16> {
		let results = repeat.results();
		let source = |&port: &u16| results.sources[usize::from(port)];
		let mut carries = Vec::new();
		let mut added: Vec<Link> = ports.iter().map(source).chain([results.condition]).collect();

		while !added.is_empty() {
			let read = self.add(&repeat.nodes, added);

			// A carry is what the round before gives it.
			added = read.iter().map(source).collect();
			carries.extend(read);
		}

		carries
	}
}

/// Adds what output `port` of a match needs of its branches, and to `values` the arguments it needs.
fn add_output(matcher: &Match, branches: &mut [Needed], port: u16, values: &mut Vec<Link>) {
	for (branch, needed) in matcher.branches.iter().zip(branches) {
		let branch = branch.lock();
		let result = branch.results().sources[usize::from(port)];
		let arguments = needed.add(&branch.nodes, vec![result]);

		values.extend(arguments.into_iter().map(|port| matcher.arguments[usize::from(port)]));
	}
}

/// The carries that a loop needs to go on as it does and to give the outputs `ports`.
#[must_use]
pub fn needed_carries(repeat: &Repeat, ports: &[u16]) -> HashSet<u16> {
	Needed::default().add_outputs(repeat, ports).into_iter().collect()
}
