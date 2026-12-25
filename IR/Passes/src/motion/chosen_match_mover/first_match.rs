//! Moves a match that a branch of a later match begins with into the places that decide it.
//!
//! ```text
//! p, t = match a { 1: path 0, 0; 0: match b { 1: path 1, 0; 0: path 0, TEST } }
//! match p { 0: (match t { 1: WORK, 0: }; REST), 1: OTHER }
//! ```
//!
//! `match t` is open in only one of the places that lead to it, and goes there. It is taken for a match
//! of its own on the condition of the later one, whose other branches pass values on, and is moved as any
//! other. Several places must lead to it: `place_work` moves the work of a single place the other way.

use alloc::sync::{Arc, Weak};

use hashbrown::HashMap;
use parking_lot::Mutex;

use ir_graph::{
	Link, Node,
	operation::Identity,
	region::{Branch, Match},
	tracer::identity_source,
};

use super::{Condition, Moved, Place, ancestors, deciding, index};
use crate::{
	analysis::{
		interpret::order,
		work::{is_test, is_value},
	},
	simplify::known_bits::Simplified,
};

/// A match at the start of a branch, as a match in front of the one that the branch is of.
struct First {
	matcher: Arc<Mutex<Match>>,
	/// The argument of the later match that each output is when another branch is taken.
	passed: Vec<u16>,
}

/// The argument of the branch that each output of a match in it is, where a branch of the match passes
/// one on.
fn passed_on(nodes: &[Node], matcher: &Match) -> Option<Vec<u16>> {
	(0..matcher.result_count())
		.map(|port| {
			matcher.branches.iter().find_map(|branch| {
				let branch = branch.lock();
				let given = identity_source(&branch.nodes, branch.results().sources[usize::from(port)]);
				let source = |link: Link| (link.0 == Branch::ARGUMENTS_ID).then_some(link.1);
				let argument = matcher.arguments[usize::from(source(given)?)];

				source(identity_source(nodes, argument))
			})
		})
		.collect()
}

impl First {
	/// The match `id` of branch `taken`, unless it comes after anything but tests, or gives a value that
	/// the other branches have nothing for.
	fn of(later: &Match, taken: usize, id: usize) -> Option<Self> {
		let branch = later.branches[taken].lock();
		let nodes = &branch.nodes;
		let Node::Match(matcher) = &nodes[id] else {
			return None;
		};
		let passed = passed_on(nodes, &matcher.lock())?;
		let before = ancestors(nodes, id);

		if !before.iter().all(|&other| other == id || is_value(&nodes[other]) || is_test(&nodes[other])) {
			return None;
		}

		// The arguments that the match needs are those of the new one.
		let mut ports = passed.clone();

		for &other in &before {
			nodes[other].for_each_outer(|link| {
				if link.0 == Branch::ARGUMENTS_ID {
					ports.push(link.1);
				}
			});
		}

		ports.sort_unstable();
		ports.dedup();

		let port_of = |port: u16| u16::try_from(ports.binary_search(&port).unwrap()).unwrap();
		let arguments = ports.iter().map(|&port| later.arguments[usize::from(port)]).collect();
		let matcher = Match::create(arguments, later.condition, |parent, count| {
			let branches = 0..later.branches.len();
			let branch = |other: usize| {
				Branch::create(Weak::clone(parent), count, |copies, arguments| {
					if other != taken {
						return passed.iter().map(|&port| Link(arguments, port_of(port))).collect();
					}

					let mut ids: HashMap<u32, u32> = HashMap::from([(Branch::ARGUMENTS_ID, arguments)]);

					for other in order(nodes).into_iter().filter(|other| before.contains(other)) {
						if matches!(nodes[other], Node::BranchArguments(_)) {
							continue;
						}

						let mut copy = match &nodes[other] {
							Node::Match(matcher) => Node::Match(matcher.lock().duplicate()),
							operation => operation.duplicate_operation(),
						};

						copy.for_each_mut_outer(|link| {
							if link.0 == Branch::ARGUMENTS_ID {
								link.1 = port_of(link.1);
							}

							link.0 = ids[&link.0];
						});
						ids.insert(u32::try_from(other).unwrap(), u32::try_from(copies.len()).unwrap());
						copies.push(copy);
					}

					let matcher = ids[&u32::try_from(id).unwrap()];

					(0_u16..).zip(&passed).map(|(port, _)| Link(matcher, port)).collect()
				})
			};

			branches.map(branch).collect()
		});

		matcher.lock().is_on_path = later.is_on_path;

		Some(Self { matcher, passed })
	}

	/// Makes the later match take the outputs from `sources`, and leaves out the match `id` that gave
	/// them. `is_given` holds for the links that the earlier match gives.
	fn replace(&self, later: &mut Match, taken: usize, id: usize, sources: Vec<Link>, is_given: impl Fn(Link) -> bool) {
		let first = later.argument_count();
		// Where another branch is taken, a new output is the old one, which it can take the place of. A
		// value from before the earlier match stays the same in every place, and is left.
		let mut replaced: HashMap<u16, u16> = HashMap::new();

		for (&passed, port) in self.passed.iter().zip(first..) {
			if is_given(later.arguments[usize::from(passed)]) {
				replaced.entry(passed).or_insert(port);
			}
		}

		later.arguments.extend(sources);

		let count = later.argument_count();

		for (other, branch) in later.branches.iter().enumerate() {
			let mut branch = branch.lock();

			branch.set_argument_count(count);

			if other == taken {
				let sources = (first..count).map(|port| Link(Branch::ARGUMENTS_ID, port)).collect();

				branch.nodes[id] = Node::Identity(Identity { sources });

				continue;
			}

			for node in &mut branch.nodes {
				node.for_each_mut_outer(|link| {
					if link.0 == Branch::ARGUMENTS_ID
						&& let Some(&port) = replaced.get(&link.1)
					{
						link.1 = port;
					}
				});
			}
		}
	}
}

/// Moves a match that a branch of `later` begins with, and gives the matches that changed.
fn run_on(nodes: &mut Vec<Node>, later: &Arc<Mutex<Match>>) -> Option<Simplified> {
	let mut matcher = later.lock();

	for taken in 0..matcher.branches.len() {
		let count = matcher.branches[taken].lock().nodes.len();

		for id in 0..count {
			let Some(first) = First::of(&matcher, taken, id) else {
				continue;
			};
			let (earlier, sources) = {
				let shape = first.matcher.lock();
				let mut inputs = shape.arguments.clone();
				let condition = Condition::of(nodes, shape.condition, &mut inputs);
				let moved = Moved { matcher: &shape, condition };
				let is_shared = |places: &[Place]| {
					places.iter().filter(|place| place.taken.is_some_and(|other| index(other) == taken)).count() > 1
				};
				let Some(earlier) = deciding(nodes, &moved, &inputs, is_shared) else {
					continue;
				};
				let sources = earlier.extend(nodes, &inputs, |_, nodes, inputs| moved.put(nodes, inputs));

				(earlier, sources)
			};

			let is_given = |link| identity_source(nodes, link).0 == earlier.id;

			first.replace(&mut matcher, taken, id, sources, is_given);

			return Some(Simplified {
				changed: true,
				matches: Vec::from([earlier.matcher, Arc::clone(later)]),
				repeats: Vec::new(),
			});
		}
	}

	None
}

/// Moves one match that a branch of another begins with.
pub fn run(nodes: &mut Vec<Node>) -> Option<Simplified> {
	(0..nodes.len()).find_map(|id| {
		let Node::Match(later) = &nodes[id] else {
			return None;
		};
		let later = Arc::clone(later);

		run_on(nodes, &later)
	})
}
