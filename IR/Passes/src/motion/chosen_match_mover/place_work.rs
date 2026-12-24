//! Moves the work of a place into the branch of a later match that only this place takes.
//!
//! ```text
//! p = match a { 1: path 1, 0: match b { 1: path 1, 0: WORK, path 0 } }
//! match p { 1: SHARED, 0: REST }
//! ```
//!
//! `SHARED` cannot move to the places that take it without being copied, but `WORK` runs exactly when
//! the later match takes `REST`, and can go in front of it. The earlier match is then a choice by tests
//! alone, which is a condition, here `a | b`.
//!
//! This is done only when nothing but tests stays behind. An output that `WORK` gave comes from the later
//! match instead. The place still gives one, which nothing reads, so it gives what another place does.

use alloc::{sync::Arc, vec::Vec};

use hashbrown::{HashMap, HashSet};
use parking_lot::Mutex;

use ir_graph::{
	Link, Node,
	region::{Branch, Match},
	tracer::identity_source,
};

use super::{Earlier, Moved, argument, copy_branch, index};
use crate::{
	analysis::work::{is_test, is_value, only_tests},
	simplify::known_bits::Simplified,
};

/// The values that the regions of the earlier match can have outside of it, by the tests that compute
/// them.
struct Outside {
	/// How many nodes the outer region has without `nodes`.
	base: usize,
	/// The nodes to add to the outer region.
	nodes: Vec<Node>,
}

impl Outside {
	fn add(&mut self, node: Node) -> Link {
		let id = self.base + self.nodes.len();

		self.nodes.push(node);

		Link(u32::try_from(id).unwrap(), 0)
	}
}

/// The values of a region of the earlier match, outside of it.
struct Values<'a> {
	nodes: &'a [Node],
	/// The region's arguments outside, where they have a value there.
	arguments: &'a [Option<Link>],
	outside: &'a mut Outside,
	known: HashMap<Link, Option<Link>>,
}

impl Values<'_> {
	/// The value of `link` outside of the match, unless it takes more than tests to compute.
	fn of(&mut self, link: Link) -> Option<Link> {
		let link = identity_source(self.nodes, link);

		if let Some(&value) = self.known.get(&link) {
			return value;
		}

		let node = &self.nodes[index(link.0)];
		let value = if matches!(node, Node::BranchArguments(_)) {
			self.arguments[usize::from(link.1)]
		} else if is_test(node) || is_value(node) {
			let mut operation = node.duplicate_operation();
			let mut is_known = true;

			operation.for_each_mut_outer(|operand| match self.of(*operand) {
				Some(value) => *operand = value,
				None => is_known = false,
			});

			is_known.then(|| self.outside.add(operation))
		} else {
			None
		};

		self.known.insert(link, value);

		value
	}
}

/// What an output of the earlier match is, in one of the regions in it.
#[derive(Clone, Copy)]
enum Output {
	/// This output of the innermost match.
	Port(u16),
	/// A value from around the innermost match, by its value outside, if it has one.
	Around(Option<Link>),
}

/// A branch, of the earlier match or of one nested in it, that decides which branch the later match
/// takes.
struct Place {
	/// The branch to go into in each match, and the next match in it.
	path: Vec<(usize, Option<u32>)>,
	branch: Arc<Mutex<Branch>>,
	/// The branch that the later match takes.
	taken: u32,
	has_work: bool,
	/// The branch's arguments and results outside, where they have a value there.
	arguments: Vec<Option<Link>>,
	results: Vec<Option<Link>>,
	/// Each output of the earlier match.
	outputs: Vec<Output>,
}

impl Place {
	fn value(&self, output: usize) -> Option<Link> {
		match self.outputs[output] {
			Output::Port(port) => self.results[usize::from(port)],
			Output::Around(value) => value,
		}
	}
}

/// Finds the places that a later match runs from.
struct Search<'a> {
	moved: &'a Moved<'a>,
	outside: Outside,
	places: Vec<Place>,
}

impl Search<'_> {
	/// Adds the places in a match, given its arguments outside and what the outputs of the earliest match
	/// are here. It fails when a place decides nothing, or when there is work that is not a place's own.
	fn add(
		&mut self,
		matcher: &Match,
		inputs: &[Option<u16>],
		arguments: &[Option<Link>],
		outputs: &[Output],
		path: &[(usize, Option<u32>)],
	) -> Option<()> {
		for (id, arc) in matcher.branches.iter().enumerate() {
			let branch = arc.lock();
			let nodes = &branch.nodes;
			let sources = &branch.results().sources;
			let inputs: Vec<_> = inputs.iter().map(|&port| Some(sources[usize::from(port?)])).collect();
			let taken = self.moved.taken(nodes, &inputs).0;
			let mut values = Values { nodes, arguments, outside: &mut self.outside, known: HashMap::new() };

			if let Some(taken) = taken {
				self.places.push(Place {
					path: path.iter().copied().chain([(id, None)]).collect(),
					branch: Arc::clone(arc),
					taken,
					has_work: !only_tests(nodes, None),
					arguments: arguments.to_vec(),
					results: sources.iter().map(|&source| values.of(source)).collect(),
					outputs: outputs.to_vec(),
				});

				continue;
			}

			let next = self.moved.earlier(nodes, &inputs).next()?;

			if !only_tests(nodes, Some(next.id)) {
				return None;
			}

			let matcher = next.matcher.lock();
			let arguments: Vec<_> = matcher.arguments.iter().map(|&argument| values.of(argument)).collect();
			let outputs: Vec<_> = outputs
				.iter()
				.map(|&output| match output {
					Output::Port(port) => {
						let source = identity_source(nodes, sources[usize::from(port)]);

						if source.0 == next.id { Output::Port(source.1) } else { Output::Around(values.of(source)) }
					}
					Output::Around(_) => output,
				})
				.collect();
			let path: Vec<_> = path.iter().copied().chain([(id, Some(next.id))]).collect();

			self.add(&matcher, &next.outputs, &arguments, &outputs, &path)?;
		}

		Some(())
	}
}

/// A place's work, with all that moving it takes.
struct Work {
	place: Place,
	arguments: Vec<Link>,
	/// What the place's branch gives without the work.
	results: Vec<Link>,
}

impl Work {
	/// The work of `place`, unless some value has no equal outside of the earlier match.
	fn of(place: Place, others: &[Place], conditions: &[Option<u16>]) -> Option<Self> {
		// The later match's condition is still computed from what the place gives.
		if conditions.iter().flatten().any(|&port| place.value(port.into()).is_none()) {
			return None;
		}

		let arguments = place.arguments.iter().copied().collect::<Option<_>>()?;
		let results = (0..)
			.zip(&place.results)
			.map(|(port, &result)| {
				result.or_else(|| {
					let output = place.outputs.iter().position(|&output| matches!(output, Output::Port(of) if of == port))?;

					others.iter().find_map(|other| other.value(output))
				})
			})
			.collect::<Option<_>>()?;

		Some(Self { place, arguments, results })
	}
}

/// Gives a place's branch these results, which are values around `matcher`.
fn set_results(matcher: &mut Match, path: &[(usize, Option<u32>)], results: &[Link], constants: &HashMap<Link, Node>) {
	let here: Vec<_> = results.iter().map(|&result| argument(matcher, result)).collect();
	let count = matcher.argument_count();

	for branch in &matcher.branches {
		branch.lock().set_argument_count(count);
	}

	let &[(id, next), ref path @ ..] = path else { unreachable!("a place is in a match") };
	let mut branch = matcher.branches[id].lock();

	if let Some(next) = next {
		let Node::Match(next) = &branch.nodes[index(next)] else { unreachable!("the next match is a match") };
		let constants = here.iter().zip(results).filter_map(|(&here, result)| Some((here, constants.get(result)?.duplicate_operation())));

		set_results(&mut next.lock(), path, &here, &constants.collect());
	} else {
		let sources = here
			.into_iter()
			.zip(results)
			.map(|(here, result)| {
				constants.get(result).map_or(here, |constant| {
					branch.nodes.push(constant.duplicate_operation());

					Link(u32::try_from(branch.nodes.len() - 1).unwrap(), 0)
				})
			})
			.collect();

		branch.results_mut().sources = sources;
	}
}

/// The work to move from the places of `earlier`, and the nodes that compute the values it uses.
fn find(nodes: &[Node], moved: &Moved<'_>, earlier: &Earlier) -> Option<(Vec<Work>, Vec<Node>)> {
	let matcher = earlier.matcher.lock();
	let arguments: Vec<_> = matcher.arguments.iter().map(|&argument| Some(identity_source(nodes, argument))).collect();
	let outputs: Vec<_> = (0..matcher.result_count()).map(Output::Port).collect();
	let outside = Outside { base: nodes.len(), nodes: Vec::new() };
	let mut search = Search { moved, outside, places: Vec::new() };

	search.add(&matcher, &earlier.outputs, &arguments, &outputs, &[])?;

	let Search { outside, places, .. } = search;
	let mut taken = HashSet::new();
	let mut shared = HashSet::new();

	for place in &places {
		if index(place.taken) >= moved.matcher.branches.len() {
			return None;
		}

		if !taken.insert(place.taken) {
			shared.insert(place.taken);
		}
	}

	let (working, others): (Vec<_>, Vec<_>) = places.into_iter().partition(|place| place.has_work);

	if working.is_empty() || working.iter().any(|place| shared.contains(&place.taken)) {
		return None;
	}

	let conditions = &earlier.outputs[moved.matcher.arguments.len()..];
	let work = working.into_iter().map(|place| Work::of(place, &others, conditions)).collect::<Option<_>>()?;

	Some((work, outside.nodes))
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

/// Moves the work of the places of `earlier` into the match `id`, which runs from them.
fn put(nodes: &mut Vec<Node>, id: usize, earlier: &Earlier, work: &[Work]) {
	let Node::Match(later) = &nodes[id] else { unreachable!("the later match is a match") };
	let later = Arc::clone(later);
	let before = ancestors(nodes, id);
	let mut later = later.lock();
	let output_count = earlier.matcher.lock().result_count();
	let first_output = later.result_count();
	// The output of the earlier match that each argument is.
	let passed: Vec<_> = later
		.arguments
		.iter()
		.map(|&argument| {
			let Link(from, port) = identity_source(nodes, argument);

			(from == earlier.id).then_some(port)
		})
		.collect();
	let outputs: Vec<_> = (0..output_count).map(|port| argument(&mut later, Link(earlier.id, port))).collect();
	let work: HashMap<_, _> = work
		.iter()
		.map(|Work { place, arguments, .. }| {
			let arguments: Vec<_> = arguments.iter().map(|&link| argument(&mut later, link)).collect();
			let around: Vec<_> = place
				.outputs
				.iter()
				.map(|output| match *output {
					Output::Port(_) => None,
					Output::Around(value) => Some(argument(&mut later, value.expect("the value is known"))),
				})
				.collect();

			(index(place.taken), (place, arguments, around))
		})
		.collect();
	let argument_count = later.argument_count();

	for (id, branch) in later.branches.iter().enumerate() {
		let mut branch = branch.lock();

		branch.set_argument_count(argument_count);

		let given = if let Some((place, arguments, around)) = work.get(&id) {
			let own = branch.nodes.len();
			let results = copy_branch(&mut branch.nodes, &place.branch, arguments);
			let given: Vec<_> = place
				.outputs
				.iter()
				.zip(around)
				.map(|(output, around)| match *output {
					Output::Port(port) => results[usize::from(port)],
					Output::Around(_) => around.expect("the value is an argument"),
				})
				.collect();

			for node in &mut branch.nodes[..own] {
				node.for_each_mut_outer(|link| {
					if link.0 == Branch::ARGUMENTS_ID
						&& let Some(Some(port)) = passed.get(usize::from(link.1))
					{
						*link = given[usize::from(*port)];
					}
				});
			}

			given
		} else {
			outputs.clone()
		};

		branch.results_mut().sources.extend(given);
	}

	// What comes after the later match, or beside it, reads the outputs from there.
	for other in (0..nodes.len()).filter(|other| !before.contains(other)) {
		let mut node = core::mem::take(&mut nodes[other]);

		node.for_each_mut_outer(|link| {
			let Link(from, port) = identity_source(nodes, *link);

			if from == earlier.id {
				*link = Link(u32::try_from(id).unwrap(), first_output + port);
			}
		});
		nodes[other] = node;
	}
}

/// Moves work into the match `id` from the places it runs from, and gives the matches that changed.
pub fn run(nodes: &mut Vec<Node>, id: usize, moved: &Moved<'_>, inputs: &[Link]) -> Option<Simplified> {
	let inputs: Vec<_> = inputs.iter().copied().map(Some).collect();
	let (earlier, (work, outside)) =
		moved.earlier(nodes, &inputs).find_map(|earlier| find(nodes, moved, &earlier).map(|found| (earlier, found)))?;

	nodes.extend(outside);
	put(nodes, id, &earlier, &work);

	let constants = work
		.iter()
		.flat_map(|work| &work.results)
		.filter_map(|&link| {
			let node = &nodes[index(link.0)];

			matches!(node, Node::Path(_) | Node::I32(_) | Node::I64(_) | Node::F32(_) | Node::F64(_))
				.then(|| (link, node.duplicate_operation()))
		})
		.collect();

	for Work { place, results, .. } in &work {
		set_results(&mut earlier.matcher.lock(), &place.path, results, &constants);
	}

	let Node::Match(later) = &nodes[id] else { unreachable!("the later match is a match") };

	Some(Simplified { changed: true, matches: Vec::from([earlier.matcher, Arc::clone(later)]), repeats: Vec::new() })
}
