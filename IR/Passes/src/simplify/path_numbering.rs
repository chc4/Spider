//! Numbers the paths of each selection in the order that the graph chooses them, and writes a value
//! that can only be one path as that path.
//!
//! What numbers the ways out of a loop or a tangle of branches have is an accident of how blocks were
//! laid out. A path only means the branch it takes, so the numbers and the branches change together.
//!
//! A path can also stand for a number that the program has: `match n { path 0, path 1 }` gives path `n`.
//! A selection of such a path, or of others beside it, is made on the number. This is of numbers that the
//! program holds. A path that is chosen by a computation, such as a test, stays a path.

use alloc::sync::Arc;

use hashbrown::{HashMap, HashSet};
use parking_lot::Mutex;

use ir_graph::{
	Link, Node, Region,
	region::{Branch, Match, Repeat},
	tracer::identity_source,
};

use super::{common_node_eliminator::Signature, known_bits::Simplified, memory_chain::live_nodes};
use crate::{analysis::interpret::order, normalize::identity};

/// A path that a node takes: one that is chosen there, or that of an argument or an output.
#[derive(Clone, Copy)]
enum Source {
	/// The operands that are constants are counted in the order of the walk.
	Constant(usize, Option<u16>),
	Port(usize),
	/// Something that this pass does not follow.
	Unknown,
}

/// The paths that a port can have. A path that is never read does not count beside another.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Possible {
	/// Nothing gives the port a path that is known yet.
	Nothing,
	Only(Option<u16>),
	Several,
}

impl Possible {
	fn or(self, other: Self) -> Self {
		match (self, other) {
			(Self::Nothing | Self::Only(None), other) if other != Self::Nothing => other,
			(this, Self::Nothing | Self::Only(None)) => this,
			(this, other) if this == other => this,
			_ => Self::Several,
		}
	}
}

/// What a walk changes.
#[derive(Default)]
struct Changes {
	/// The new path of each of these constants.
	constants: HashMap<usize, Option<u16>>,
	/// The branches of these selections, by their old numbers in the order of the new ones.
	selections: HashMap<usize, Vec<u16>>,
	/// The path to use in place of each of these ports.
	ports: HashMap<usize, Option<u16>>,
	/// The number to use in place of each of these constants.
	numbers: HashMap<usize, i32>,
	/// The ports to use the number of in place of the path that stands for it.
	copies: HashSet<usize>,
	/// The selections that are made on a number.
	on_numbers: HashSet<usize>,
}

impl Changes {
	fn is_empty(&self) -> bool {
		self.ports.is_empty() && self.selections.is_empty() && self.constants.is_empty() && self.on_numbers.is_empty()
	}
}

/// A path that stands for a number.
struct Numbered {
	/// The number, in the region that has the path.
	number: Link,
	/// The path that stands for each number.
	paths: Vec<u16>,
}

/// What a search back from a port finds.
#[derive(Default)]
struct Reach {
	/// The ports that a path can pass through on its way to the port.
	ports: HashSet<usize>,
	/// The constants among them, in the order that the search reaches them.
	constants: Vec<(usize, Option<u16>)>,
	/// The ports where the search ended.
	ends: Vec<usize>,
	/// Whether the port can have something that is not known.
	has_unknown: bool,
}

/// A match on a path.
struct Choice {
	/// Where the path comes from.
	port: usize,
	/// For each branch, the first one that gives the same as it does.
	same: Vec<u16>,
}

/// What a branch without work gives.
#[derive(PartialEq, Eq)]
enum Given {
	Argument(u16),
	Constant(Signature),
}

fn given(branch: &Branch) -> Option<Vec<Given>> {
	let given = |&link: &Link| {
		let Link(id, port) = identity_source(&branch.nodes, link);

		if id == Branch::ARGUMENTS_ID {
			return Some(Given::Argument(port));
		}

		match &branch.nodes[usize::try_from(id).unwrap()] {
			node @ (Node::Path(_) | Node::I32(_) | Node::I64(_) | Node::F32(_) | Node::F64(_)) => {
				Signature::of(node).map(Given::Constant)
			}
			_ => None,
		}
	};

	branch.results().sources.iter().map(given).collect()
}

fn same_branches(matcher: &Match) -> Vec<u16> {
	let given: Vec<_> = matcher.branches.iter().map(|branch| given(&branch.lock())).collect();
	let first = |(index, this): (usize, &Option<Vec<Given>>)| {
		given[..index].iter().position(|other| this.is_some() && other == this).unwrap_or(index)
	};

	given.iter().enumerate().map(|branch| u16::try_from(first(branch)).unwrap()).collect()
}

/// Whether a node gives values that the program holds, and not ones that it computes there.
const fn is_held(node: &Node) -> bool {
	matches!(
		node,
		Node::FunctionArguments(_)
			| Node::BranchArguments(_)
			| Node::RepeatArguments(_)
			| Node::Match(_) | Node::Repeat(_)
			| Node::Apply(_) | Node::MemoryLoad(_)
	)
}

/// The path that each of `count` branches gives, when no two give the same.
fn one_path_each(sources: &[Source], count: usize) -> Option<Vec<u16>> {
	let path = |source: &Source| match *source {
		Source::Constant(_, path) => path,
		Source::Port(_) | Source::Unknown => None,
	};
	let paths: Vec<u16> = sources.iter().map(path).collect::<Option<_>>()?;
	let is_repeated = |(index, path)| paths[..index].contains(path);

	(paths.len() == count && !paths.iter().enumerate().any(is_repeated)).then_some(paths)
}

/// A walk over the regions of a function that finds every path in them. Two walks count the same
/// operands and selections, so the second can apply what follows from the first.
#[derive(Default)]
struct Walk {
	constants: usize,
	/// The matches on a path that is not a constant.
	selections: Vec<Choice>,
	/// The ports whose path is whether a loop goes on, which has a fixed meaning.
	continuations: Vec<usize>,
	/// Where the path of each argument and output comes from.
	ports: Vec<Vec<Source>>,
	/// The ports whose path stands for a number.
	copies: HashMap<usize, Numbered>,

	/// The ports that some operand or selection uses.
	used: HashSet<usize>,

	changes: Changes,
	/// How many changes are applied so far.
	applied: usize,
	/// How many regions of the function are being walked.
	depth: usize,
	result: Simplified,
}

/// The paths among the values of a region that is being walked.
type Paths = HashMap<Link, usize>;

impl Walk {
	fn use_port(&mut self, nodes: &mut Vec<Node>, port: usize, link: &mut Link) {
		self.used.insert(port);

		if let Some(&path) = self.changes.ports.get(&port) {
			*link = Node::add_path_into(nodes, path);
			self.applied += 1;
		} else if self.changes.copies.contains(&port) {
			*link = self.copies[&port].number;
			self.applied += 1;
		}
	}

	fn source(&mut self, nodes: &mut Vec<Node>, paths: &Paths, link: &mut Link) -> Option<Source> {
		let source = identity_source(nodes, *link);

		if let Some(&port) = paths.get(&source) {
			self.use_port(nodes, port, link);

			return Some(Source::Port(port));
		}

		let Node::Path(path) = nodes[usize::try_from(source.0).unwrap()] else {
			return None;
		};
		let id = self.constants;

		self.constants += 1;

		if let Some(&new) = self.changes.constants.get(&id) {
			*link = Node::add_path_into(nodes, new);
			self.applied += 1;
		} else if let Some(&number) = self.changes.numbers.get(&id) {
			*link = Node::add_i32_into(nodes, number);
			self.applied += 1;
		}

		Some(Source::Constant(id, path))
	}

	fn sources(&mut self, nodes: &mut Vec<Node>, paths: &Paths, links: &mut [Link]) -> Vec<Option<Source>> {
		links.iter_mut().map(|link| self.source(nodes, paths, link)).collect()
	}

	/// Adds a port for each value that is a path, and gives those that `id` has.
	fn add_ports(&mut self, id: u32, sources: &[Option<Source>], paths: &mut Paths) -> Vec<Option<usize>> {
		(0..)
			.zip(sources)
			.map(|(port, &source)| {
				let index = self.ports.len();

				self.ports.push(Vec::from([source?]));
				paths.insert(Link(id, port), index);

				Some(index)
			})
			.collect()
	}

	/// Walks a region whose arguments are the given values, and gives the values of its results.
	fn region(&mut self, nodes: &mut Vec<Node>, mut paths: Paths) -> Vec<Option<Source>> {
		let mut results = Vec::new();
		let before = self.applied;

		self.depth += 1;

		// What nothing uses does not keep a path's number.
		let live = live_nodes(nodes);

		for id in order(nodes).into_iter().filter(|&id| live[id]) {
			let output = u32::try_from(id).unwrap();

			match &nodes[id] {
				Node::Match(matcher) => {
					let matcher = Arc::clone(matcher);
					let sources = self.matcher(nodes, &paths, &matcher);
					let matcher = matcher.lock();
					let number = identity_source(nodes, matcher.condition);
					let is_number = !matcher.is_on_path && is_held(&nodes[usize::try_from(number.0).unwrap()]);

					for (port, sources) in (0..).zip(sources) {
						if !sources.is_empty() {
							if is_number
								&& let Some(paths) = one_path_each(&sources, matcher.branches.len())
							{
								self.copies.insert(self.ports.len(), Numbered { number, paths });
							}

							paths.insert(Link(output, port), self.ports.len());
							self.ports.push(sources);
						}
					}
				}
				Node::Repeat(repeat) => {
					let repeat = Arc::clone(repeat);
					let sources = self.repeat(nodes, &paths, &repeat);

					self.add_ports(output, &sources, &mut paths);
				}
				Node::BranchResults(_) | Node::RepeatResults(_) => {
					let mut node = core::mem::take(&mut nodes[id]);

					if let Node::BranchResults(ends) = &mut node {
						results = self.sources(nodes, &paths, &mut ends.sources);
					} else if let Node::RepeatResults(ends) = &mut node {
						results = self.sources(nodes, &paths, &mut ends.sources);

						if let Some(&port) = paths.get(&identity_source(nodes, ends.condition)) {
							self.continuations.push(port);
						}
					}

					nodes[id] = node;
				}
				_ => {}
			}
		}

		self.depth -= 1;

		if self.applied != before {
			identity::remove(nodes);
		}

		results
	}

	/// Walks a match, and gives where the path of each output comes from.
	fn matcher(&mut self, nodes: &mut Vec<Node>, paths: &Paths, region: &Arc<Mutex<Match>>) -> Vec<Vec<Source>> {
		let mut matcher = region.lock();
		let mut selection = None;
		let before = self.applied;
		let sources = self.sources(nodes, paths, &mut matcher.arguments);

		if let Some(&port) = paths.get(&identity_source(nodes, matcher.condition)) {
			let id = self.selections.len();

			self.selections.push(Choice { port, same: same_branches(&matcher) });

			selection = self.changes.selections.remove(&id);

			if self.changes.on_numbers.contains(&id) {
				matcher.is_on_path = false;
			}

			self.use_port(nodes, port, &mut matcher.condition);
		}

		let mut outputs: Vec<Vec<Option<Source>>> = alloc::vec![Vec::new(); matcher.result_count().into()];
		let mut arguments = Paths::new();

		self.add_ports(0, &sources, &mut arguments);

		for branch in &matcher.branches {
			let results = self.region(&mut branch.lock().nodes, arguments.clone());

			for (output, result) in outputs.iter_mut().zip(results) {
				output.push(result);
			}
		}

		if let Some(old) = selection {
			matcher.branches = old.iter().map(|&path| Arc::clone(&matcher.branches[usize::from(path)])).collect();
			self.applied += 1;
		}

		if self.applied != before && self.depth == 1 {
			self.result.matches.push(Arc::clone(region));
		}

		let is_path = |output: &Vec<Option<Source>>| output.iter().any(Option::is_some);
		let known = |source: Option<Source>| source.unwrap_or(Source::Unknown);

		outputs
			.into_iter()
			.map(|output| if is_path(&output) { output.into_iter().map(known).collect() } else { Vec::new() })
			.collect()
	}

	/// Walks a loop, and gives the values of its results.
	fn repeat(&mut self, nodes: &mut Vec<Node>, paths: &Paths, region: &Arc<Mutex<Repeat>>) -> Vec<Option<Source>> {
		let mut repeat = region.lock();
		let before = self.applied;
		let sources = self.sources(nodes, paths, &mut repeat.arguments);
		let mut arguments = Paths::new();
		let ports = self.add_ports(0, &sources, &mut arguments);
		let results = self.region(&mut repeat.nodes, arguments);

		for (port, &result) in ports.into_iter().zip(&results) {
			if let Some(port) = port {
				self.ports[port].push(result.unwrap_or(Source::Unknown));
			}
		}

		if self.applied != before && self.depth == 1 {
			self.result.repeats.push(Arc::clone(region));
		}

		results
	}

	/// Searches back from a port to the constants, and no further than the ports where it `ends`.
	fn reach(&self, port: usize, ends: impl Fn(usize) -> bool) -> Reach {
		let mut reach = Reach { ports: HashSet::from([port]), ..Reach::default() };
		let mut work = Vec::from([Source::Port(port)]);

		while let Some(source) = work.pop() {
			match source {
				Source::Constant(id, path) => reach.constants.push((id, path)),
				Source::Unknown => reach.has_unknown = true,
				Source::Port(port) if ends(port) => reach.ends.push(port),
				Source::Port(port) => {
					work.extend(self.ports[port].iter().rev().filter(|source| match source {
						Source::Constant(..) | Source::Unknown => true,
						Source::Port(port) => reach.ports.insert(*port),
					}));
				}
			}
		}

		reach
	}

	/// What each selection can have, and whether nothing else reads a path that it has, so that its paths can
	/// be written in another way.
	fn selected(&self) -> Vec<(Reach, bool)> {
		let reaches: Vec<_> = self.selections.iter().map(|choice| self.reach(choice.port, |_| false)).collect();
		let continuations: HashSet<usize> =
			self.continuations.iter().flat_map(|&port| self.reach(port, |_| false).ports).collect();
		let is_own = |(id, reach): (usize, &Reach)| {
			!reach.has_unknown
				&& reach.ports.is_disjoint(&continuations)
				&& reaches.iter().enumerate().all(|(other, theirs)| other == id || reach.ports.is_disjoint(&theirs.ports))
		};
		let own: Vec<_> = reaches.iter().enumerate().map(is_own).collect();

		reaches.into_iter().zip(own).collect()
	}

	/// The path of each used port that can only have one.
	fn only_paths(&self) -> HashMap<usize, Option<u16>> {
		let mut possible = alloc::vec![Possible::Nothing; self.ports.len()];

		loop {
			let mut changed = false;

			for (port, sources) in self.ports.iter().enumerate() {
				let new = sources.iter().fold(possible[port], |all, &source| {
					all.or(match source {
						Source::Constant(_, path) => Possible::Only(path),
						Source::Port(port) => possible[port],
						Source::Unknown => Possible::Several,
					})
				});

				changed |= new != possible[port];
				possible[port] = new;
			}

			if !changed {
				break;
			}
		}

		self.used
			.iter()
			.filter_map(|&port| match possible[port] {
				Possible::Only(path) => Some((port, path)),
				Possible::Nothing | Possible::Several => None,
			})
			.collect()
	}

	/// Makes selections on a number, where every path that they are of is a constant or stands for a number in
	/// the same way.
	fn on_numbers(&self) -> Changes {
		let mut changes = Changes::default();

		for ((id, choice), (_, is_own)) in self.selections.iter().enumerate().zip(self.selected()) {
			let Reach { constants, ends, .. } = self.reach(choice.port, |port| self.copies.contains_key(&port));
			let mut copies = ends.iter().map(|port| &self.copies[port].paths);
			let Some(paths) = copies.next() else {
				continue;
			};
			// A path that is not read can have any number, so it has that of `forget_unread`.
			let number = |path: Option<u16>| path.map_or(Some(0), |path| paths.iter().position(|&other| other == path));
			let numbers: Option<Vec<_>> =
				constants.iter().map(|&(id, path)| Some((id, i32::try_from(number(path)?).unwrap()))).collect();
			let is_every_branch = paths.len() == choice.same.len() && paths.iter().all(|&path| usize::from(path) < paths.len());

			if let Some(numbers) = numbers
				&& is_own && is_every_branch
				&& copies.all(|other| other == paths)
			{
				changes.numbers.extend(numbers);
				changes.copies.extend(ends);
				changes.selections.insert(id, paths.clone());
				changes.on_numbers.insert(id);
			}
		}

		changes
	}

	/// The new numbers of the paths of each selection, where they differ.
	fn renumbered(&self) -> Changes {
		let mut changes = Changes::default();

		for (id, ((Reach { constants, .. }, is_own), Choice { same, .. })) in self.selected().iter().zip(&self.selections).enumerate() {
			let mut order: Vec<u16> = Vec::new();

			// A path that the selection has no branch for reaches it only where it is not read.
			let branch = |path: Option<u16>| same.get(usize::from(path?)).copied();

			for path in constants.iter().filter_map(|&(_, path)| branch(path)) {
				if !order.contains(&path) {
					order.push(path);
				}
			}

			let is_ordered = order.len() == same.len()
				&& order.is_sorted()
				&& constants.iter().all(|&(_, path)| branch(path) == path);

			if order.is_empty() || is_ordered || !is_own {
				continue;
			}

			// A match has at least two branches, so one with a single outcome only gives its paths one number.
			let is_match = order.len() > 1;

			for &(constant, path) in constants {
				let position = order.iter().position(|&old| Some(old) == branch(path));
				let new = position.map(|new| if is_match { u16::try_from(new).unwrap() } else { order[new] });

				if new != path {
					changes.constants.insert(constant, new);
				}
			}

			if is_match {
				changes.selections.insert(id, order);
			}
		}

		changes
	}
}

/// Whether a loop's body reads what it is given for a carry.
pub(crate) fn reads_carry(repeat: &Repeat, port: u16) -> bool {
	let live = live_nodes(&repeat.nodes);
	let mut is_read = false;

	for (node, _) in repeat.nodes.iter().zip(live).filter(|&(_, is_live)| is_live) {
		node.for_each_outer(|link| is_read |= link == Link(Repeat::ARGUMENTS_ID, port));
	}

	is_read
}

/// Writes one constant where a loop starts with one that it never reads: 0, or no path. A carry like this has
/// a value only after the loop, and any constant would do before it.
pub fn forget_unread(nodes: &mut Vec<Node>) -> bool {
	let mut changed = false;

	for id in 0..nodes.len() {
		let Node::Repeat(repeat) = &nodes[id] else {
			continue;
		};
		let repeat = Arc::clone(repeat);
		let mut repeat = repeat.lock();

		for port in 0..repeat.argument_count() {
			let initial = identity_source(nodes, repeat.arguments[usize::from(port)]);
			let unread = match nodes[usize::try_from(initial.0).unwrap()] {
				Node::I32(value) if value != 0 => Node::I32(0),
				Node::Path(Some(_)) => Node::Path(None),
				_ => continue,
			};

			if !reads_carry(&repeat, port) {
				repeat.arguments[usize::from(port)] = Link(u32::try_from(nodes.len()).unwrap(), 0);
				nodes.push(unread);
				changed = true;
			}
		}
	}

	changed
}

/// Rewrites the paths of a function's regions. Any other region is left to the walk of its function,
/// which sees where every path comes from.
pub fn number(region: &mut Region) -> Simplified {
	if !matches!(region, Region::Function(_)) {
		return Simplified::default();
	}

	let mut found = Walk::default();
	let _ = found.region(region.nodes_mut(), Paths::new());
	let ports = found.only_paths();
	// A port that goes away can leave fewer paths, and a selection on a number has none.
	let mut changes = Changes { ports, ..Changes::default() };

	if changes.is_empty() {
		changes = found.on_numbers();
	}

	if changes.is_empty() {
		changes = found.renumbered();
	}

	if changes.is_empty() {
		return Simplified::default();
	}

	let mut walk = Walk { changes, ..Walk::default() };
	let _ = walk.region(region.nodes_mut(), Paths::new());

	walk.result.changed = true;
	walk.result
}
