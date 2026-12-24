//! Numbers the paths of each selection in the order that the graph chooses them, and writes a value
//! that can only be one path as that path.
//!
//! What numbers the ways out of a loop or a tangle of branches have is an accident of how blocks were
//! laid out. A path only means the branch it takes, so the numbers and the branches change together.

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

					for (port, sources) in (0..).zip(sources) {
						if !sources.is_empty() {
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
			self.use_port(nodes, port, &mut matcher.condition);
		}

		let mut outputs = alloc::vec![Vec::new(); matcher.result_count().into()];
		let mut arguments = Paths::new();

		self.add_ports(0, &sources, &mut arguments);

		for branch in &matcher.branches {
			let results = self.region(&mut branch.lock().nodes, arguments.clone());

			for (output, result) in outputs.iter_mut().zip(results) {
				output.extend(result);
			}
		}

		if let Some(old) = selection {
			matcher.branches = old.iter().map(|&path| Arc::clone(&matcher.branches[usize::from(path)])).collect();
			self.applied += 1;
		}

		if self.applied != before && self.depth == 1 {
			self.result.matches.push(Arc::clone(region));
		}

		outputs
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
				self.ports[port].extend(result);
			}
		}

		if self.applied != before && self.depth == 1 {
			self.result.repeats.push(Arc::clone(region));
		}

		results
	}

	/// The ports that a path can pass through on its way to a port, and the constants among them, in
	/// the order that a search from the port reaches them.
	fn reach(&self, port: usize) -> (HashSet<usize>, Vec<(usize, Option<u16>)>) {
		let mut seen = HashSet::from([port]);
		let mut constants = Vec::new();
		let mut work = Vec::from([Source::Port(port)]);

		while let Some(source) = work.pop() {
			match source {
				Source::Constant(id, path) => constants.push((id, path)),
				Source::Port(port) => {
					work.extend(self.ports[port].iter().rev().filter(|source| match source {
						Source::Constant(..) => true,
						Source::Port(port) => seen.insert(*port),
					}));
				}
			}
		}

		(seen, constants)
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

	/// The new numbers of the paths of each selection, where they differ.
	fn renumbered(&self) -> Changes {
		let mut changes = Changes::default();
		let reaches: Vec<_> = self.selections.iter().map(|choice| self.reach(choice.port)).collect();
		let continuations: HashSet<usize> = self.continuations.iter().flat_map(|&port| self.reach(port).0).collect();

		for (id, ((ports, constants), Choice { same, .. })) in reaches.iter().zip(&self.selections).enumerate() {
			let mut order: Vec<u16> = Vec::new();

			// A path that the selection has no branch for reaches it only where it is not read.
			let branch = |path: Option<u16>| same.get(usize::from(path?)).copied();

			for path in constants.iter().filter_map(|&(_, path)| branch(path)) {
				if !order.contains(&path) {
					order.push(path);
				}
			}

			// A path that something else also reads keeps its number.
			let is_shared = |(other, (theirs, _)): (usize, &(HashSet<usize>, _))| other != id && !ports.is_disjoint(theirs);
			let is_ordered = order.len() == same.len()
				&& order.is_sorted()
				&& constants.iter().all(|&(_, path)| branch(path) == path);

			if order.is_empty()
				|| is_ordered
				|| !ports.is_disjoint(&continuations)
				|| reaches.iter().enumerate().any(is_shared)
			{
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

/// Rewrites the paths of a function's regions. Any other region is left to the walk of its function,
/// which sees where every path comes from.
pub fn number(region: &mut Region) -> Simplified {
	if !matches!(region, Region::Function(_)) {
		return Simplified::default();
	}

	let mut found = Walk::default();
	let _ = found.region(region.nodes_mut(), Paths::new());
	let ports = found.only_paths();
	// A port that goes away can leave fewer paths to number.
	let changes = if ports.is_empty() { found.renumbered() } else { Changes { ports, ..Changes::default() } };

	if changes.ports.is_empty() && changes.selections.is_empty() && changes.constants.is_empty() {
		return Simplified::default();
	}

	let mut walk = Walk { changes, ..Walk::default() };
	let _ = walk.region(region.nodes_mut(), Paths::new());

	walk.result.changed = true;
	walk.result
}
