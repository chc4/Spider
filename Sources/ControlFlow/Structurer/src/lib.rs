//! Restructures control flow with Reissmann et al.'s
//! "Efficient Control Flow Restructuring for GPUs".
#![no_std]

extern crate alloc;

use control_flow_graph::ControlFlowGraph;

use self::{
	branch::bulk::Bulk as Branch, repeat::bulk::Bulk as Repeat,
	single_exit_patcher::SingleExitPatcher,
};

mod branch;
mod repeat;
mod single_exit_patcher;

/// Restructures a control flow graph into structured control flow.
pub struct ControlFlowStructurer {
	repeat: Repeat,
	branch: Branch,

	single_exit_patcher: SingleExitPatcher,
}

impl ControlFlowStructurer {
	#[must_use]
	/// Creates a new control flow structurer.
	pub const fn new() -> Self {
		Self {
			repeat: Repeat::new(),
			branch: Branch::new(),

			single_exit_patcher: SingleExitPatcher::new(),
		}
	}

	/// Identifies and restructures repeat (loop) regions.
	pub fn handle_repeats(&mut self, graph: &mut ControlFlowGraph, entry: u16, exit: u16) {
		self.repeat.run(graph, entry, exit);
	}

	/// Patches multi-exit regions into single-exit regions.
	pub fn handle_exits(&mut self, graph: &mut ControlFlowGraph, entry: u16, exit: u16) {
		self.single_exit_patcher.run(graph, entry, exit);
	}

	/// Disables repeat edges in the graph.
	pub fn disable_repeats(&self, graph: &mut ControlFlowGraph) {
		for &(entry, latch) in self.repeat.regions() {
			graph.replace_edge(latch, entry, latch);
		}
	}

	/// Enables repeat edges in the graph.
	pub fn enable_repeats(&self, graph: &mut ControlFlowGraph) {
		for &(entry, latch) in self.repeat.regions() {
			graph.replace_edge(latch, latch, entry);
		}
	}

	/// Restructures branch regions in the graph.
	pub fn handle_branches(&mut self, graph: &mut ControlFlowGraph, entry: u16, exit: u16) {
		self.branch.run(graph, entry, exit);
	}

	/// Runs the full restructuring pipeline on the graph.
	///
	/// # Panics
	///
	/// Panics if `entry` has a predecessor.
	pub fn run(&mut self, graph: &mut ControlFlowGraph, entry: u16, exit: u16) {
		assert!(graph.predecessors(entry).next().is_none(), "nothing may jump to the entry of a function");

		self.handle_repeats(graph, entry, exit);
		self.handle_exits(graph, entry, exit);
		self.disable_repeats(graph);
		self.handle_branches(graph, entry, exit);
		self.enable_repeats(graph);
	}
}

impl Default for ControlFlowStructurer {
	fn default() -> Self {
		Self::new()
	}
}

#[cfg(test)]
mod tests {
	extern crate std;

	use alloc::vec::Vec;
	use std::collections::HashSet;

	use control_flow_graph::instruction::{Instruction, Name, PathConstant};
	use proptest::prelude::*;

	use super::*;

	/// The path in each of `Name::PATHS`, or `None` before the current round of the innermost loop
	/// assigns it.
	type Paths = [Option<u16>; 3];

	/// A graph whose blocks each go to the next one and to any others given but the first, which a
	/// function only starts at.
	fn graph(jumps: &[Vec<prop::sample::Index>]) -> ControlFlowGraph {
		let mut graph = ControlFlowGraph::new();
		let blocks: Vec<u16> = (0..=jumps.len()).map(|_| graph.add_no_operation()).collect();

		for (id, targets) in jumps.iter().enumerate() {
			let mut successors: Vec<u16> = targets.iter().map(|target| *target.get(&blocks[1..])).collect();

			successors.push(blocks[id + 1]);
			successors.sort_unstable();
			successors.dedup();
			successors.into_iter().for_each(|to| graph.add_edge(blocks[id], to));
		}

		graph
	}

	fn assign(graph: &ControlFlowGraph, id: u16, paths: &mut Paths) {
		if let &[Instruction::PathConstant(PathConstant { destination, path })] = graph.instructions(id) {
			paths[usize::from(destination)] = path;
		}
	}

	proptest! {
		#![proptest_config(ProptestConfig::with_cases(4096))]

		/// `Name::PATHS` says so, and a lifter carries no other path around a loop.
		#[test]
		fn every_round_assigns_the_paths_it_selects_on(
			jumps in prop::collection::vec(prop::collection::vec(any::<prop::sample::Index>(), 0..3), 1..12)
		) {
			let mut graph = graph(&jumps);
			let exit = graph.add_no_operation();
			let mut structurer = ControlFlowStructurer::new();

			structurer.run(&mut graph, 0, exit);

			let headers: HashSet<u16> = structurer.repeat.regions().iter().map(|&(entry, _)| entry).collect();
			let mut seen = HashSet::new();
			let mut work: Vec<(u16, Paths)> = alloc::vec![(0, [None; 3])];

			while let Some((id, mut paths)) = work.pop() {
				if headers.contains(&id) {
					for name in Name::PATHS {
						if graph.selection(id) != Some(name) {
							paths[name as usize] = None;
						}
					}
				}
				if !seen.insert((id, paths)) {
					continue;
				}
				assign(&graph, id, &mut paths);
				if let Some(name) = graph.selection(id) {
					let path = paths[name as usize];
					prop_assert!(path.is_some(), "block {id} selects on a path that nothing assigned");
					let next = graph.successors(id).nth(path.unwrap().into());
					prop_assert!(next.is_some(), "block {id} has no path {path:?}");
					work.push((next.unwrap(), paths));
				} else {
					work.extend(graph.successors(id).map(|next| (next, paths)));
				}
			}
			prop_assert!(seen.iter().any(|&(id, _)| id == exit));
		}
	}
}
