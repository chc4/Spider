//! Fixpoint optimization driver that composes the region-local passes.

extern crate alloc;

use alloc::sync::Arc;

use parking_lot::Mutex;

use ir_graph::{Region, Shape, region::Function, region_driver};
use ir_passes::{
	catalog::{OptimizationStages, Optimizations},
	motion::{HeadControlledLoopInverter, InvariantPortMover, canonicalize_repeat_condition, merge_loops, move_chosen_match, move_loop_exits},
	normalize::{ConstantIsolator, DeadPortEliminator, TopologicalCompactor, identity},
	simplify::{CommonNodeEliminator, conditions, control_folder, isle, known_bits, memory_chain, order_weakening, path_numbering},
};

/// Provide the resolved policy consumed by one optimizer run.
#[derive(Debug, PartialEq, Eq)]
pub struct OptimizationConfiguration {
	/// Select the enabled transformations.
	pub optimizations: Optimizations,
	/// Limit each graph-changing fixpoint phase to this many rounds.
	pub round_limit: u32,
	/// Stop rewriting after this many rewrites, so that bisection finds the one that
	/// makes a difference. A graph is well formed and does the same after any number of them.
	pub rewrite_limit: usize,
}

impl OptimizationConfiguration {
	/// Create a configuration without limits.
	#[must_use]
	pub const fn with_maximum_rounds(optimizations: Optimizations) -> Self {
		Self {
			optimizations,
			round_limit: u32::MAX,
			rewrite_limit: usize::MAX,
		}
	}
}

/// A pass that changed a region, once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rewrite {
	/// Name the pass.
	pub pass: &'static str,
	/// Name the kind of the region that the pass ran on.
	pub region: &'static str,
}

/// Compose the region-local passes into a fixpoint optimization loop.
pub struct Optimizer {
	topological_compactor: TopologicalCompactor,
	head_controlled_loop_inverter: HeadControlledLoopInverter,
	invariant_port_mover: InvariantPortMover,
	common_node_eliminator: CommonNodeEliminator,
	constant_isolator: ConstantIsolator,
	dead_port_eliminator: DeadPortEliminator,
	rewrites: Vec<Rewrite>,
}

impl Optimizer {
	/// Create reusable optimizer scratch state.
	#[must_use]
	pub fn new() -> Self {
		Self {
			topological_compactor: TopologicalCompactor::new(),
			head_controlled_loop_inverter: HeadControlledLoopInverter::new(),
			invariant_port_mover: InvariantPortMover::new(),
			common_node_eliminator: CommonNodeEliminator::new(),
			constant_isolator: ConstantIsolator::new(),
			dead_port_eliminator: DeadPortEliminator::new(),
			rewrites: Vec::new(),
		}
	}

	/// The rewrites of the last run, in order.
	#[must_use]
	pub fn rewrites(&self) -> &[Rewrite] {
		&self.rewrites
	}

	/// Runs a pass on a region unless the run is at its limit: whether the pass changed anything.
	fn rewrite(
		&mut self,
		region: &mut Region,
		configuration: &OptimizationConfiguration,
		pass: &'static str,
		run: impl FnOnce(&mut Self, &mut Region) -> bool,
	) -> bool {
		if self.rewrites.len() >= configuration.rewrite_limit || !run(self, region) {
			return false;
		}
		let region = match region {
			Region::Function(_) => "function",
			Region::Branch(_) => "branch",
			Region::Repeat(_) => "loop",
		};
		self.rewrites.push(Rewrite { pass, region });

		true
	}

	/// One round of the generic passes: whether it changed anything, and what each pass that rewrites
	/// nested regions changed, since those must be optimized again.
	fn run_generic_round(
		&mut self,
		region: &mut Region,
		configuration: &OptimizationConfiguration,
		optimization_stages: OptimizationStages,
	) -> (bool, Vec<known_bits::Simplified>) {
		let optimizations = &configuration.optimizations;
		let mut changed = false;
		let mut simplified = Vec::new();
		let mut nested = |result: known_bits::Simplified| {
			let changed = result.changed;
			simplified.push(result);
			changed
		};
		macro_rules! pass {
			($enabled:expr, $name:literal, $run:expr) => {
				if $enabled {
					changed |= self.rewrite(region, configuration, $name, $run);
				}
			};
		}

		// The other passes write what is left of a path differently, so they wait until no match moves.
		pass!(optimizations.move_chosen_match, "move-chosen-match", |_, region| {
			nested(move_chosen_match(region.nodes_mut()))
		});
		if changed {
			return (changed, simplified);
		}
		pass!(optimization_stages.control_folder, "control-folder", |_, region| {
			nested(control_folder::run(region.nodes_mut(), optimizations))
		});
		pass!(optimizations.merge_loops, "merge-loops", |_, region| {
			nested(merge_loops(region.nodes_mut()))
		});
		pass!(optimizations.move_loop_exits, "move-loop-exits", |_, region| {
			nested(move_loop_exits(region.nodes_mut()))
		});
		pass!(optimizations.move_invariant_ports, "invariant-port-mover", |this, region| {
			nested(this.invariant_port_mover.run(region.nodes_mut()))
		});
		pass!(true, "dead-port-eliminator", |this, region| {
			this.dead_port_eliminator.run(region.nodes_mut())
		});
		pass!(optimization_stages.match_output_reductions, "match-output-reducer", |_, region| {
			isle::reduce_match_outputs(region.nodes_mut(), optimizations)
		});
		pass!(optimizations.eliminate_common_nodes, "common-node-eliminator", |this, region| {
			this.common_node_eliminator.run(region.nodes_mut())
		});
		pass!(optimizations.weaken_order, "weaken-order", |_, region| {
			order_weakening::weaken(region.nodes_mut())
		});
		pass!(optimizations.forward_loads_along_chain, "forward-loads", |_, region| {
			memory_chain::forward_loads(region.nodes_mut())
		});
		pass!(optimizations.hoist_loads_from_branches, "hoist-loads-from-branches", |_, region| {
			nested(memory_chain::hoist_loads_from_branches(region.nodes_mut()))
		});
		pass!(optimizations.forward_loads_out_of_regions, "forward-loads-out-of-regions", |_, region| {
			nested(memory_chain::forward_loads_out_of_regions(region.nodes_mut()))
		});
		pass!(optimizations.canonicalize_conditions, "conditions", |_, region| {
			nested(conditions::simplify(region, optimizations.move_chosen_match))
		});
		pass!(optimizations.number_paths, "number-paths", |_, region| {
			nested(path_numbering::number(region))
		});
		pass!(optimizations.number_paths, "forget-unread", |_, region| {
			path_numbering::forget_unread(region.nodes_mut())
		});
		pass!(optimizations.simplify_known_bits, "known-bits", |_, region| {
			nested(known_bits::simplify(region, optimizations.fold_constant_outputs))
		});
		pass!(optimizations.eliminate_dead_stores, "dead-stores", |_, region| {
			memory_chain::eliminate_dead_stores(region.nodes_mut())
		});
		pass!(optimizations.eliminate_dead_stores, "dead-reads", |_, region| {
			memory_chain::untie_dead_reads(region.nodes_mut())
		});
		pass!(optimizations.eliminate_dead_stores, "redundant-stores", |_, region| {
			memory_chain::eliminate_redundant_stores(region.nodes_mut())
		});
		pass!(optimization_stages.isle_rewrites, "isle", |_, region| {
			isle::run(region.nodes_mut(), optimizations)
		});

		(changed, simplified)
	}

	/// Optimizes again, deepest first, the regions nested in a region that a pass running on it
	/// rewrote: they were optimized before it, so what the rewrite enables in them would be left
	/// undone, and the result would depend on the order regions are visited in.
	fn reoptimize_nested(
		&mut self,
		simplified: &known_bits::Simplified,
		configuration: &OptimizationConfiguration,
		optimization_stages: OptimizationStages,
		lower_target_nodes: &mut dyn FnMut(&mut Region, &Optimizations) -> known_bits::Simplified,
	) {
		let mut visit = |mut region: Region| {
			self.optimize_region(&mut region, configuration, optimization_stages, lower_target_nodes);
			self.finalize(&mut region);
		};
		for region in &simplified.matches {
			region_driver::run_match(region, &mut visit);
		}
		for region in &simplified.repeats {
			region_driver::run_repeat(region, &mut visit);
		}
	}

	fn optimize_region(
		&mut self,
		region: &mut Region,
		configuration: &OptimizationConfiguration,
		optimization_stages: OptimizationStages,
		lower_target_nodes: &mut dyn FnMut(&mut Region, &Optimizations) -> known_bits::Simplified,
	) {
		for _ in 0..configuration.round_limit {
			let (changed, simplified) = self.run_generic_round(region, configuration, optimization_stages);
			for simplified in &simplified {
				self.reoptimize_nested(simplified, configuration, optimization_stages, lower_target_nodes);
			}
			if changed {
				identity::remove(region.nodes_mut());
				continue;
			}

			let mut lowered = known_bits::Simplified::default();
			if optimization_stages.target_lowering
				&& self.rewrite(region, configuration, "target-lowering", |_, region| {
					lowered = lower_target_nodes(region, &configuration.optimizations);
					lowered.changed
				}) {
				self.reoptimize_nested(&lowered, configuration, optimization_stages, lower_target_nodes);
				identity::remove(region.nodes_mut());
				continue;
			}

			break;
		}
	}

	fn finalize(&mut self, region: &mut Region) {
		// One that passes on several values would keep all of them for any of them.
		identity::remove(region.nodes_mut());
		identity::insert(region);
		self.constant_isolator.run(region.nodes_mut());
		self.topological_compactor.run(region);
	}

	fn trim_children(&mut self, region: &Region) {
		for node in region.nodes() {
			match node.shape() {
				Shape::Plain | Shape::BranchResults(_) | Shape::RepeatResults(_) => {}
				Shape::Function(child) => {
					self.trim_tree_unbounded(Region::Function(Mutex::lock_arc(child)));
				}
				Shape::Match(child) => {
					for branch in &child.lock().branches {
						self.trim_tree_unbounded(Region::Branch(Mutex::lock_arc(branch)));
					}
				}
				Shape::Repeat(child) => {
					self.trim_tree_unbounded(Region::Repeat(Mutex::lock_arc(child)));
				}
			}
		}
	}

	fn trim_tree_unbounded(&mut self, region: Region) {
		stacker::maybe_grow(0x1_0000, 0x10_0000, || self.trim_tree(region));
	}

	fn trim_tree(&mut self, mut region: Region) {
		loop {
			self.trim_children(&region);

			self.topological_compactor.run(&mut region);

			if !self.dead_port_eliminator.run(region.nodes_mut()) {
				return;
			}
		}
	}

	fn prepare_head_controlled_loop_inversion(
		&mut self,
		region: &mut Region,
		configuration: &OptimizationConfiguration,
	) -> bool {
		let _ = self.rewrite(region, configuration, "repeat-condition", |_, region| match region {
			Region::Repeat(repeat) => canonicalize_repeat_condition(repeat),
			_ => false,
		});

		self.rewrite(region, configuration, "loop-inverter", |this, region| {
			let inverted = this.head_controlled_loop_inverter.run(region.nodes_mut());
			if inverted {
				this.topological_compactor.run(region);
			}

			inverted
		})
	}

	fn invert_head_controlled_loops(
		&mut self,
		function: &Arc<Mutex<Function>>,
		configuration: &OptimizationConfiguration,
	) {
		for _ in 0..configuration.round_limit {
			let mut changed = false;

			region_driver::run_function(function, &mut |mut region| {
				changed |= self.prepare_head_controlled_loop_inversion(&mut region, configuration);
			});

			if !changed {
				return;
			}
		}
	}

	/// Optimize every region in the complete function tree, deepest first.
	/// Run target lowering only after selected generic rewrites settle. It is given each region, and
	/// reports the nested regions that it lowers along with one.
	pub fn run(
		&mut self,
		function: &Arc<Mutex<Function>>,
		configuration: &OptimizationConfiguration,
		lower_target_nodes: &mut dyn FnMut(&mut Region, &Optimizations) -> known_bits::Simplified,
	) {
		self.rewrites.clear();
		let optimization_stages = configuration.optimizations.stages();
		let has_optional_work =
			optimization_stages.any_optimization && configuration.round_limit != 0;
		if configuration.optimizations.invert_head_controlled_loops {
			self.invert_head_controlled_loops(function, configuration);
		}

		region_driver::run_function(function, &mut |mut region| {
			if has_optional_work {
				self.optimize_region(
					&mut region,
					configuration,
					optimization_stages,
					lower_target_nodes,
				);
			}

			self.finalize(&mut region);
		});

		self.trim_tree_unbounded(Region::Function(Mutex::lock_arc(function)));
	}
}

impl Default for Optimizer {
	fn default() -> Self {
		Self::new()
	}
}
