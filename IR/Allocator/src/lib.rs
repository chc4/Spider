//! Register allocation for IR regions.

#![no_std]

extern crate alloc;

use alloc::vec::Vec;
use ir_graph::{Node, region::Function};

use self::{classes::Classes, coalescer::Coalescer, collector::Collector, sweeper::Sweeper};

/// The operand whose register a core node's port would like to reuse.
pub use ir_graph::state_source as reuse_hint;

pub use self::{
	arena::{Arena, DEFERRED, Handoff},
	policy::{Effect, Policy},
};

mod arena;
mod classes;
mod coalescer;
mod collector;
mod policy;
mod sweeper;
mod value;

/// Coalesce-first register allocator over exact value intervals for RVSDG functions.
pub struct Allocator {
	collector: Collector,
	classes: Classes,
	coalescer: Coalescer,
	sweeper: Sweeper,
}

impl Allocator {
	/// Creates a new allocator.
	#[must_use]
	pub const fn new() -> Self {
		Self {
			collector: Collector::new(),
			classes: Classes::new(),
			coalescer: Coalescer::new(),
			sweeper: Sweeper::new(),
		}
	}

	/// Allocates one function's control-region tree and returns its arena and register count.
	#[must_use = "use the allocated arena and register count"]
	pub fn run(&mut self, policy: &dyn Policy, nodes: &[Node]) -> (Arena, u32) {
		self.collector.run(policy, nodes);

		let parameter_count = nodes[Function::ARGUMENTS_ID as usize].result_count();

		let footprints = self.collector.footprints();

		self.classes.reset(self.collector.values(), &footprints, parameter_count);
		self.coalescer.run(
			policy,
			&mut self.classes,
			self.collector.copies(),
			self.collector.phis(),
			self.collector.literals(),
		);

		let assignments = self.sweeper.run(
			policy,
			parameter_count,
			&footprints,
			&mut self.classes,
		);

		// a handoff whose destination is a memory class's register needs no copy where the
		// class's contents are the same value (value numbering, as the coalescer joins them)
		let number = Coalescer::value_numbers(
			self.collector.values().len(),
			self.collector.copies(),
			self.collector.phis(),
			self.collector.literals(),
		);
		let memory = policy.memory_registers();
		let contents = self.collector.handoff_contents();
		let satisfied: Vec<(Handoff, u32, u16)> = self
			.collector
			.handoffs()
			.iter()
			.filter(|h| {
				let register = assignments[usize::try_from(h.destination).unwrap()];
				let Some(class) = memory.iter().position(|&m| m == register) else { return false };
				let held = contents[h.contents + class];
				let at = |v: u32| usize::try_from(v).unwrap();

				assignments[at(held)] == register && number[at(held)] == number[at(h.source)]
			})
			.map(|h| (h.kind, h.region, h.port))
			.collect();

		let (mut arena, peak) = self.collector.resolve(assignments);

		for (kind, region, port) in satisfied {
			arena.mark_satisfied(kind, region, port);
		}

		(arena, peak)
	}
}

impl Default for Allocator {
	fn default() -> Self {
		Self::new()
	}
}
