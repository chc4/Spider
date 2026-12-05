use core::iter;

use alloc::sync::Arc;
use parking_lot::Mutex;

use control_flow_graph::{
	ControlFlowGraph,
	instruction::{Reference, ReferenceType},
};
use control_flow_liveness::{
	locals::{LocalTracker, Locals},
	references,
};
use control_flow_structurer::ControlFlowStructurer;
use ir_graph::{Link, Node, operation::Aggregate, region::Function};

use super::{
	entities::Entities, interval::IntervalLifter, slots::FunctionHeader,
	topological_compactor::TopologicalCompactor,
};

/// The type of a function's declared local. A declared local starts as its type's zero.
#[derive(Clone, Copy)]
pub enum LocalKind {
	/// A 32-bit integer.
	I32,
	/// A 64-bit integer.
	I64,
	/// A 32-bit float.
	F32,
	/// A 64-bit float.
	F64,
	/// A reference. Its zero is null.
	Reference,
}

/// A defined function's parameter and result counts.
#[derive(Clone, Copy)]
pub struct Arity {
	/// The number of parameters.
	pub parameters: u16,
	/// The number of results.
	pub results: u16,
}

/// The bodies of the functions a module defines, built one at a time.
///
/// A body's graph is unstructured. Block 0 is its entry and a block without successors returns.
/// Its locals are numbered past the scratch names: the parameters first, then the declared
/// locals. A return leaves the results in the first locals.
pub trait FunctionBodies {
	/// The number of functions.
	fn count(&self) -> usize;

	/// Fills `graph` with the body of the function of this index among the defined ones, and
	/// `locals` with the types of its declared locals.
	fn build(
		&mut self,
		index: usize,
		graph: &mut ControlFlowGraph,
		locals: &mut Vec<LocalKind>,
	) -> Arity;
}

pub struct FunctionLifter {
	compactor: TopologicalCompactor,
	structurer: ControlFlowStructurer,
	lifter: IntervalLifter,
	local_tracker: LocalTracker,

	graph: ControlFlowGraph,

	dependencies: Vec<Reference>,
	locals: Locals,
	local_kinds: Vec<LocalKind>,
}

impl FunctionLifter {
	pub const fn new() -> Self {
		Self {
			compactor: TopologicalCompactor::new(),
			structurer: ControlFlowStructurer::new(),
			lifter: IntervalLifter::new(),
			local_tracker: LocalTracker::new(),

			graph: ControlFlowGraph::new(),

			dependencies: Vec::new(),
			locals: Locals::new(),
			local_kinds: Vec::new(),
		}
	}

	/// What the closure of the function built last captures, in the order of its fields after
	/// the function's code.
	pub fn captured(&self) -> Vec<Reference> {
		self.dependencies.iter().copied().filter(|reference| reference.kind != ReferenceType::Resource).collect()
	}

	fn structure(&mut self) {
		self.compactor.run(&mut self.graph.basic_blocks, 0);

		let exit = self.graph.add_no_operation();

		self.structurer.run(&mut self.graph, 0, exit);
		self.compactor.run(&mut self.graph.basic_blocks, 0);
	}

	fn build_data_flow(
		&mut self,
		nodes: &mut Vec<Node>,
		argument_count: u16,
		result_count: u16,
		entities: &Entities,
	) -> (Link, Arc<Mutex<Function>>) {
		references::track(&mut self.dependencies, &self.graph.instructions);

		let captures = entities.get_dependencies(&self.dependencies);
		let stack_size = self
			.local_tracker
			.run(&mut self.locals, &self.graph, result_count);
		// the closure, the parameters, the resources, the state
		let resource_count = u16::try_from(
			self.dependencies
				.iter()
				.filter(|r| r.kind == ReferenceType::Resource)
				.count(),
		)
		.unwrap();
		let Some(total_argument_count) = argument_count.checked_add(resource_count + 2) else {
			unreachable!()
		};

		let function = Function::add_into(nodes, total_argument_count, |inner_nodes, arguments| {
			let header = FunctionHeader {
				arguments,
				argument_count: argument_count.into(),
				result_count: result_count.into(),
				local_kinds: &self.local_kinds,
				stack_size,
				dependencies: &self.dependencies,
			};

			self.lifter
				.run(inner_nodes, &self.graph, &self.locals, &header)
		});

		let Node::Function(region) = &nodes[usize::try_from(function.0).unwrap()] else {
			unreachable!()
		};
		let region = Arc::clone(region);
		let closure = iter::once(function).chain(captures).collect();

		(Aggregate::add_into(nodes, closure), region)
	}

	pub fn build_function(
		&mut self,
		nodes: &mut Vec<Node>,
		bodies: &mut dyn FunctionBodies,
		index: usize,
		entities: &Entities,
	) -> (Link, Arc<Mutex<Function>>) {
		let arity = bodies.build(index, &mut self.graph, &mut self.local_kinds);

		self.structure();
		self.build_data_flow(nodes, arity.parameters, arity.results, entities)
	}

	pub fn build_synthesized(
		&mut self,
		nodes: &mut Vec<Node>,
		graph: ControlFlowGraph,
		entities: &Entities,
	) -> Link {
		self.graph = graph;
		self.local_kinds.clear();

		self.build_data_flow(nodes, 0, 0, entities).0
	}
}
