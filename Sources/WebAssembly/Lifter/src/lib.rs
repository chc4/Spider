//! Lifts WebAssembly binaries into the IR data flow graph.

extern crate alloc;

use alloc::sync::Arc;

use parking_lot::Mutex;
use wasmparser::{BlockType, FunctionBody, ValType};

use control_flow_graph::ControlFlowGraph;
use control_flow_lifter::{Arity, FunctionBodies, ImportKind, LocalKind, ModuleLifter};
use ir_graph::region::Function;
use web_assembly_builder::{ControlFlowBuilder, Types};

use self::module::Module;

mod module;

fn local_kind(kind: ValType) -> LocalKind {
	match kind {
		ValType::I32 => LocalKind::I32,
		ValType::I64 => LocalKind::I64,
		ValType::F32 => LocalKind::F32,
		ValType::F64 => LocalKind::F64,
		ValType::V128 => unimplemented!("`V128` types"),
		ValType::Ref(_) => LocalKind::Reference,
	}
}

/// The code section's bodies, built from their operators.
struct Bodies<'lifter, 'data> {
	builder: &'lifter mut ControlFlowBuilder,
	types: &'lifter Types,
	code: &'lifter [FunctionBody<'data>],
	imported: usize,
}

impl FunctionBodies for Bodies<'_, '_> {
	fn count(&self) -> usize {
		self.code.len()
	}

	fn build(
		&mut self,
		index: usize,
		graph: &mut ControlFlowGraph,
		locals: &mut Vec<LocalKind>,
	) -> Arity {
		let body = &self.code[index];

		locals.clear();

		for (count, value_type) in body
			.get_locals_reader()
			.unwrap()
			.into_iter()
			.map(Result::unwrap)
		{
			locals.extend(core::iter::repeat_n(
				local_kind(value_type),
				count.try_into().unwrap(),
			));
		}

		let function = self
			.types
			.get_function_index(u32::try_from(self.imported + index).unwrap());

		self.builder.run(
			graph,
			self.types,
			BlockType::FuncType(function),
			locals.len().try_into().unwrap(),
			body.get_operators_reader().unwrap(),
		);

		let (parameters, results) = self.types.get_arity(function);

		Arity {
			parameters,
			results,
		}
	}
}

/// Lifts WebAssembly binary data into an IR data flow graph.
pub struct WebAssemblyLifter {
	lifter: ModuleLifter,
	builder: ControlFlowBuilder,
	types: Types,
}

impl WebAssemblyLifter {
	/// Creates a new WebAssembly lifter.
	#[must_use]
	pub const fn new() -> Self {
		Self {
			lifter: ModuleLifter::new(),
			builder: ControlFlowBuilder::new(),
			types: Types::new(),
		}
	}

	/// Lifts the given WebAssembly binary data into a root function.
	#[must_use = "use the lifted root function"]
	pub fn run(&mut self, data: &[u8]) -> Arc<Mutex<Function>> {
		let module = Module::load(data, &mut self.types);
		let mut bodies = Bodies {
			builder: &mut self.builder,
			types: &self.types,
			code: &module.code,
			imported: module.environment.imported_count(ImportKind::Function),
		};

		self.lifter.run(&module.environment, &mut bodies)
	}
}

impl Default for WebAssemblyLifter {
	fn default() -> Self {
		Self::new()
	}
}
