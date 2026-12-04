//! Builds a WebAssembly function's control flow graph from its operators.

use wasmparser::{BlockType, OperatorsReader};

use control_flow_graph::ControlFlowGraph;

use self::expression_builder::ExpressionBuilder;

pub use self::types::Types;

mod code_builder;
mod expression_builder;
mod stack_builder;
mod types;

/// Builds the unstructured control flow graph of WebAssembly operators.
pub struct ControlFlowBuilder {
	expression_builder: ExpressionBuilder,
}

impl ControlFlowBuilder {
	#[must_use]
	/// Creates a new control flow builder.
	pub const fn new() -> Self {
		Self {
			expression_builder: ExpressionBuilder::new(),
		}
	}

	/// Fills the graph with the control flow of the WebAssembly operators.
	pub fn run(
		&mut self,
		graph: &mut ControlFlowGraph,
		types: &Types,
		function_type: BlockType,
		locals: u16,
		operators: OperatorsReader<'_>,
	) {
		self.expression_builder
			.run(graph, types, function_type, locals, operators);
	}
}

impl Default for ControlFlowBuilder {
	fn default() -> Self {
		Self::new()
	}
}
