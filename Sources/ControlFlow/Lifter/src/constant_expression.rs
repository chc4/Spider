use ir_graph::{Link, Node, operation::MutableGet};

use super::{entities::Entities, graph_builder::GraphBuilder};

/// A value a module's environment computes before any function runs.
#[derive(Clone, Copy)]
pub enum ConstantExpression {
	/// A 32-bit integer.
	I32(i32),
	/// A 64-bit integer.
	I64(i64),
	/// A 32-bit float.
	F32(f32),
	/// A 64-bit float.
	F64(f64),
	/// The null reference.
	RefNull,
	/// A reference to the function of this index.
	RefFunction(u32),
	/// The value of the global of this index.
	GlobalGet(u32),
}

impl ConstantExpression {
	pub(crate) fn emit(self, builder: &mut GraphBuilder) -> u16 {
		match self {
			Self::I32(value) => builder.emit_i32_constant(value),
			Self::I64(value) => builder.emit_i64_constant(value),
			Self::F32(value) => builder.emit_f32_constant(value),
			Self::F64(value) => builder.emit_f64_constant(value),
			Self::RefNull => builder.emit_ref_null(),
			Self::RefFunction(function) => builder.emit_ref_function(function),
			Self::GlobalGet(global) => builder.emit_global_get(global),
		}
	}

	pub(crate) fn emit_into(self, nodes: &mut Vec<Node>, entities: &Entities) -> Link {
		match self {
			Self::I32(value) => Node::add_i32_into(nodes, value),
			Self::I64(value) => Node::add_i64_into(nodes, value),
			Self::F32(value) => Node::add_f32_into(nodes, value),
			Self::F64(value) => Node::add_f64_into(nodes, value),
			Self::RefNull => Node::add_null_into(nodes),
			Self::RefFunction(function) => entities.emit_function_reference(nodes, function),
			Self::GlobalGet(global) => {
				let Ok(index) = usize::try_from(global) else {
					unreachable!()
				};

				MutableGet::add_into(nodes, entities.globals[index]).0
			}
		}
	}
}
