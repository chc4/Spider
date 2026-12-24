//! Graph-shrinking rewriters composed into the optimization fixpoint.

pub use self::common_node_eliminator::CommonNodeEliminator;
pub(crate) use self::common_node_eliminator::Signature;

mod common_node_eliminator;

pub mod conditions;
pub mod control_folder;
pub mod isle;
pub mod known_bits;
pub mod memory_chain;
pub mod order_weakening;
pub mod path_numbering;

use ir_graph::{
	Link, Node,
	operation::integer::{BinaryOperator, Type},
	tracer::identity_source,
};

/// Whether a value is exactly 0 or 1 by construction: a comparison, a null test, or an i32
/// `and`/`or`/`xor` of such values.
#[must_use]
pub fn is_exact_boolean(nodes: &[Node], link: Link) -> bool {
	let source = identity_source(nodes, link);

	match &nodes[usize::try_from(source.0).unwrap()] {
		Node::IntegerCompareOperation(_) | Node::NumberCompareOperation(_) | Node::RefIsNull(_) => true,
		Node::IntegerBinaryOperation(operation) => {
			operation.kind == Type::I32
				&& matches!(
					operation.operator,
					BinaryOperator::And | BinaryOperator::Or | BinaryOperator::ExclusiveOr
				) && is_exact_boolean(nodes, operation.lhs)
				&& is_exact_boolean(nodes, operation.rhs)
		}
		_ => false,
	}
}
