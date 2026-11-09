use alloc::sync::Arc;

use ir_graph::{
	Node,
	operation::integer::{CompareOperation, CompareOperator, Type},
	tracer::identity_source,
};

use super::constant_at;
use crate::simplify::is_exact_boolean;

/// One polarity for two-way match conditions, swapping the branches:
/// * `boolean == 0`, where `boolean` is an `and`/`or`/`xor` of exact Booleans (it has no direct
///   complement), branches on `boolean`;
/// * `a != b` branches on `a == b`, and `a <= b` on `b < a`.
///
/// Comparisons with a constant 0 on an exact Boolean are left to the ISLE complement rules
/// (`(a < b) == 0` is `b <= a`), which rewrite them in place.
#[must_use = "propagate whether this pass changed the graph"]
pub fn fold(nodes: &mut Vec<Node>, id: usize) -> bool {
	let Node::Match(arc) = &nodes[id] else {
		return false;
	};
	let arc = Arc::clone(arc);
	let mut matcher = arc.lock();

	if matcher.branches.len() != 2 {
		return false;
	}

	let source = identity_source(nodes, matcher.condition);
	let &Node::IntegerCompareOperation(operation) = &nodes[usize::try_from(source.0).unwrap()] else {
		return false;
	};

	if operation.kind != Type::I32 {
		return false;
	}

	let condition = match operation.operator {
		CompareOperator::Equal
			if constant_at(nodes, operation.rhs) == Some(0)
				&& is_exact_boolean(nodes, operation.lhs)
				&& matches!(
					nodes[usize::try_from(identity_source(nodes, operation.lhs).0).unwrap()],
					Node::IntegerBinaryOperation(_)
				) =>
		{
			operation.lhs
		}
		CompareOperator::NotEqual => CompareOperation::add_into(
			nodes,
			operation.lhs,
			operation.rhs,
			Type::I32,
			CompareOperator::Equal,
		),
		CompareOperator::LessThanEqual { is_signed } => CompareOperation::add_into(
			nodes,
			operation.rhs,
			operation.lhs,
			Type::I32,
			CompareOperator::LessThan { is_signed },
		),
		_ => return false,
	};

	matcher.condition = condition;
	matcher.branches.swap(0, 1);

	true
}
