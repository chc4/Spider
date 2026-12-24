//! What a branch does, apart from choosing and passing on values.

use ir_graph::{
	Node,
	operation::integer::{BinaryOperator, Type},
	region::Match,
};

use crate::simplify::memory_chain::live_nodes;

/// Whether an operation only tests values, so that its result follows from what is known of them.
#[must_use]
pub fn is_test(node: &Node) -> bool {
	match node {
		Node::IntegerCompareOperation(operation) => operation.kind == Type::I32,
		Node::IntegerBinaryOperation(operation) => {
			let can_trap = matches!(operation.operator, BinaryOperator::Divide { .. } | BinaryOperator::Remainder { .. });

			operation.kind == Type::I32 && !can_trap
		}
		_ => false,
	}
}

/// Whether a node of a branch only gives a constant or passes values on.
#[must_use]
pub const fn is_value(node: &Node) -> bool {
	matches!(
		node,
		Node::BranchArguments(_)
			| Node::BranchResults(_)
			| Node::Identity(_)
			| Node::Null | Node::Path(_)
			| Node::I32(_) | Node::I64(_)
			| Node::F32(_) | Node::F64(_)
	)
}

/// Whether a match only chooses between values, by tests of values.
#[must_use]
pub fn is_choice(matcher: &Match) -> bool {
	matcher.branches.iter().all(|branch| only_tests(&branch.lock().nodes, None))
}

/// Whether a branch only chooses between values, by tests of values, apart from what its node `except`
/// does.
#[must_use]
pub fn only_tests(nodes: &[Node], except: Option<u32>) -> bool {
	(0..).zip(nodes).zip(live_nodes(nodes)).all(|((id, node), is_live)| match node {
		_ if !is_live || Some(id) == except => true,
		Node::Match(inner) => is_choice(&inner.lock()),
		node => is_value(node) || is_test(node),
	})
}
