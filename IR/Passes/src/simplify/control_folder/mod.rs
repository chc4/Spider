//! Control-flow folding for constant-dispatched matches and run-once repeats.

use ir_graph::{Link, Node, tracer::identity_source};

use crate::catalog::Optimizations;

mod choice;
pub(crate) mod inline;
mod matcher;
mod negated;
mod repeat;

/// Folds constant-condition control flow in the region, reporting whether anything changed.
#[must_use = "propagate whether this pass changed the graph"]
pub fn run(nodes: &mut Vec<Node>, optimizations: &Optimizations) -> bool {
	let original_node_count = nodes.len();
	let mut folded = false;

	for identifier in 0..original_node_count {
		folded |= (optimizations.fold_constant_match && matcher::fold(nodes, identifier))
			|| (optimizations.fold_exiting_repeat && repeat::fold(nodes, identifier))
			|| (optimizations.fold_negated_match && negated::fold(nodes, identifier))
			|| (optimizations.fold_chosen_path
				&& (choice::fold_match(nodes, identifier) || choice::fold_repeat(nodes, identifier)));
	}

	folded
}

/// The constant that a match or a loop is conditional on. A path that nothing gives is the condition
/// of one that never runs to its choice, so any path will do.
fn constant_at(nodes: &[Node], link: Link) -> Option<i32> {
	let source = identity_source(nodes, link);

	match nodes[usize::try_from(source.0).unwrap()] {
		Node::Path(path) => Some(path.unwrap_or(0).into()),
		Node::I32(value) => Some(value),
		_ => None,
	}
}
