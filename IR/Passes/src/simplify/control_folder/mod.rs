//! Control-flow folding for constant-dispatched matches and run-once repeats.

use alloc::sync::Arc;

use ir_graph::{Link, Node, tracer::identity_source};

use super::known_bits::Simplified;
use crate::catalog::Optimizations;

mod choice;
pub(crate) mod inline;
mod matcher;
mod negated;
mod repeat;

/// Folds constant-condition control flow in the region.
pub fn run(nodes: &mut Vec<Node>, optimizations: &Optimizations) -> Simplified {
	let original_node_count = nodes.len();
	let mut folded = Simplified::default();

	for identifier in 0..original_node_count {
		folded.changed |= (optimizations.fold_constant_match && matcher::fold(nodes, identifier))
			|| (optimizations.fold_exiting_repeat && repeat::fold(nodes, identifier))
			|| (optimizations.fold_negated_match && negated::fold(nodes, identifier))
			|| (optimizations.fold_chosen_path && choice::fold_match(nodes, identifier));

		if let Node::Repeat(repeat) = &nodes[identifier]
			&& optimizations.fold_chosen_path
			&& choice::fold_repeat(&mut repeat.lock())
		{
			folded.changed = true;
			folded.repeats.push(Arc::clone(repeat));
		}
	}

	folded
}

/// The constant that a match or a loop is conditional on. A path that nothing gives is the condition
/// of one that never runs to its choice, so any path will do.
pub(crate) fn constant_at(nodes: &[Node], link: Link) -> Option<i32> {
	let source = identity_source(nodes, link);

	match nodes[usize::try_from(source.0).unwrap()] {
		Node::Path(path) => Some(path.unwrap_or(0).into()),
		Node::I32(value) => Some(value),
		_ => None,
	}
}
