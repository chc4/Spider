//! What kind of value a link is.

use ir_graph::{Link, Node, state_source, tracer::identity_source};

/// What is known of a value that is one of these: whether any is of the kind, if that is known of any.
fn any(known: impl Iterator<Item = Option<bool>>) -> Option<bool> {
	let mut found = None;

	for known in known {
		if known == Some(true) {
			return known;
		}

		found = found.or(known);
	}

	found
}

/// Whether a value of a region is one of those that `is_made` holds for where it is made, or `None` when that
/// depends on an argument that `argument` does not know of. It locks the matches and loops that the value
/// comes from.
fn is_kind(nodes: &[Node], link: Link, argument: &dyn Fn(u16) -> Option<bool>, is_made: fn(&Node, u16) -> bool) -> Option<bool> {
	let link = identity_source(nodes, link);
	let port = usize::from(link.1);

	match &nodes[usize::try_from(link.0).unwrap()] {
		Node::FunctionArguments(_) | Node::BranchArguments(_) | Node::RepeatArguments(_) => argument(link.1),
		// A memory that no branch changed is the reference to it, and otherwise the state after the change.
		Node::Match(matcher) => {
			let matcher = matcher.lock();
			let passed = |port: u16| is_kind(nodes, matcher.arguments[usize::from(port)], argument, is_made);

			any(matcher.branches.iter().map(|branch| {
				let branch = branch.lock();

				is_kind(&branch.nodes, branch.results().sources[port], &passed, is_made)
			}))
		}
		Node::Repeat(repeat) => {
			let repeat = repeat.lock();
			let first = |port: u16| is_kind(nodes, repeat.arguments[usize::from(port)], argument, is_made);

			any([first(link.1), is_kind(&repeat.nodes, repeat.results().sources[port], &first, is_made)].into_iter())
		}
		node => Some(is_made(node, link.1)),
	}
}

/// Whether a value of a region is a path, as `is_kind` tells.
#[must_use]
pub fn is_path(nodes: &[Node], link: Link, argument: &dyn Fn(u16) -> Option<bool>) -> Option<bool> {
	is_kind(nodes, link, argument, |node, _| matches!(node, Node::Path(_)))
}

/// Whether a value of a region is the state that a node leaves, as `is_kind` tells.
#[must_use]
pub fn is_state(nodes: &[Node], link: Link, argument: &dyn Fn(u16) -> Option<bool>) -> Option<bool> {
	is_kind(nodes, link, argument, |node, port| match node {
		Node::Apply(apply) => port + 1 == apply.result_count,
		_ => state_source(node, port).is_some(),
	})
}
