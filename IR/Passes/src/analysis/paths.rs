//! Which values are paths.

use ir_graph::{Link, Node, tracer::identity_source};

/// Whether a value of a region is a path, or `None` when that depends on an argument that `argument` does
/// not know of. It locks the matches and loops that the value comes from.
#[must_use]
pub fn is_path(nodes: &[Node], link: Link, argument: &dyn Fn(u16) -> Option<bool>) -> Option<bool> {
	let link = identity_source(nodes, link);
	let port = usize::from(link.1);

	match &nodes[usize::try_from(link.0).unwrap()] {
		Node::Path(_) => Some(true),
		Node::FunctionArguments(_) | Node::BranchArguments(_) | Node::RepeatArguments(_) => argument(link.1),
		// Every branch and every round gives the same kind of value.
		Node::Match(matcher) => {
			let matcher = matcher.lock();
			let passed = |port: u16| is_path(nodes, matcher.arguments[usize::from(port)], argument);

			matcher.branches.iter().find_map(|branch| {
				let branch = branch.lock();

				is_path(&branch.nodes, branch.results().sources[port], &passed)
			})
		}
		Node::Repeat(repeat) => {
			let repeat = repeat.lock();
			let first = |port: u16| is_path(nodes, repeat.arguments[usize::from(port)], argument);

			first(link.1).or_else(|| is_path(&repeat.nodes, repeat.results().sources[port], &first))
		}
		_ => Some(false),
	}
}
