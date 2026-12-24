use alloc::sync::Arc;

use parking_lot::Mutex;

use ir_graph::{
	Link, Node,
	operation::integer::{CompareOperation, CompareOperator, Type},
	region::{Branch, Match, Repeat},
	tracer::identity_source,
};

/// How a match chooses a path.
struct Choice {
	/// The match's condition.
	condition: Link,
	is_on_path: bool,
	/// The path that each branch of the match gives.
	paths: Vec<u16>,
}

impl Choice {
	/// How the match that gives `link` chooses it, if every branch gives a path.
	fn of(nodes: &[Node], link: Link) -> Option<Self> {
		let Link(id, port) = identity_source(nodes, link);
		let Node::Match(matcher) = &nodes[usize::try_from(id).unwrap()] else {
			return None;
		};
		let matcher = matcher.lock();

		Some(Self { condition: matcher.condition, is_on_path: matcher.is_on_path, paths: Self::paths(&matcher, port)? })
	}

	fn paths(matcher: &Match, port: u16) -> Option<Vec<u16>> {
		let path = |branch: &Arc<Mutex<Branch>>| {
			let branch = branch.lock();
			let source = identity_source(&branch.nodes, branch.results().sources[usize::from(port)]);

			match branch.nodes[usize::try_from(source.0).unwrap()] {
				Node::Path(path) => path,
				_ => None,
			}
		};

		matcher.branches.iter().map(path).collect()
	}

	/// The path when it is the same whichever branch is taken.
	fn only_path(&self) -> Option<u16> {
		let (&first, others) = self.paths.split_first()?;

		others.iter().all(|&path| path == first).then_some(first)
	}

	fn is_one_to_one(&self) -> bool {
		self.paths.iter().enumerate().all(|(index, path)| !self.paths[..index].contains(path))
	}
}

/// Takes the branches of a match by the condition that chose its path.
#[must_use = "propagate whether this pass changed the graph"]
pub fn fold_match(nodes: &mut Vec<Node>, id: usize) -> bool {
	let Node::Match(matcher) = &nodes[id] else {
		return false;
	};
	let matcher = Arc::clone(matcher);
	let mut matcher = matcher.lock();
	let Some(choice) = Choice::of(nodes, matcher.condition) else {
		return false;
	};

	if let Some(path) = choice.only_path() {
		matcher.condition = Node::add_path_into(nodes, Some(path));
	} else if choice.is_one_to_one()
		// A path that the match has no branch for reaches it only where it is not read.
		&& let Some(branches) = choice.paths.iter().map(|&path| matcher.branches.get(usize::from(path)).cloned()).collect()
	{
		matcher.branches = branches;
		matcher.condition = choice.condition;
		matcher.is_on_path = choice.is_on_path;
	} else {
		return false;
	}

	true
}

/// Repeats a loop by the condition that chose whether it goes on.
#[must_use = "propagate whether this pass changed the graph"]
pub fn fold_repeat(repeat: &mut Repeat) -> bool {
	let Some(choice) = Choice::of(&repeat.nodes, repeat.results().condition) else {
		return false;
	};
	let add = |repeat: &mut Repeat, node: Node| {
		// The results stay the last node, so no link in the body moves.
		assert_eq!(repeat.results_index() + 1, repeat.nodes.len(), "the results must be a loop's last node");
		let position = repeat.results_index();
		repeat.nodes.insert(position, node);
		Link(u32::try_from(position).unwrap(), 0)
	};

	let condition = if let Some(path) = choice.only_path() {
		add(repeat, Node::Path(Some(path)))
	} else if let [0, _] = choice.paths[..] {
		choice.condition
	} else if let [_, 0] = choice.paths[..]
		&& !choice.is_on_path
	{
		let zero = add(repeat, Node::I32(0));
		let compare = CompareOperation { lhs: choice.condition, rhs: zero, kind: Type::I32, operator: CompareOperator::Equal };
		add(repeat, Node::IntegerCompareOperation(compare))
	} else {
		return false;
	};

	repeat.results_mut().condition = condition;
	true
}
