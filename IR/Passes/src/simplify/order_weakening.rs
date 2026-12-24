//! Drops the order between a call and the state that it does not act on.
//!
//! A lifter orders each call with every memory, table and global:
//!
//! ```text
//! before = Fence(state, memory, ..)
//! called = Apply(function, .., before.0)
//! after  = Fence(called.state, before.1, ..)
//! ```
//!
//! Around an independent call this order means nothing, so the memory goes past both fences. An access
//! before the call and the same access after it are then one graph.

use alloc::vec::Vec;

use hashbrown::HashSet;

use ir_graph::{Link, Node, tracer::identity_source};

fn index(id: u32) -> usize {
	usize::try_from(id).unwrap()
}

/// The fence that gives a call its state, and the one that takes the state it leaves.
struct Fences {
	before: usize,
	after: usize,
}

fn fences_around(nodes: &[Node], after: usize) -> Option<Fences> {
	let Node::Fence(fence) = &nodes[after] else {
		return None;
	};
	let called = identity_source(nodes, *fence.sources.first()?);
	let Node::Apply(apply) = &nodes[index(called.0)] else {
		return None;
	};

	if !apply.is_independent || called.1 + 1 != apply.result_count {
		return None;
	}

	let before = identity_source(nodes, *apply.arguments.last()?);

	(before.1 == 0 && matches!(nodes[index(before.0)], Node::Fence(_)))
		.then(|| Fences { before: index(before.0), after })
}

/// The fences whose state goes to a call that may act on what they order.
fn before_other_calls(nodes: &[Node]) -> HashSet<usize> {
	let mut found = HashSet::new();

	for node in nodes {
		if let Node::Apply(apply) = node
			&& !apply.is_independent
		{
			found.extend(apply.arguments.iter().map(|&argument| identity_source(nodes, argument)).filter(|link| link.1 == 0).map(|link| index(link.0)));
		}
	}

	found
}

/// Whether anything takes this output.
fn is_used(nodes: &[Node], output: Link) -> bool {
	let mut found = false;

	for node in nodes {
		node.for_each_outer(|link| found |= link == output);
	}

	found
}

/// Takes the state that independent calls do not act on past them.
#[must_use = "propagate whether this pass changed the graph"]
pub fn weaken(nodes: &mut [Node]) -> bool {
	let ordering = before_other_calls(nodes);
	let mut changed = false;

	for after in 0..nodes.len() {
		let Some(Fences { before, after }) = fences_around(nodes, after) else {
			continue;
		};
		// A fence that another call takes its state from still orders that call.
		if ordering.contains(&before) || ordering.contains(&after) {
			continue;
		}

		let Node::Fence(fence) = &nodes[after] else { unreachable!("the fence is a fence") };
		let sources: Vec<Link> = fence.sources.iter().copied().collect();

		for (slot, &source) in (0_u16..).zip(&sources).skip(1) {
			let Link(from, port) = identity_source(nodes, source);

			if index(from) != before || port == 0 {
				continue;
			}

			let Node::Fence(fence) = &nodes[before] else { unreachable!("the fence is a fence") };
			let state = fence.sources[usize::from(port)];
			let passed = Link(u32::try_from(after).unwrap(), slot);

			for node in nodes.iter_mut() {
				node.for_each_mut_outer(|link| {
					if *link == passed {
						*link = state;
					}
				});
			}

			let Node::Fence(fence) = &mut nodes[after] else { unreachable!("the fence is a fence") };

			// The slot keeps its place, and orders nothing that the first one does not.
			fence.sources[usize::from(slot)] = sources[0];

			if !is_used(nodes, Link(from, port)) {
				let Node::Fence(fence) = &mut nodes[before] else { unreachable!("the fence is a fence") };

				fence.sources[usize::from(port)] = fence.sources[0];
			}

			changed = true;
		}
	}

	changed
}
