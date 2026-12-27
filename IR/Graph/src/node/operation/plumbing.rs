//! Small cross-cutting node types: function application, pass-through,
//! ordering fence, and reference-null check.

#![expect(
	unused_variables,
	reason = "macro-generated visitors may not consume every field"
)]

use alloc::sync::Arc;

use list::resizable::Resizable;

use super::effects::{Bytes, Reach};
use crate::{Link, Node};

/// A node that passes through its sources unchanged.
#[derive(Clone)]
pub struct Identity {
	/// The source links.
	pub sources: Resizable<Link, 4>,
}

impl Identity {
	/// Adds an identity node and returns its node identifier.
	#[must_use = "inserted nodes without live consumers are dead"]
	pub fn add_into(nodes: &mut Vec<Node>, sources: Resizable<Link, 4>) -> u32 {
		let Ok(id) = nodes.len().try_into() else {
			unreachable!()
		};
		let node = Node::Identity(Self { sources });

		nodes.push(node);

		id
	}

	/// Returns the number of output ports.
	#[must_use]
	pub fn result_count(&self) -> u16 {
		self.sources
			.len()
			.try_into()
			.unwrap_or_else(|_| unreachable!())
	}

	handle_sources!((sources, link_list));
}

/// A fence node that orders its sources.
#[derive(Clone)]
pub struct Fence {
	/// The ordered source links.
	pub sources: Resizable<Link, 4>,
}

impl Fence {
	/// Adds a fence node and returns its node identifier.
	#[must_use = "inserted nodes without live consumers are dead"]
	pub fn add_into(nodes: &mut Vec<Node>, sources: Resizable<Link, 4>) -> u32 {
		let Ok(id) = nodes.len().try_into() else {
			unreachable!()
		};
		let node = Node::Fence(Self { sources });

		nodes.push(node);

		id
	}

	/// Returns the number of output ports.
	#[must_use]
	pub fn result_count(&self) -> u16 {
		self.sources
			.len()
			.try_into()
			.unwrap_or_else(|_| unreachable!())
	}

	handle_sources!((sources, link_list));
}

/// A function application node.
#[derive(Clone)]
pub struct Apply {
	/// The function being applied.
	pub function: Link,
	/// The argument values passed to the function.
	pub arguments: Vec<Link>,
	/// The number of results produced.
	pub result_count: u16,
	/// How many of its last arguments are states that it acts on. As many of its last results are their
	/// next versions, in the same order, and the last of all is the state that orders calls.
	pub state_count: u16,
	/// What the function may do to each memory it acts on, when that is known.
	pub effects: Option<Arc<[Reach]>>,
	/// Whether it is given the memories of its effects, and so has no order with other state. They are
	/// its states before the last.
	pub takes_memories: bool,
}

impl Apply {
	/// Adds a function application node and returns its node identifier.
	#[must_use = "inserted nodes without live consumers are dead"]
	pub fn add_into(
		nodes: &mut Vec<Node>,
		function: Link,
		arguments: Vec<Link>,
		result_count: u16,
	) -> u32 {
		let Ok(id) = nodes.len().try_into() else {
			unreachable!()
		};
		let node = Node::Apply(Self {
			function,
			arguments,
			result_count,
			state_count: 1,
			effects: None,
			takes_memories: false,
		});

		nodes.push(node);

		id
	}

	/// Returns the number of output ports.
	#[must_use]
	pub const fn result_count(&self) -> u16 {
		self.result_count
	}

	/// The argument whose next version is the result `port`, if that is a state.
	#[must_use]
	pub fn state_slot(&self, port: u16) -> Option<usize> {
		let from_end = self.result_count.checked_sub(port)?;

		(1..=self.state_count).contains(&from_end).then(|| self.arguments.len() - usize::from(from_end))
	}

	/// The memories it takes: what it may do to each, the argument that is the memory, and the result
	/// that is its next version.
	pub fn memories(&self) -> impl Iterator<Item = (&Reach, usize, u16)> {
		let taken = if self.takes_memories { self.effects.as_deref() } else { None }.unwrap_or_default();

		(2..).zip(taken.iter().rev()).map(|(from_end, reach)| {
			(reach, self.arguments.len() - usize::from(from_end), self.result_count - from_end)
		})
	}

	/// Whether `bytes` of a memory of its effects may include any of `range`. `constant` gives a link's
	/// value when that is known.
	pub fn may_reach(&self, bytes: &Bytes, range: &core::ops::Range<i64>, constant: impl Fn(Link) -> Option<i64>) -> bool {
		// The first argument is the closure.
		bytes.may_include(range, |argument| constant(self.arguments[argument + 1]))
	}

	handle_sources!(
		(function, link),
		(arguments, link_list),
		(result_count, ignore),
		(state_count, ignore),
		(effects, ignore),
		(takes_memories, ignore)
	);
}

/// A reference null check node.
#[derive(Clone, Copy)]
pub struct RefIsNull {
	/// The reference being checked.
	pub source: Link,
}

impl RefIsNull {
	/// Adds a reference null check node to the graph.
	#[must_use = "inserted nodes without live consumers are dead"]
	pub fn add_into(nodes: &mut Vec<Node>, source: Link) -> Link {
		let Ok(id) = nodes.len().try_into() else {
			unreachable!()
		};
		let node = Node::RefIsNull(Self { source });

		nodes.push(node);

		Link(id, 0)
	}

	handle_sources!((source, link));
}
