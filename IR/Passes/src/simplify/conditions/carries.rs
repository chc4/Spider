//! What a loop carries, where it is read.
//!
//! ```text
//! loop (x) { .. x ..; again c (match c { 0: x, 1: y & 0xffff }) }
//! ```
//!
//! Nothing after this loop reads `x`, so what it is matters only when the loop goes on, and there it is
//! `y & 0xffff`. In the same way, what only the code after a loop reads matters only when the loop does
//! not go on. Work stays in its branch, since it would be done in rounds that do not do it.
//!
//! One match can also give both the carry and whether the loop goes on. The carry is then the value that all
//! places the loop goes on from agree on.

use alloc::sync::Arc;

use hashbrown::HashMap;
use ir_graph::{
	Link, Node,
	region::{Match, Repeat},
	tracer::identity_source,
};

use super::{Class, Expression, Walk, index, used_outputs};
use crate::analysis::work::{is_test, is_value};

/// The values of a region.
struct Values<'a> {
	walk: &'a mut Walk,
	nodes: &'a mut Vec<Node>,
	outputs: &'a mut Vec<Vec<Class>>,
}

/// Two places give a match two values, or one that cannot be told outside of it.
struct Differ;

impl Values<'_> {
	fn class(&self, link: Link) -> Class {
		self.outputs[index(link.0)][usize::from(link.1)]
	}

	/// Adds an operation, or the constant that it always is.
	fn add(&mut self, node: Node) -> Link {
		let outputs = &*self.outputs;
		let mut classes = self.walk.classes.outputs(&node, |link: Link| outputs[index(link.0)][usize::from(link.1)]);
		let bits = self.walk.classes.get(classes[0]).bits;
		let node = if is_test(&node) && let Some(value) = bits.value() {
			let constant = Node::I32(value.cast_signed());
			classes = self.walk.classes.outputs(&constant, |_| unreachable!("a constant has no operands"));
			constant
		} else {
			node
		};
		self.nodes.push(node);
		self.outputs.push(classes);
		Link(u32::try_from(self.nodes.len() - 1).unwrap(), 0)
	}

	/// The value of a carry at every place that the loop goes on from, or ends at, when a match gives both
	/// the carry and whether the loop goes on.
	fn at_places(&mut self, carried: Link, condition: Link, goes_on: bool) -> Option<Link> {
		if carried.0 != condition.0 {
			return None;
		}
		let Node::Match(matcher) = &self.nodes[index(carried.0)] else {
			return None;
		};
		let matcher = Arc::clone(matcher);
		let matcher = matcher.lock();
		let arguments: Vec<_> = matcher.arguments.iter().copied().map(Some).collect();
		let count = self.nodes.len();
		let found = self.agreed(&matcher, &arguments, [condition.1, carried.1], goes_on, None);
		if found.is_err() {
			self.nodes.truncate(count);
			self.outputs.truncate(count);
		}
		found.ok().flatten()
	}
}

/// The values of a region where a condition has one value.
struct Assumed<'a> {
	values: Values<'a>,
	condition: Class,
	value: u32,
	found: HashMap<Link, Link>,
}

impl Assumed<'_> {
	/// The value of a class that the condition decides.
	fn decided(&mut self, class: Class) -> Option<u32> {
		if class == self.condition {
			return Some(self.value);
		}
		let known = (self.condition, self.value);
		self.values.walk.taken.push(known);
		let expression = self.values.walk.rewritten(class);
		self.values.walk.taken.pop();
		match expression? {
			Expression::Constant(holds) => Some(holds.into()),
			_ => None,
		}
	}

	/// The link to use for a value, which is its own when the condition says nothing of it.
	fn of(&mut self, link: Link) -> Link {
		let link = identity_source(self.values.nodes, link);
		if let Some(&found) = self.found.get(&link) {
			return found;
		}
		let class = self.values.class(link);
		let found = if let Some(value) = self.decided(class) {
			self.values.add(Node::I32(value.cast_signed()))
		} else if let Node::Match(_) = &self.values.nodes[index(link.0)] {
			self.chosen(link).unwrap_or(link)
		} else if is_test(&self.values.nodes[index(link.0)]) {
			let mut operation = self.values.nodes[index(link.0)].duplicate_operation();
			let mut is_changed = false;
			operation.for_each_mut_outer(|operand| {
				let found = self.of(*operand);
				is_changed |= found != identity_source(self.values.nodes, *operand);
				*operand = found;
			});
			if is_changed { self.values.add(operation) } else { link }
		} else {
			link
		};
		self.found.insert(link, found);
		found
	}

	/// An output of a match in the branch that the condition decides, if no work computes it.
	fn chosen(&mut self, output: Link) -> Option<Link> {
		let Node::Match(matcher) = &self.values.nodes[index(output.0)] else {
			return None;
		};
		let matcher = Arc::clone(matcher);
		let matcher = matcher.lock();
		if matcher.is_on_path {
			return None;
		}
		let condition = self.values.class(matcher.condition);
		let taken = self.decided(condition)?;
		let branch = matcher.branches[index(taken)].lock();
		let arguments: Vec<_> = matcher.arguments.iter().map(|&argument| Some(self.of(argument))).collect();
		self.values.copy(&branch.nodes, branch.results().sources[usize::from(output.1)], &arguments)
	}
}

impl Values<'_> {
	/// Copies what computes a value of a branch, unless it is work or needs an argument that is not
	/// known out here.
	fn copy(&mut self, branch: &[Node], link: Link, arguments: &[Option<Link>]) -> Option<Link> {
		let link = identity_source(branch, link);
		let node = &branch[index(link.0)];
		if let Node::BranchArguments(_) = node {
			return arguments[usize::from(link.1)];
		}
		if !is_value(node) && !is_test(node) {
			return None;
		}
		let mut operation = node.duplicate_operation();
		let mut is_known = true;
		operation.for_each_mut_outer(|operand| match self.copy(branch, *operand, arguments) {
			Some(copy) => *operand = copy,
			None => is_known = false,
		});
		is_known.then(|| self.add(operation))
	}

	/// The one value that output `value` of a match has wherever its output `condition` says `goes_on`.
	/// `found` is the value at the places before it. It is an error when two places have two values.
	fn agreed(
		&mut self,
		matcher: &Match,
		arguments: &[Option<Link>],
		[condition, value]: [u16; 2],
		goes_on: bool,
		mut found: Option<Link>,
	) -> Result<Option<Link>, Differ> {
		for branch in &matcher.branches {
			let branch = branch.lock();
			let source = |port: u16| identity_source(&branch.nodes, branch.results().sources[usize::from(port)]);
			let (condition, value) = (source(condition), source(value));
			match &branch.nodes[index(condition.0)] {
				&Node::Path(Some(path)) if (path != 0) != goes_on => continue,
				&Node::I32(chosen) if (chosen != 0) != goes_on => continue,
				Node::Match(inner) if condition.0 == value.0 => {
					let inner = inner.lock();
					let arguments: Vec<_> = inner.arguments.iter().map(|&link| self.copy(&branch.nodes, link, arguments)).collect();
					found = self.agreed(&inner, &arguments, [condition.1, value.1], goes_on, found)?;
					continue;
				}
				_ => {}
			}
			let here = self.copy(&branch.nodes, value, arguments).ok_or(Differ)?;
			if found.is_some_and(|found| self.class(found) != self.class(here)) {
				return Err(Differ);
			}
			found = found.or(Some(here));
		}
		Ok(found)
	}
}

/// Makes each value that the loop of a region carries what it is where it is read. `is_used` says which
/// of them the code after the loop reads.
pub(super) fn settle(walk: &mut Walk, nodes: &mut Vec<Node>, outputs: &mut Vec<Vec<Class>>, is_used: &[bool]) -> bool {
	let found = nodes.iter().enumerate().find_map(|(id, node)| match node {
		Node::RepeatResults(results) => Some((id, results.condition, results.sources.clone())),
		_ => None,
	});
	let Some((id, condition, sources)) = found else {
		return false;
	};
	let condition = identity_source(nodes, condition);
	let class = outputs[index(condition.0)][usize::from(condition.1)];
	if walk.classes.constant(class).is_some() {
		return false;
	}
	let is_boolean = walk.classes.is_boolean(class);
	let is_read = used_outputs(nodes, index(Repeat::ARGUMENTS_ID), is_used.len());
	let mut settled = Vec::new();
	for goes_on in [true, false] {
		let values = Values { walk: &mut *walk, nodes: &mut *nodes, outputs: &mut *outputs };
		let mut assumed = Assumed { values, condition: class, value: goes_on.into(), found: HashMap::new() };
		for (port, &source) in sources.iter().enumerate() {
			if is_read[port] != goes_on || is_used[port] == goes_on {
				continue;
			}
			let source = identity_source(assumed.values.nodes, source);
			let link = match assumed.values.at_places(source, condition, goes_on) {
				Some(link) => link,
				None if is_boolean => assumed.of(source),
				None => continue,
			};
			if link != source {
				settled.push((port, link));
			}
		}
	}
	let Node::RepeatResults(results) = &mut nodes[id] else { unreachable!("found above") };
	for &(port, link) in &settled {
		results.sources[port] = link;
	}
	!settled.is_empty()
}
