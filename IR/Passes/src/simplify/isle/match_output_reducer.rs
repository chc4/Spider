use alloc::sync::Arc;
use core::{iter::once, mem};

use parking_lot::Mutex;

use ir_graph::{
	Link, Node,
	operation::{
		Identity,
		integer::{BinaryOperation, BinaryOperator, CompareOperation, CompareOperator, Type},
	},
	region::{Branch, Match},
	tracer::identity_source,
};

use super::{
	context::RegionContext,
	internal::{constructor_ReduceI32Table, constructor_ReduceI64Table},
};
use crate::catalog::Optimizations;

#[derive(Clone, Copy)]
enum IntegerConstant {
	I32(i32),
	I64(i64),
}

struct BinaryMatch {
	predicate: Link,
	arguments: Vec<Link>,
	result_count: u16,
	on_false: Arc<Mutex<Branch>>,
	on_true: Arc<Mutex<Branch>>,
}

impl IntegerConstant {
	fn at(branch: &Mutex<Branch>, output_port: u16) -> Option<Self> {
		let guard = branch.lock();
		let source = identity_source(
			&guard.nodes,
			guard.results().sources[usize::from(output_port)],
		);
		let node = &guard.nodes[usize::try_from(source.0).unwrap()];

		let constant = if let &Node::I32(value) = node {
			Some(Self::I32(value))
		} else if let &Node::I64(value) = node {
			Some(Self::I64(value))
		} else {
			None
		};
		drop(guard);

		constant
	}
}

impl BinaryMatch {
	/// `p ? k : E` or `p ? E : k` for a 0/1 constant `k` and an argument comparison `E`:
	/// `p ? 0 : E` = `!p & E`, `p ? 1 : E` = `p | E`, `p ? E : 0` = `p & E`, `p ? E : 1` = `!p | E`.
	fn reduce_select_with_comparison(&self, nodes: &mut Vec<Node>, output_port: u16) -> Option<Link> {
		let (constant, comparison, constant_on_true) = match (
			IntegerConstant::at(&self.on_false, output_port),
			IntegerConstant::at(&self.on_true, output_port),
		) {
			(Some(IntegerConstant::I32(constant)), None) => {
				(constant, ArgumentComparison::at(&self.on_true, output_port, &self.arguments, nodes)?, false)
			}
			(None, Some(IntegerConstant::I32(constant))) => {
				(constant, ArgumentComparison::at(&self.on_false, output_port, &self.arguments, nodes)?, true)
			}
			(Some(_) | None, Some(_) | None) => return None,
		};
		if !matches!(constant, 0_i32 | 1_i32) {
			return None;
		}
		let compared = comparison.build(nodes, &self.arguments);
		let zero = Node::add_i32_into(nodes, 0_i32);
		let taken = if constant_on_true == (constant == 1_i32) {
			CompareOperator::NotEqual
		} else {
			CompareOperator::Equal
		};
		let predicate = CompareOperation::add_into(nodes, self.predicate, zero, Type::I32, taken);
		let combine = if constant == 0_i32 { BinaryOperator::And } else { BinaryOperator::Or };
		Some(BinaryOperation::add_into(nodes, predicate, compared, Type::I32, combine))
	}

	fn from_region(match_region: &Mutex<Match>) -> Option<Self> {
		let guard = match_region.lock();
		let [on_false, on_true] = guard.branches.as_slice() else {
			return None;
		};

		// A path is no Boolean to compute with.
		if guard.is_on_path {
			return None;
		}

		Some(Self {
			predicate: guard.condition,
			arguments: guard.arguments.clone(),
			result_count: guard.result_count(),
			on_false: Arc::clone(on_false),
			on_true: Arc::clone(on_true),
		})
	}

	fn reduce_output(
		&self,
		nodes: &mut Vec<Node>,
		optimizations: &Optimizations,
		output_port: u16,
	) -> Option<Link> {
		if optimizations.reduce_select_with_comparison
			&& let Some(reduced) = self.reduce_select_with_comparison(nodes, output_port)
		{
			return Some(reduced);
		}
		match (
			IntegerConstant::at(&self.on_false, output_port)?,
			IntegerConstant::at(&self.on_true, output_port)?,
		) {
			(IntegerConstant::I32(on_false), IntegerConstant::I32(on_true)) => {
				constructor_ReduceI32Table(
					&mut RegionContext {
						nodes,
						optimizations,
					},
					self.predicate,
					on_false,
					on_true,
				)
			}
			(IntegerConstant::I64(on_false), IntegerConstant::I64(on_true)) => {
				constructor_ReduceI64Table(
					&mut RegionContext {
						nodes,
						optimizations,
					},
					self.predicate,
					on_false,
					on_true,
				)
			}
			_ => None,
		}
	}
}

/// An i32 comparison a branch returns that can be had outside the match: one in the branch whose
/// operands are match arguments or constants (rebuilt there; being pure and trap-free, it can be
/// evaluated unconditionally), or one of the match's region that the match passes in and the
/// branch returns as it is, so the two ways of writing it reduce alike.
enum ArgumentComparison {
	Built {
		lhs: Operand,
		rhs: Operand,
		operator: CompareOperator,
	},
	Passed(usize),
}

#[derive(Clone, Copy)]
enum Operand {
	Argument(usize),
	Constant(i32),
}

impl ArgumentComparison {
	/// `arguments` and `region`: the match's, which `region` (the nodes of its region) holds
	fn at(branch: &Mutex<Branch>, output_port: u16, arguments: &[Link], region: &[Node]) -> Option<Self> {
		let guard = branch.lock();
		let nodes = &guard.nodes;
		let source = identity_source(nodes, guard.results().sources[usize::from(output_port)]);
		if source.0 == Branch::ARGUMENTS_ID && matches!(nodes[0], Node::BranchArguments(_)) {
			let port = usize::from(source.1);
			let passed = identity_source(region, arguments[port]);
			let Node::IntegerCompareOperation(compare) = &region[usize::try_from(passed.0).unwrap()] else {
				return None;
			};
			return (compare.kind == Type::I32).then_some(Self::Passed(port));
		}
		let Node::IntegerCompareOperation(compare) = &nodes[usize::try_from(source.0).unwrap()] else {
			return None;
		};
		if compare.kind != Type::I32 {
			return None;
		}
		let operand = |link: Link| {
			let link = identity_source(nodes, link);
			if link.0 == Branch::ARGUMENTS_ID && matches!(nodes[0], Node::BranchArguments(_)) {
				return Some(Operand::Argument(usize::from(link.1)));
			}
			if let &Node::I32(value) = &nodes[usize::try_from(link.0).unwrap()] {
				return Some(Operand::Constant(value));
			}
			None
		};
		let comparison = Self::Built {
			lhs: operand(compare.lhs)?,
			rhs: operand(compare.rhs)?,
			operator: compare.operator,
		};
		drop(guard);
		Some(comparison)
	}

	fn build(&self, nodes: &mut Vec<Node>, arguments: &[Link]) -> Link {
		let (lhs, rhs, operator) = match *self {
			Self::Built { lhs, rhs, operator } => (lhs, rhs, operator),
			Self::Passed(port) => return arguments[port],
		};
		let mut place = |operand: Operand| match operand {
			Operand::Argument(port) => arguments[port],
			Operand::Constant(value) => Node::add_i32_into(nodes, value),
		};
		let lhs = place(lhs);
		let rhs = place(rhs);
		CompareOperation::add_into(nodes, lhs, rhs, Type::I32, operator)
	}
}


fn reduce_match(
	nodes: &mut Vec<Node>,
	optimizations: &Optimizations,
	match_index: usize,
	match_region: &Arc<Mutex<Match>>,
) -> bool {
	let Some(binary_match) = BinaryMatch::from_region(match_region) else {
		return false;
	};
	let mut remaining_output_ports = 0..binary_match.result_count;
	let Some((first_reduced_port, first_replacement)) =
		remaining_output_ports.find_map(|output_port| {
			binary_match
				.reduce_output(nodes, optimizations, output_port)
				.map(|replacement| (output_port, replacement))
		})
	else {
		return false;
	};
	let moved_match_identifier = u32::try_from(nodes.len()).unwrap();
	let moved_match = mem::take(&mut nodes[match_index]);

	nodes.push(moved_match);

	let replacement_sources = (0..first_reduced_port)
		.map(|output_port| Link(moved_match_identifier, output_port))
		.chain(once(first_replacement))
		.chain(remaining_output_ports.map(|output_port| {
			binary_match
				.reduce_output(nodes, optimizations, output_port)
				.unwrap_or(Link(moved_match_identifier, output_port))
		}))
		.collect();

	nodes[match_index] = Node::Identity(Identity {
		sources: replacement_sources,
	});

	true
}

/// Reduce binary Match outputs selected from integer constants.
#[must_use = "propagate whether this pass changed the graph"]
pub fn reduce_match_outputs(nodes: &mut Vec<Node>, optimizations: &Optimizations) -> bool {
	let original_node_count = nodes.len();
	let mut any_match_moved = false;

	for node_index in 0..original_node_count {
		let Node::Match(match_region) = &nodes[node_index] else {
			continue;
		};
		let match_region = Arc::clone(match_region);

		any_match_moved |= reduce_match(nodes, optimizations, node_index, &match_region);
	}

	any_match_moved
}

#[cfg(test)]
mod tests {
	use ir_graph::{
		Link, Node,
		operation::integer::{CompareOperation, CompareOperator, Type},
		region::Match,
	};

	use super::reduce_match_outputs;
	use crate::catalog::Optimizations;

	/// `if (argument == 1) on_true else on_false`, one output port each.
	fn select(on_false_constant: Option<i32>, on_true_constant: Option<i32>) -> Vec<Node> {
		let mut nodes = Vec::new();
		let argument = Node::add_i32_into(&mut nodes, 7_i32);
		let one = Node::add_i32_into(&mut nodes, 1_i32);
		let predicate = CompareOperation::add_into(&mut nodes, argument, one, Type::I32, CompareOperator::Equal);
		let arm = |constant: Option<i32>| {
			move |inner: &mut Vec<Node>, arguments: u32| {
				let value = if let Some(constant) = constant {
					Node::add_i32_into(inner, constant)
				} else {
					let two = Node::add_i32_into(inner, 2_i32);
					CompareOperation::add_into(inner, Link(arguments, 0), two, Type::I32, CompareOperator::NotEqual)
				};
				alloc::vec![value]
			}
		};
		let _ = Match::add_if_into(
			&mut nodes,
			alloc::vec![argument],
			predicate,
			arm(on_false_constant),
			arm(on_true_constant),
		);
		nodes
	}

	#[test]
	fn reduces_each_constant_side() {
		for (on_false, on_true) in [(None, Some(0_i32)), (None, Some(1_i32)), (Some(0_i32), None), (Some(1_i32), None)] {
			let mut nodes = select(on_false, on_true);
			assert!(reduce_match_outputs(&mut nodes, &Optimizations::all()), "{on_false:?} {on_true:?}");
		}
	}

	#[test]
	fn keeps_non_boolean_constant() {
		let mut nodes = select(None, Some(2_i32));
		assert!(!reduce_match_outputs(&mut nodes, &Optimizations::all()));
	}

	/// `if (argument == 1) compared else 0`, where `compared` is `argument != 2` computed before
	/// the match and passed in, returned as it is.
	#[test]
	fn reduces_a_comparison_passed_in() {
		let mut nodes = Vec::new();
		let argument = Node::add_i32_into(&mut nodes, 7_i32);
		let one = Node::add_i32_into(&mut nodes, 1_i32);
		let two = Node::add_i32_into(&mut nodes, 2_i32);
		let compared = CompareOperation::add_into(&mut nodes, argument, two, Type::I32, CompareOperator::NotEqual);
		let predicate = CompareOperation::add_into(&mut nodes, argument, one, Type::I32, CompareOperator::Equal);
		let _ = Match::add_if_into(
			&mut nodes,
			alloc::vec![compared],
			predicate,
			|inner: &mut Vec<Node>, _| alloc::vec![Node::add_i32_into(inner, 0_i32)],
			|_: &mut Vec<Node>, arguments: u32| alloc::vec![Link(arguments, 0)],
		);
		assert!(reduce_match_outputs(&mut nodes, &Optimizations::all()));
	}
}
