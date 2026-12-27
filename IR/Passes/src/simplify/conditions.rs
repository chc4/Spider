//! One form for every condition, given the branches taken to reach it.
//!
//! A condition is a Boolean function of the values it tests. Each test of a value against a constant
//! is a set of the value's unsigned range, so a condition is a decision diagram whose variables are
//! the bounds of those sets, and two conditions are one function exactly when their diagrams are
//! equal, however their `and`s, `or`s and complements are written. A comparison of two values that
//! are not constants is a variable of its own.
//!
//! Branch `k` of a match runs only when the match's condition is `k`. What the matches around a
//! condition say, and the bits known of the values it tests, make up its care set: the condition may
//! have any result outside it. The form written for a condition depends only on its function within
//! the care set, so it is a constant when the branches taken decide it.
//!
//! The form never depends on how a condition was written, not even on its length: a rule that kept
//! the shorter of the two would leave one function in as many forms as it has short spellings.
//! `Diagrams::form` has the rules.
//!
//! Two values are the same when they are the same operation of the same values, whichever regions
//! they are computed in. A region is optimized before the match around it, so only a walk down from
//! that match can tell what holds in it.

use alloc::{
	collections::BTreeMap,
	rc::Rc,
	sync::{Arc, Weak},
};
use core::{
	cell::RefCell,
	hash::{Hash, Hasher},
	mem,
	ops::Range,
};
use std::hash::DefaultHasher;

use biodivine_lib_bdd::{Bdd, BddVariable, BddVariableSet};
use hashbrown::{HashMap, HashSet};
use ir_graph::{
	Link, Node, Region,
	operation::{
		LoadType,
		integer::{BinaryOperation, BinaryOperator, CompareOperation, CompareOperator, Type},
	},
	region::{Branch, Match, Repeat},
	tracer::identity_source,
};
use parking_lot::Mutex;

use super::{
	common_node_eliminator::Signature,
	control_folder::constant_at,
	known_bits::{self, Bits, Simplified},
	memory_chain::live_nodes,
};
use crate::{
	analysis::{
		interpret::{argument_count, order},
		work::is_test,
	},
	motion::chosen_match_mover::decided::{Decision, Decisions, Later, Numbers},
	normalize::identity,
};

/// The most variables of a diagram. A condition that needs more stays as it is written.
const VARIABLE_LIMIT: usize = 32;

/// The most tests of a form. A condition whose form needs more stays as it is written.
const TEST_LIMIT: usize = 64;

/// The most values of a range that is written as tests of equality.
const EQUALITIES: u64 = 2;

/// One past the greatest unsigned value.
const END: u64 = 1 << 32;

/// The values that are the same computation, wherever in the region tree they are computed.
type Class = u32;

/// How the values of a class are computed, from the classes of the operands.
#[derive(Clone, Copy)]
enum Definition {
	Constant(u32),
	Compare(CompareOperator, Class, Class),
	/// An `and`, `or` or `xor` of Booleans.
	Logic(BinaryOperator, Class, Class),
	Path(Option<u16>),
	Other,
}

/// What a value is as a Boolean: a 0/1 value itself, or whether a path is path 1 rather than path 0.
#[derive(Clone, Copy)]
enum Truth {
	/// Nothing reads the path, so it is either.
	Any,
	Is(Class),
}

/// A value that is one of two numbers.
#[derive(Clone, Copy)]
struct Table {
	/// A Boolean, or `None` when both numbers are the same.
	condition: Option<Class>,
	/// The number where the condition is 0, and where it is 1.
	numbers: [u32; 2],
}

impl Table {
	const fn constant(number: u32) -> Self {
		Self { condition: None, numbers: [number; 2] }
	}
}

/// A value that conditions test, ordered by what it is and not by when a walk reaches it, so that the
/// tests of a condition come in one order. Classes order only values that nothing else tells apart.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Subject {
	origin: Origin,
	class: Class,
}

/// Where a value comes from.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Origin {
	place: Place,
	/// The operations on the longest path to it, which grows along the chain of effects.
	depth: u32,
	/// Which output of a call or argument of a function it is, or is computed from. It comes before the fingerprint, which
	/// anything earlier in the program changes. An output of a loop or a match has none, because its
	/// port changes when an unused one is removed.
	port: u16,
	/// A digest of the operation and of its operands' fingerprints.
	fingerprint: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Place {
	/// Memory, by the bytes read and the constant offset.
	Memory(u8, u32),
	Other,
}

/// A digest that is the same on every run.
fn digest(value: impl Hash) -> u32 {
	let mut hasher = DefaultHasher::new();
	value.hash(&mut hasher);
	let bits = hasher.finish();
	u32::try_from((bits ^ (bits >> 32)) & u64::from(u32::MAX)).unwrap()
}

struct Value {
	origin: Origin,
	definition: Definition,
	bits: Bits,
}

#[derive(Default)]
struct Classes {
	values: Vec<Value>,
	by_signature: HashMap<(Signature, u16), Class>,
	/// The outputs of matches and loops that are path 0 or path 1.
	truths: HashMap<Class, Truth>,
	/// The values that are one of two numbers, but for constants and conditions themselves.
	tables: HashMap<Class, Table>,
}

impl Classes {
	fn get(&self, class: Class) -> &Value {
		&self.values[usize::try_from(class).unwrap()]
	}

	fn add(&mut self, origin: Origin, definition: Definition, bits: Bits) -> Class {
		let class = Class::try_from(self.values.len()).unwrap();
		self.values.push(Value { origin, definition, bits });
		class
	}

	/// The classes of a function's arguments.
	fn arguments(&mut self, count: u16) -> Vec<Class> {
		(0..count)
			.map(|port| {
				let origin = Origin { place: Place::Other, depth: 0, port, fingerprint: digest(port) };
				self.add(origin, Definition::Other, Bits::TOP)
			})
			.collect()
	}

	/// The class of an argument of a loop's body that changes from round to round, given what it is in
	/// the first.
	fn changing(&mut self, initial: Class) -> Class {
		let Origin { depth, fingerprint, .. } = self.get(initial).origin;
		let origin = Origin { place: Place::Other, depth: depth + 1, port: 0, fingerprint: digest([fingerprint]) };
		self.add(origin, Definition::Other, Bits::TOP)
	}

	fn subject(&self, class: Class) -> Subject {
		Subject { origin: self.get(class).origin, class }
	}

	fn depth_over(&self, operands: &[Class]) -> u32 {
		operands.iter().map(|&operand| self.get(operand).origin.depth + 1).max().unwrap_or(0)
	}

	fn fingerprints(&self, classes: &[Class]) -> Vec<u32> {
		classes.iter().map(|&class| self.get(class).origin.fingerprint).collect()
	}

	fn constant(&self, class: Class) -> Option<u32> {
		match self.get(class).definition {
			Definition::Constant(value) => Some(value),
			_ => None,
		}
	}

	/// Whether a class is computed by comparisons, and so is a function of what they test.
	fn is_condition(&self, class: Class) -> bool {
		matches!(self.get(class).definition, Definition::Compare(..) | Definition::Logic(..))
	}

	fn is_boolean(&self, class: Class) -> bool {
		self.get(class).bits.must0 <= 1
	}

	fn logic(&mut self, operator: BinaryOperator, lhs: Class, rhs: Class) -> Class {
		let operation = BinaryOperation { lhs: Link(lhs, 0), rhs: Link(rhs, 0), kind: Type::I32, operator };
		self.of(&Node::IntegerBinaryOperation(operation), 0)
	}

	fn negated(&mut self, condition: Class) -> Class {
		let one = self.of(&Node::I32(1), 0);
		self.logic(BinaryOperator::ExclusiveOr, condition, one)
	}

	fn truth(&mut self, class: Class) -> Option<Truth> {
		match self.get(class).definition {
			Definition::Path(None) => Some(Truth::Any),
			Definition::Path(Some(path @ 0..=1)) => Some(Truth::Is(self.of(&Node::I32(path.into()), 0))),
			_ if self.is_boolean(class) => Some(Truth::Is(class)),
			_ => self.truths.get(&class).copied(),
		}
	}

	/// What an output of a match is as a Boolean, if its condition is one and both branches give one.
	fn chosen_truth(&mut self, sources: &[Class]) -> Option<Truth> {
		let &[condition, on_false, on_true] = sources else {
			return None;
		};
		let (on_false, on_true) = (self.truth(on_false)?, self.truth(on_true)?);
		let (on_false, on_true) = match (on_false, on_true) {
			(Truth::Any, truth) | (truth, Truth::Any) => return Some(truth),
			(Truth::Is(on_false), Truth::Is(on_true)) => (on_false, on_true),
		};
		let Truth::Is(condition) = self.truth(condition)? else {
			return None;
		};
		let otherwise = self.negated(condition);
		let (lhs, rhs) = (
			self.logic(BinaryOperator::And, condition, on_true),
			self.logic(BinaryOperator::And, otherwise, on_false),
		);
		Some(Truth::Is(self.logic(BinaryOperator::Or, lhs, rhs)))
	}

	fn table(&self, class: Class) -> Option<Table> {
		if let Some(number) = self.constant(class) {
			return Some(Table::constant(number));
		}
		if self.is_boolean(class) {
			return Some(Table { condition: Some(class), numbers: [0, 1] });
		}
		self.tables.get(&class).copied()
	}

	/// What an operation on classes gives when its operands are chosen by one condition. Logic and
	/// comparisons of nothing but conditions are conditions of their own, which the diagrams simplify.
	fn computed_table(&self, node: &Node) -> Option<Table> {
		let (lhs, rhs, is_condition) = match node {
			Node::IntegerBinaryOperation(operation) if operation.kind == Type::I32 => {
				let is_logic = matches!(operation.operator, BinaryOperator::And | BinaryOperator::Or | BinaryOperator::ExclusiveOr);
				(operation.lhs.0, operation.rhs.0, is_logic && self.is_boolean(operation.lhs.0) && self.is_boolean(operation.rhs.0))
			}
			Node::IntegerCompareOperation(compare) if compare.kind == Type::I32 => {
				let is_chosen = [compare.lhs.0, compare.rhs.0].iter().any(|operand| self.tables.contains_key(operand));
				(compare.lhs.0, compare.rhs.0, !is_chosen)
			}
			_ => return None,
		};
		if is_condition {
			return None;
		}
		let (lhs, rhs) = (self.table(lhs)?, self.table(rhs)?);
		let condition = match (lhs.condition, rhs.condition) {
			(Some(lhs), Some(rhs)) if lhs != rhs => return None,
			(lhs, rhs) => lhs.or(rhs)?,
		};
		let number = |row: usize| {
			let known = |link: Link| Bits::constant(self.table(link.0).expect("each operand has a table").numbers[row]);
			known_bits::operation(node, 0, known).value()
		};
		Some(Table { condition: Some(condition), numbers: [number(0)?, number(1)?] })
	}

	/// What an output of a match is, if the numbers that its branches give are two.
	fn chosen_table(&mut self, sources: &[Class]) -> Option<Table> {
		let &[condition, on_false, on_true] = sources else {
			return None;
		};
		let (on_false, on_true) = (self.table(on_false)?, self.table(on_true)?);
		let first = on_false.numbers[0];
		let given = || on_false.numbers.into_iter().chain(on_true.numbers);
		let other = given().find(|&number| number != first)?;
		if given().any(|number| number != first && number != other) {
			return None;
		}
		let mut is_other = |table: Table| match (table.numbers.map(|number| number == other), table.condition) {
			([false, true], Some(condition)) => condition,
			([true, false], Some(condition)) => self.negated(condition),
			([is_other, _], _) => self.of(&Node::I32(is_other.into()), 0),
		};
		let sources = [condition, is_other(on_false), is_other(on_true)];
		let Truth::Is(condition) = self.chosen_truth(&sources)? else {
			return None;
		};
		Some(Table { condition: Some(condition), numbers: [first, other] })
	}

	/// Notes that `output`, of a match or a loop, is one of two numbers, if what decides which is there
	/// outside of the node.
	fn note_table(&mut self, output: Class, table: Option<Table>, links: &HashMap<Class, Link>) {
		if let Some(table @ Table { condition: Some(condition), .. }) = table
			&& !self.is_boolean(output)
			&& Subjects::of(self, condition).classes().all(|class| links.contains_key(&class))
		{
			self.tables.insert(output, table);
		}
	}

	/// The class of an output of a match or a loop that is `truth` as a Boolean. An integer that is only
	/// ever a 0/1 value is that condition, and a path has it as its truth.
	///
	/// The regions of the node can test what only they have, such as what their work gives. The output is
	/// then a decision of its own.
	fn decided(&mut self, output: Class, truth: Option<Truth>, is_boolean: bool, links: &HashMap<Class, Link>) -> Class {
		let Some(truth) = truth else {
			return output;
		};
		if let Truth::Is(condition) = truth {
			if Subjects::of(self, condition).classes().any(|class| !links.contains_key(&class)) {
				return output;
			}
			if is_boolean {
				return condition;
			}
		}
		self.truths.insert(output, truth);
		output
	}

	/// The classes of the outputs of a match or a loop, given the classes that decide each one.
	fn region_outputs(&mut self, node: &Node, sources: &[Vec<Class>], of: impl Fn(Link) -> Class) -> Vec<Class> {
		(0..)
			.zip(sources)
			.map(|(port, sources)| {
				let bits = known_bits::operation(node, port, |link| self.get(of(link)).bits);
				let fingerprint = digest((mem::discriminant(node), self.fingerprints(sources)));
				self.add(Origin { place: Place::Other, depth: self.depth_over(sources), port: 0, fingerprint }, Definition::Other, bits)
			})
			.collect()
	}

	/// The classes of a node's outputs, given the classes of the values it uses.
	fn outputs(&mut self, node: &Node, of: impl Fn(Link) -> Class) -> Vec<Class> {
		if Signature::of(node).is_none() {
			let place = match node {
				Node::MemoryLoad(load) => {
					let bytes = match load.kind {
						LoadType::I32_U8 | LoadType::I32_S8 | LoadType::I64_U8 | LoadType::I64_S8 => 1,
						LoadType::I32_U16 | LoadType::I32_S16 | LoadType::I64_U16 | LoadType::I64_S16 => 2,
						_ => 4,
					};
					self.constant(of(load.source.offset)).map_or(Place::Other, |offset| Place::Memory(bytes, offset))
				}
				_ => Place::Other,
			};
			let mut operands = Vec::new();
			node.for_each_outer(|link| operands.push(of(link)));
			let depth = self.depth_over(&operands);
			let operation = (mem::discriminant(node), self.fingerprints(&operands));
			return (0..node.result_count())
				.map(|port| {
					let bits = known_bits::operation(node, port, |link| self.get(of(link)).bits);
					let origin = Origin { place, depth, port, fingerprint: digest((&operation, port)) };
					self.add(origin, Definition::Other, bits)
				})
				.collect();
		}
		let mut operation = node.duplicate_operation();
		operation.for_each_mut_outer(|link| *link = Link(of(*link), 0));
		(0..node.result_count()).map(|port| self.of(&operation, port)).collect()
	}

	fn of_expression(&mut self, expression: &Expression) -> Class {
		expression.build(&|class| Link(class, 0), &mut |node| Link(self.of(&node, 0), 0)).0
	}

	/// The class of an output of an operation whose operands are classes.
	fn of(&mut self, operation: &Node, port: u16) -> Class {
		let signature = (Signature::of(operation).expect("the operation determines its value"), port);
		if let Some(&class) = self.by_signature.get(&signature) {
			return class;
		}
		let table = self.computed_table(operation);
		if let Some(Table { condition: Some(condition), numbers }) = table {
			let class = match numbers {
				[0, 1] => Some(condition),
				[1, 0] => Some(self.negated(condition)),
				[first, other] if first == other => Some(self.of(&Node::I32(first.cast_signed()), 0)),
				_ => None,
			};
			if let Some(class) = class {
				self.by_signature.insert(signature, class);
				return class;
			}
		}
		let definition = match operation {
			&Node::I32(value) => Definition::Constant(value.cast_unsigned()),
			&Node::Path(path) => Definition::Path(path),
			Node::IntegerCompareOperation(compare) if compare.kind == Type::I32 => {
				Definition::Compare(compare.operator, compare.lhs.0, compare.rhs.0)
			}
			Node::IntegerBinaryOperation(binary)
				if binary.kind == Type::I32
					&& matches!(binary.operator, BinaryOperator::And | BinaryOperator::Or | BinaryOperator::ExclusiveOr)
					&& self.is_boolean(binary.lhs.0)
					&& self.is_boolean(binary.rhs.0) =>
			{
				Definition::Logic(binary.operator, binary.lhs.0, binary.rhs.0)
			}
			_ => Definition::Other,
		};
		let bits = known_bits::operation(operation, port, |link| self.get(link.0).bits);
		if let (Definition::Compare(..) | Definition::Logic(..), Some(value)) = (definition, bits.value()) {
			let class = self.of(&Node::I32(value.cast_signed()), 0);
			self.by_signature.insert(signature, class);
			return class;
		}
		let mut operands = Vec::new();
		let mut by_fingerprint = operation.duplicate_operation();
		by_fingerprint.for_each_mut_outer(|link| {
			operands.push(link.0);
			link.0 = self.get(link.0).origin.fingerprint;
		});
		let fingerprint = digest((Signature::of(&by_fingerprint).expect("the operation determines its value"), port));
		// What is computed from an output of a call comes where that output does.
		let of_deepest = operands.iter().map(|&operand| self.get(operand).origin).max_by_key(|origin| origin.depth);
		let port = if port == 0 { of_deepest.map_or(0, |origin| origin.port) } else { port };
		let origin = Origin { place: Place::Other, depth: self.depth_over(&operands), port, fingerprint };
		let class = self.add(origin, definition, bits);
		self.by_signature.insert(signature, class);
		if let Some(table) = table {
			self.tables.insert(class, table);
		}
		class
	}
}

/// The unsigned values for which a comparison with a constant holds.
fn holding(operator: CompareOperator, constant: u32, is_left: bool) -> Vec<Range<u64>> {
	let value = u64::from(constant);
	let sign = END / 2;
	// the values of a signed order run from the least negative to the greatest positive
	let between = |is_signed: bool, from: u64, to: u64| -> Vec<Range<u64>> {
		if is_signed && from < sign && to > sign {
			Vec::from([from + sign..END, 0..to - sign])
		} else if is_signed {
			Vec::from([(from + sign) % END..(to + sign - 1) % END + 1])
		} else {
			Vec::from([from..to])
		}
	};
	let sets = match operator {
		CompareOperator::Equal => Vec::from([value..value + 1]),
		CompareOperator::NotEqual => Vec::from([0..value, value + 1..END]),
		CompareOperator::LessThan { is_signed } | CompareOperator::LessThanEqual { is_signed } => {
			let is_strict = matches!(operator, CompareOperator::LessThan { .. });
			let place = if is_signed { (value + sign) % END } else { value };
			let (from, to) = match (is_left, is_strict) {
				(true, true) => (place + 1, END),
				(true, false) => (place, END),
				(false, true) => (0, place),
				(false, false) => (0, place + 1),
			};
			if from >= to { Vec::new() } else { between(is_signed, from, to) }
		}
	};
	sets.into_iter().filter(|range| !range.is_empty()).collect()
}

/// A condition as the tests to compute.
#[derive(Clone)]
enum Expression {
	Constant(bool),
	/// A 0/1 value as it is.
	Value(Class),
	/// `class operator constant`, or `constant operator class` when the constant is on the left.
	Test { operator: CompareOperator, class: Class, constant: u32, is_left: bool },
	/// `lhs operator rhs`.
	Comparison(CompareOperator, Class, Class),
	Logic(BinaryOperator, Box<Expression>, Box<Expression>),
}

impl Expression {
	fn and(self, other: Self) -> Self {
		match (self, other) {
			(Self::Constant(false), _) | (_, Self::Constant(false)) => Self::Constant(false),
			(Self::Constant(true), kept) | (kept, Self::Constant(true)) => kept,
			(lhs, rhs) => Self::Logic(BinaryOperator::And, Box::new(lhs), Box::new(rhs)),
		}
	}

	fn or(self, other: Self) -> Self {
		match (self, other) {
			(Self::Constant(true), _) | (_, Self::Constant(true)) => Self::Constant(true),
			(Self::Constant(false), kept) | (kept, Self::Constant(false)) => kept,
			(lhs, rhs) => Self::Logic(BinaryOperator::Or, Box::new(lhs), Box::new(rhs)),
		}
	}

	/// The opposite condition, with as many tests.
	fn complement(self) -> Self {
		match self {
			Self::Constant(value) => Self::Constant(!value),
			Self::Value(class) => Self::Test { operator: CompareOperator::Equal, class, constant: 0, is_left: false },
			Self::Test { operator, class, constant, is_left } => {
				let (operator, is_swapped) = opposite(operator);
				Self::Test { operator, class, constant, is_left: is_left != is_swapped }
			}
			Self::Comparison(operator, lhs, rhs) => {
				let (operator, lhs, rhs) = complement(operator, lhs, rhs);
				Self::Comparison(operator, lhs, rhs)
			}
			Self::Logic(operator, lhs, rhs) => {
				let (operator, lhs) = match operator {
					BinaryOperator::And => (BinaryOperator::Or, lhs.complement()),
					BinaryOperator::Or => (BinaryOperator::And, lhs.complement()),
					_ => (operator, *lhs),
				};
				Self::Logic(operator, Box::new(lhs), Box::new(rhs.complement()))
			}
		}
	}

	/// Whether it is the negative one of itself and its complement: an `and`, a test of what a value is
	/// not, or an `xor` whose last part is negative, as only that part differs in the complement.
	/// `is_boolean` holds for the classes of 0/1 values.
	fn is_negative(&self, is_boolean: &impl Fn(Class) -> bool) -> bool {
		match self {
			Self::Constant(_) | Self::Value(_) => false,
			&Self::Test { operator: CompareOperator::Equal, class, constant: 0, .. } => is_boolean(class),
			Self::Test { operator, .. } | Self::Comparison(operator, ..) => {
				matches!(operator, CompareOperator::NotEqual | CompareOperator::LessThanEqual { .. })
			}
			Self::Logic(BinaryOperator::ExclusiveOr, _, last) => last.is_negative(is_boolean),
			Self::Logic(operator, ..) => *operator == BinaryOperator::And,
		}
	}

	/// Adds the nodes that compute it, where `link` gives the value of a class and `add` adds a
	/// node.
	fn build(&self, link: &impl Fn(Class) -> Link, add: &mut impl FnMut(Node) -> Link) -> Link {
		let kind = Type::I32;
		match self {
			&Self::Constant(value) => add(Node::I32(i32::from(value))),
			&Self::Value(class) => link(class),
			&Self::Test { operator, class, constant, is_left } => {
				let constant = add(Node::I32(constant.cast_signed()));
				let (lhs, rhs) = if is_left { (constant, link(class)) } else { (link(class), constant) };
				add(Node::IntegerCompareOperation(CompareOperation { lhs, rhs, kind, operator }))
			}
			&Self::Comparison(operator, lhs, rhs) => {
				add(Node::IntegerCompareOperation(CompareOperation { lhs: link(lhs), rhs: link(rhs), kind, operator }))
			}
			Self::Logic(operator, lhs, rhs) => {
				let (lhs, rhs) = (lhs.build(link, add), rhs.build(link, add));
				add(Node::IntegerBinaryOperation(BinaryOperation { lhs, rhs, kind, operator: *operator }))
			}
		}
	}

	/// The classes it computes from.
	fn subjects(&self) -> Vec<Class> {
		match self {
			Self::Constant(_) => Vec::new(),
			&Self::Value(class) | &Self::Test { class, .. } => Vec::from([class]),
			&Self::Comparison(_, lhs, rhs) => Vec::from([lhs, rhs]),
			Self::Logic(_, lhs, rhs) => [lhs.subjects(), rhs.subjects()].concat(),
		}
	}
}

/// The operator of a comparison's complement, and whether its operands are the other way around.
fn opposite(operator: CompareOperator) -> (CompareOperator, bool) {
	match operator {
		CompareOperator::Equal => (CompareOperator::NotEqual, false),
		CompareOperator::NotEqual => (CompareOperator::Equal, false),
		CompareOperator::LessThan { is_signed } => (CompareOperator::LessThanEqual { is_signed }, true),
		CompareOperator::LessThanEqual { is_signed } => (CompareOperator::LessThan { is_signed }, true),
	}
}

/// The complement of a comparison.
fn complement(operator: CompareOperator, lhs: Class, rhs: Class) -> (CompareOperator, Class, Class) {
	let (operator, is_swapped) = opposite(operator);
	if is_swapped { (operator, rhs, lhs) } else { (operator, lhs, rhs) }
}

/// How a comparison is a function of what it tests.
enum Tested {
	/// A value compared with a constant, and the values for which it holds.
	Value(Class, Vec<Range<u64>>),
	/// A condition compared with a constant: the results for a condition that fails and that holds.
	Condition(Class, [bool; 2]),
	Values,
}

impl Classes {
	/// A comparison of two values as `==` or `<`, and whether it is that one's complement.
	fn positive(&self, operator: CompareOperator, lhs: Class, rhs: Class) -> ((CompareOperator, Class, Class), bool) {
		let is_complement = matches!(operator, CompareOperator::NotEqual | CompareOperator::LessThanEqual { .. });
		let (operator, lhs, rhs) = if is_complement { complement(operator, lhs, rhs) } else { (operator, lhs, rhs) };
		let is_swapped = operator == CompareOperator::Equal && self.subject(rhs) < self.subject(lhs);
		let (lhs, rhs) = if is_swapped { (rhs, lhs) } else { (lhs, rhs) };
		((operator, lhs, rhs), is_complement)
	}

	fn tested(&self, operator: CompareOperator, lhs: Class, rhs: Class) -> Tested {
		let (class, ranges) = match (self.constant(lhs), self.constant(rhs)) {
			(None, Some(constant)) => (lhs, holding(operator, constant, false)),
			(Some(constant), None) => (rhs, holding(operator, constant, true)),
			_ => return Tested::Values,
		};
		if self.is_condition(class) {
			Tested::Condition(class, [0, 1].map(|value| ranges.iter().any(|range| range.contains(&value))))
		} else {
			Tested::Value(class, ranges)
		}
	}
}

/// What a diagram's variables are about.
#[derive(Default)]
struct Subjects {
	/// Each value tested, with the bounds of the sets it is tested for. Variable `k` of a value is
	/// whether it is below bound `k`.
	values: BTreeMap<Subject, Vec<u64>>,
	/// The comparisons of two values, as `Classes::positive` gives them.
	comparisons: Vec<(CompareOperator, Class, Class)>,
	/// The conditions that are collected. A condition can share its parts many times over.
	collected: HashSet<Class>,
}

impl Subjects {
	/// What a condition tests.
	fn of(classes: &Classes, condition: Class) -> Self {
		let mut subjects = Self::default();
		subjects.collect(classes, condition);
		subjects
	}

	/// The values that are tested.
	fn classes(&self) -> impl Iterator<Item = Class> {
		self.values.keys().map(|subject| subject.class).chain(self.comparisons.iter().flat_map(|&(_, lhs, rhs)| [lhs, rhs]))
	}

	fn bound(&mut self, classes: &Classes, class: Class, ranges: &[Range<u64>]) {
		let end = u64::from(classes.get(class).bits.must0) + 1;
		let bounds = self.values.entry(classes.subject(class)).or_default();
		for bound in ranges.iter().flat_map(|range| [range.start, range.end]) {
			if bound != 0 && bound < end && !bounds.contains(&bound) {
				bounds.push(bound);
			}
		}
		bounds.sort_unstable();
	}

	/// Adds what `class` being nonzero depends on.
	fn collect(&mut self, classes: &Classes, class: Class) {
		if !self.collected.insert(class) {
			return;
		}
		match classes.get(class).definition {
			Definition::Constant(_) => {}
			Definition::Compare(operator, lhs, rhs) => match classes.tested(operator, lhs, rhs) {
				Tested::Value(class, ranges) => self.bound(classes, class, &ranges),
				Tested::Condition(class, _) => self.collect(classes, class),
				Tested::Values => {
					let (comparison, _) = classes.positive(operator, lhs, rhs);
					if !self.comparisons.contains(&comparison) {
						self.comparisons.push(comparison);
						self.comparisons.sort_unstable_by_key(|&(operator, lhs, rhs)| {
							(classes.subject(lhs), classes.subject(rhs), operator != CompareOperator::Equal, operator == CompareOperator::LessThan { is_signed: true })
						});
					}
				}
			},
			Definition::Logic(_, lhs, rhs) => {
				self.collect(classes, lhs);
				self.collect(classes, rhs);
			}
			Definition::Path(_) | Definition::Other => self.bound(classes, class, core::slice::from_ref(&(1..END))),
		}
	}

	/// Adds what `class` being `value` depends on.
	fn collect_equal(&mut self, classes: &Classes, class: Class, value: u32) {
		if classes.is_condition(class) {
			self.collect(classes, class);
		} else {
			self.bound(classes, class, &holding(CompareOperator::Equal, value, false));
		}
	}

	fn intersects(&self, other: &Self) -> bool {
		self.values.keys().any(|subject| other.values.contains_key(subject))
			|| self.comparisons.iter().any(|class| other.comparisons.contains(class))
	}

	fn count(&self) -> usize {
		self.values.values().map(Vec::len).sum::<usize>() + self.comparisons.len()
	}
}

/// The diagrams over the variables of some subjects.
struct Diagrams<'a> {
	classes: &'a Classes,
	set: BddVariableSet,
	/// Each value with its bounds and their variables.
	values: BTreeMap<Subject, Vec<(u64, BddVariable)>>,
	comparisons: Vec<((CompareOperator, Class, Class), BddVariable)>,
	/// The values and then the comparisons, in order.
	axes: Vec<Axis>,
	/// That a value is below a bound only if it is below every greater one.
	domain: Bdd,
	/// Where each condition holds that `truth` has been asked for.
	truths: RefCell<HashMap<Class, Bdd>>,
}

/// Something that a condition tests, with the cells that its tests cut its values into.
struct Axis {
	subject: AxisSubject,
	variables: Vec<BddVariable>,
	/// What the variables are in each cell.
	cells: Vec<Vec<(BddVariable, bool)>>,
}

impl Axis {
	/// How many values a cell has.
	fn width(&self, cell: usize) -> u64 {
		match &self.subject {
			AxisSubject::Value(_, edges) => edges[cell + 1] - edges[cell],
			AxisSubject::Comparison(..) => 1,
		}
	}
}

enum AxisSubject {
	/// A value and where its cells begin, and its end.
	Value(Class, Vec<u64>),
	/// A comparison, which fails in its first cell and holds in its second.
	Comparison(CompareOperator, Class, Class),
}

/// A condition within its care set: where it holds and where it does not.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Function {
	on: Bdd,
	off: Bdd,
}

impl Function {
	/// Whether one condition can stand for both.
	fn agrees(&self, other: &Self) -> bool {
		self.on.and(&other.off).is_false() && self.off.and(&other.on).is_false()
	}

	fn without(&self, variables: &[BddVariable]) -> Self {
		Self { on: self.on.exists(variables), off: self.off.exists(variables) }
	}

	fn given(&self, assignment: &[(BddVariable, bool)]) -> Self {
		Self { on: self.on.restrict(assignment), off: self.off.restrict(assignment) }
	}

	fn complement(&self) -> Self {
		Self { on: self.off.clone(), off: self.on.clone() }
	}

	fn is_constant(&self) -> bool {
		self.on.is_false() || self.off.is_false()
	}

	/// Whether it holds only where the other one may.
	fn implies(&self, other: &Self) -> bool {
		self.on.and(&other.off).is_false()
	}

	/// One condition for both, which agree.
	fn joined(&self, other: &Self) -> Self {
		Self { on: self.on.or(&other.on), off: self.off.or(&other.off) }
	}

	/// Whether no value has both results.
	fn is_consistent(&self) -> bool {
		self.on.and(&self.off).is_false()
	}

	fn is_impossible(&self) -> bool {
		self.on.is_false() && self.off.is_false()
	}
}

/// What was found for the functions met so far.
#[derive(Default)]
struct Known {
	resolved: HashMap<Function, Bdd>,
	forms: HashMap<Function, Option<Expression>>,
}

impl<'a> Diagrams<'a> {
	fn new(classes: &'a Classes, subjects: &Subjects) -> Self {
		let set = BddVariableSet::new_anonymous(u16::try_from(subjects.count()).unwrap());
		let mut variables = set.variables().into_iter();
		let mut next = || variables.next().expect("a variable of each bound and comparison");
		let values: BTreeMap<Subject, Vec<(u64, BddVariable)>> = subjects
			.values
			.iter()
			.map(|(&subject, bounds)| (subject, bounds.iter().map(|&bound| (bound, next())).collect()))
			.collect();
		let comparisons: Vec<_> = subjects.comparisons.iter().map(|&comparison| (comparison, next())).collect();
		let mut domain = set.mk_true();
		for pair in values.values().flat_map(|bounds| bounds.windows(2)) {
			domain = domain.and(&set.mk_var(pair[0].1).imp(&set.mk_var(pair[1].1)));
		}
		let value_axes = values.iter().map(|(&Subject { class, .. }, bounds)| {
			let end = u64::from(classes.get(class).bits.must0) + 1;
			let edges = core::iter::once(0).chain(bounds.iter().map(|bound| bound.0)).chain([end]).collect();
			let cell = |k| bounds.iter().enumerate().map(|(at, bound)| (bound.1, at >= k)).collect();
			Axis {
				subject: AxisSubject::Value(class, edges),
				variables: bounds.iter().map(|bound| bound.1).collect(),
				cells: (0..=bounds.len()).map(cell).collect(),
			}
		});
		let comparison_axes = comparisons.iter().map(|&((operator, lhs, rhs), variable)| Axis {
			subject: AxisSubject::Comparison(operator, lhs, rhs),
			variables: Vec::from([variable]),
			cells: [false, true].map(|holds| Vec::from([(variable, holds)])).into(),
		});
		let axes = value_axes.chain(comparison_axes).collect();
		Self { classes, set, values, comparisons, axes, domain, truths: RefCell::default() }
	}

	fn below(&self, class: Class, bound: u64) -> Bdd {
		if bound == 0 {
			return self.set.mk_false();
		}
		let found = self.values[&self.classes.subject(class)].iter().find(|(known, _)| *known == bound);
		found.map_or_else(|| self.set.mk_true(), |&(_, variable)| self.set.mk_var(variable))
	}

	fn within(&self, class: Class, ranges: &[Range<u64>]) -> Bdd {
		ranges.iter().fold(self.set.mk_false(), |found, range| {
			found.or(&self.below(class, range.end).and_not(&self.below(class, range.start)))
		})
	}

	/// Where `class` is nonzero.
	fn truth(&self, class: Class) -> Bdd {
		if let Some(truth) = self.truths.borrow().get(&class) {
			return truth.clone();
		}
		let truth = self.computed_truth(class);
		self.truths.borrow_mut().insert(class, truth.clone());
		truth
	}

	fn computed_truth(&self, class: Class) -> Bdd {
		match self.classes.get(class).definition {
			Definition::Constant(value) => {
				if value == 0 {
					self.set.mk_false()
				} else {
					self.set.mk_true()
				}
			}
			Definition::Compare(operator, lhs, rhs) => match self.classes.tested(operator, lhs, rhs) {
				Tested::Value(class, ranges) => self.within(class, &ranges),
				Tested::Condition(class, [fails, holds]) => {
					let truth = self.truth(class);
					match (fails, holds) {
						(false, false) => self.set.mk_false(),
						(false, true) => truth,
						(true, false) => truth.not(),
						(true, true) => self.set.mk_true(),
					}
				}
				Tested::Values => {
					let (comparison, is_complement) = self.classes.positive(operator, lhs, rhs);
					let found = self.comparisons.iter().find(|(known, _)| *known == comparison);
					let &(_, variable) = found.expect("the comparison has a variable");
					self.set.mk_literal(variable, !is_complement)
				}
			},
			Definition::Logic(operator, lhs, rhs) => {
				let (lhs, rhs) = (self.truth(lhs), self.truth(rhs));
				match operator {
					BinaryOperator::And => lhs.and(&rhs),
					BinaryOperator::Or => lhs.or(&rhs),
					_ => lhs.xor(&rhs),
				}
			}
			Definition::Path(_) | Definition::Other => self.within(class, core::slice::from_ref(&(1..END))),
		}
	}

	/// Where `class` is `value`.
	fn equal(&self, class: Class, value: u32) -> Bdd {
		if !self.classes.is_condition(class) {
			return self.within(class, &holding(CompareOperator::Equal, value, false));
		}
		match value {
			0 => self.truth(class).not(),
			1 => self.truth(class),
			_ => self.set.mk_false(),
		}
	}

	fn cell(&self, assignment: &[(BddVariable, bool)]) -> Bdd {
		assignment.iter().fold(self.set.mk_true(), |cell, &(variable, value)| cell.and(&self.set.mk_literal(variable, value)))
	}

	fn within_cells(&self, axis: usize, cells: &[usize]) -> Bdd {
		cells.iter().fold(self.set.mk_false(), |found, &cell| found.or(&self.cell(&self.axes[axis].cells[cell])))
	}

	/// The condition with a result everywhere, which `function` agrees with. An axis that need not be
	/// tested is not, and cells that can share a result do. One that can share several shares that of
	/// the widest cell.
	///
	/// A cell that never happens gets the result of the nearest cells that do, of those below and above it
	/// the ones with more values, and so makes one range with them. It gets the result of the widest cell
	/// instead when the range would only hide a test of equality.
	fn total(&self, function: Function, known: &mut Known) -> Function {
		let on = self.resolved(function, known).and(&self.domain);
		Function { off: self.domain.and_not(&on), on }
	}

	fn resolved(&self, mut function: Function, known: &mut Known) -> Bdd {
		if function.on.is_false() {
			return self.set.mk_false();
		}
		if function.off.is_false() {
			return self.set.mk_true();
		}
		if let Some(found) = known.resolved.get(&function) {
			return found.clone();
		}
		let met = function.clone();
		let mut first = None;
		for (id, axis) in self.axes.iter().enumerate() {
			let without = function.without(&axis.variables);
			if without.is_consistent() {
				function = without;
			} else {
				first.get_or_insert(id);
			}
		}
		let first = first.expect("a condition that is no constant depends on something");
		let axis = &self.axes[first];
		let mut groups: Vec<(Vec<usize>, Function)> = Vec::new();
		// the group of each cell that happens
		let mut group_of: BTreeMap<usize, usize> = BTreeMap::new();
		let mut by_width: Vec<usize> = (0..axis.cells.len()).collect();
		by_width.sort_by_key(|&cell| core::cmp::Reverse(axis.width(cell)));
		for &cell in &by_width {
			let given = function.given(&axis.cells[cell]);
			if given.is_impossible() {
				continue;
			}
			let found = groups.iter().position(|(_, group)| group.agrees(&given)).unwrap_or(groups.len());
			if let Some((cells, group)) = groups.get_mut(found) {
				cells.push(cell);
				*group = group.joined(&given);
			} else {
				groups.push((Vec::from([cell]), given));
			}
			group_of.insert(cell, found);
		}
		for cell in (0..axis.cells.len()).filter(|cell| !group_of.contains_key(cell)) {
			// the group of the nearest cells on one side, and the values of those that have it
			let run = |cells: Vec<(usize, usize)>| {
				let &(nearest, group) = cells.first()?;
				let same = (0..).zip(&cells).take_while(|&(k, &(at, other))| at.abs_diff(nearest) == k && other == group);
				Some((same.map(|(_, &(at, _))| axis.width(at)).sum::<u64>(), group))
			};
			let below = run(group_of.range(..cell).rev().map(|(&at, &group)| (at, group)).collect());
			let above = run(group_of.range(cell..).map(|(&at, &group)| (at, group)).collect());
			let sides = above.into_iter().chain(below);
			let (run, group) = sides.max_by_key(|side| side.0).expect("a condition has a result somewhere");
			let hides_equality = run == 1 || (run <= EQUALITIES && axis.width(cell) <= EQUALITIES);
			// the first group is that of the widest cell
			groups[if hides_equality { 0 } else { group }].0.push(cell);
		}
		let resolved = groups.into_iter().fold(self.set.mk_false(), |found, (cells, group)| {
			found.or(&self.within_cells(first, &cells).and(&self.resolved(group, known)))
		});
		known.resolved.insert(met, resolved.clone());
		resolved
	}

	/// The one expression of a condition that has a result everywhere, or `None` when it has too many
	/// tests:
	///
	/// - An `and`, `or` or `xor` of conditions that share no axis is written as one. The finest such
	///   parts are unique, and come in the order of their first axes.
	/// - Any other condition is told apart by the cells of its first axis. Those where it always holds,
	///   or never does, come first as one test. The cells left are grouped by what the condition is in
	///   them, and each group is one test.
	/// - A condition that holds in the first cell of every axis is the complement of the form of its
	///   opposite, so that a condition and its opposite have the same tests.
	fn form(&self, function: &Function, known: &mut Known) -> Option<Expression> {
		if function.is_constant() {
			return Some(Expression::Constant(function.off.is_false()));
		}
		let all: Vec<usize> = (0..self.axes.len()).collect();
		if self.holds_at_origin(function, &all) {
			return Some(self.form(&function.complement(), known)?.complement());
		}
		if let Some(found) = known.forms.get(function) {
			return found.clone();
		}
		let depends = |axis: &usize| !function.without(&self.axes[*axis].variables).is_consistent();
		let axes: Vec<usize> = (0..self.axes.len()).filter(depends).collect();
		let split = [BinaryOperator::And, BinaryOperator::Or, BinaryOperator::ExclusiveOr].into_iter().find_map(|operator| {
			let parts = self.parts(function, &axes, operator);
			(parts.len() > 1).then_some((operator, parts))
		});
		let form = match split {
			Some((operator, parts)) => self.join(function, &axes, operator, parts, known),
			None => self.by_cells(function, axes[0], known),
		};
		let form = form.filter(|form| tests(form) <= TEST_LIMIT);
		known.forms.insert(function.clone(), form.clone());
		form
	}

	/// The variables of the axes in `axes` that are not in `part`.
	fn others(&self, axes: &[usize], part: &[usize]) -> Vec<BddVariable> {
		axes.iter().filter(|axis| !part.contains(axis)).flat_map(|&axis| self.axes[axis].variables.iter().copied()).collect()
	}

	/// The first cell of every axis in `axes` that is not in `part`.
	fn origin(&self, axes: &[usize], part: &[usize]) -> Vec<(BddVariable, bool)> {
		axes.iter().filter(|axis| !part.contains(axis)).flat_map(|&axis| self.axes[axis].cells[0].iter().copied()).collect()
	}

	/// The finest parts of the axes such that the condition is `operator` of one condition of each.
	///
	/// A part without the last axis is also one of the condition with that axis projected away, so the
	/// parts are those of the projection that still split off, and the last axis with all others.
	fn parts(&self, function: &Function, axes: &[usize], operator: BinaryOperator) -> Vec<Vec<usize>> {
		let Some((&last, others)) = axes.split_last() else { return Vec::new() };
		let projected = match operator {
			BinaryOperator::ExclusiveOr => function.given(&self.axes[last].cells[0]),
			_ => function.without(&self.axes[last].variables),
		};
		let found = self.parts(&projected, others, operator).into_iter();
		let (mut parts, joined): (Vec<_>, Vec<_>) = found.partition(|part| self.splits_off(function, axes, part, operator));
		let mut rest = joined.concat();
		rest.push(last);
		rest.sort_unstable();
		parts.push(rest);
		parts
	}

	/// Whether the condition is `operator` of a condition of the axes in `part` and one of the others.
	fn splits_off(&self, function: &Function, axes: &[usize], part: &[usize], operator: BinaryOperator) -> bool {
		let rest: Vec<usize> = axes.iter().copied().filter(|axis| !part.contains(axis)).collect();
		let is_product = |set: &Bdd| set.exists(&self.others(axes, part)).and(&set.exists(&self.others(axes, &rest))) == *set;
		match operator {
			BinaryOperator::And => is_product(&function.on),
			BinaryOperator::Or => is_product(&function.off),
			_ => {
				let (lhs, rhs) = (function.given(&self.origin(axes, part)), function.given(&self.origin(axes, &rest)));
				let combined = lhs.on.xor(&rhs.on);
				let combined = if self.holds_at_origin(function, axes) { combined.not() } else { combined };
				function.on.xor(&combined).and(&function.on.or(&function.off)).is_false()
			}
		}
	}

	fn holds_at_origin(&self, function: &Function, axes: &[usize]) -> bool {
		!function.given(&self.origin(axes, &[])).on.is_false()
	}

	/// The expression of a condition that is `operator` of a condition of each part.
	fn join(
		&self,
		function: &Function,
		axes: &[usize],
		operator: BinaryOperator,
		mut parts: Vec<Vec<usize>>,
		known: &mut Known,
	) -> Option<Expression> {
		parts.sort_unstable();
		// each part of an `xor` has the other parts' result at the origin in it
		let is_last_complement = parts.len().is_multiple_of(2) && self.holds_at_origin(function, axes);
		let mut joined: Option<Expression> = None;
		for (at, part) in parts.iter().enumerate() {
			let others = self.others(axes, part);
			let inner = match operator {
				BinaryOperator::And => {
					let on = function.on.exists(&others);
					Function { off: function.off.exists(&others).and_not(&on), on }
				}
				BinaryOperator::Or => {
					let off = function.off.exists(&others);
					Function { on: function.on.exists(&others).and_not(&off), off }
				}
				_ => {
					let inner = function.given(&self.origin(axes, part));
					if is_last_complement && at + 1 == parts.len() { inner.complement() } else { inner }
				}
			};
			let inner = self.form(&inner, known)?;
			joined = Some(match joined {
				Some(found) => Expression::Logic(operator, Box::new(found), Box::new(inner)),
				None => inner,
			});
		}
		joined
	}

	/// The expression of a condition by the cells of an axis it depends on.
	fn by_cells(&self, function: &Function, axis: usize, known: &mut Known) -> Option<Expression> {
		let (mut always, mut never) = (Vec::new(), Vec::new());
		let mut groups: Vec<(Vec<usize>, Function)> = Vec::new();
		for (cell, assignment) in self.axes[axis].cells.iter().enumerate() {
			let given = function.given(assignment);
			if given.off.is_false() {
				always.push(cell);
			} else if given.on.is_false() {
				never.push(cell);
			} else if let Some((cells, _)) = groups.iter_mut().find(|(_, group)| group.agrees(&given)) {
				cells.push(cell);
			} else {
				groups.push((Vec::from([cell]), given));
			}
		}
		let test = |cells: &[usize]| self.test(axis, cells);
		if groups.is_empty() {
			return Some(test(&always));
		}
		if !always.is_empty() || !never.is_empty() {
			let holds_first = never.is_empty() || (!always.is_empty() && tests(&test(&always)) <= tests(&test(&never)));
			let settled = self.within_cells(axis, if holds_first { &always } else { &never });
			let rest = Function { on: function.on.and_not(&settled), off: function.off.and_not(&settled) };
			let rest = self.total(rest, known);
			let rest = self.form(&rest, known)?;
			return Some(if holds_first {
				test(&always).or(rest)
			} else {
				let cells: Vec<usize> = (0..self.axes[axis].cells.len()).filter(|cell| !never.contains(cell)).collect();
				test(&cells).and(rest)
			});
		}
		if let [(_, first), (_, second)] = groups.as_slice() {
			// where one implies the other, only the greater one needs the test
			let least = if second.implies(first) { Some(1) } else { first.implies(second).then_some(0) };
			if let Some(least) = least {
				let (cells, greatest) = &groups[1 - least];
				let least = self.form(&groups[least].1, known)?;
				return Some(least.or(test(cells).and(self.form(greatest, known)?)));
			}
		}
		groups.iter().try_fold(Expression::Constant(false), |found, (cells, group)| {
			Some(found.or(test(cells).and(self.form(group, known)?)))
		})
	}

	/// The test of whether an axis is in some of its cells, but not in all.
	fn test(&self, axis: usize, cells: &[usize]) -> Expression {
		match &self.axes[axis].subject {
			AxisSubject::Value(class, edges) => {
				let ranges: Vec<Range<u64>> = cells.iter().map(|&cell| edges[cell]..edges[cell + 1]).collect();
				membership(*class, &ranges, edges[edges.len() - 1])
			}
			&AxisSubject::Comparison(operator, lhs, rhs) => {
				let (operator, lhs, rhs) = if cells == [1] { (operator, lhs, rhs) } else { complement(operator, lhs, rhs) };
				Expression::Comparison(operator, lhs, rhs)
			}
		}
	}
}

fn tests(expression: &Expression) -> usize {
	match expression {
		Expression::Constant(_) => 0,
		Expression::Value(_) | Expression::Test { .. } | Expression::Comparison(..) => 1,
		Expression::Logic(_, lhs, rhs) => tests(lhs) + tests(rhs),
	}
}

/// Whether a value below `end` is in `ranges`. The tests are of the signed order where that takes fewer,
/// or where they only tell negative values from the others.
fn membership(class: Class, ranges: &[Range<u64>], end: u64) -> Expression {
	let unsigned = Tests::new(ranges, end, false);
	let signed = (end == END).then(|| Tests::new(&by_sign(ranges), end, true));
	let chosen = match signed {
		Some(signed) if signed.cost < unsigned.cost || (signed.cost == unsigned.cost && signed.is_sign()) => signed,
		_ => unsigned,
	};
	let holds = chosen.are_inside;
	let tests = chosen.ranges.iter().map(|range| in_range(class, range, end, chosen.is_signed, holds));
	tests.fold(Expression::Constant(!holds), |found, test| if holds { found.or(test) } else { found.and(test) })
}

/// The places of values in the signed order, from the least negative one, or back.
fn by_sign(ranges: &[Range<u64>]) -> Vec<Range<u64>> {
	let sign = END / 2;
	let halves = |range: &Range<u64>| [range.start..range.end.min(sign), range.start.max(sign)..range.end];
	let moved = |half: Range<u64>| if half.start < sign { half.start + sign..half.end + sign } else { half.start - sign..half.end - sign };
	ranges.iter().flat_map(halves).filter(|half| !half.is_empty()).map(moved).collect()
}

/// The fewest range tests that tell a set of values from the rest, in one of the two orders.
struct Tests {
	/// The set, or the rest.
	ranges: Vec<Range<u64>>,
	are_inside: bool,
	cost: usize,
	is_signed: bool,
}

impl Tests {
	fn new(ranges: &[Range<u64>], end: u64, is_signed: bool) -> Self {
		let inside = joined(ranges);
		let outside = gaps(&inside, end);
		let cost = |ranges: &[Range<u64>]| -> usize { ranges.iter().map(|range| range_tests(range, end)).sum() };
		// of one test each, the one of a single value is a test of equality
		let rank = |ranges: &[Range<u64>]| (cost(ranges), !matches!(ranges, [range] if range.end - range.start == 1));
		let are_inside = rank(&inside) <= rank(&outside);
		let ranges = if are_inside { inside } else { outside };
		Self { cost: cost(&ranges), ranges, are_inside, is_signed }
	}

	fn is_sign(&self) -> bool {
		matches!(self.ranges.as_slice(), [range] if [range.start, range.end].contains(&(END / 2)) && self.cost == 1)
	}
}

/// The ranges, in order, where those that touch are one.
fn joined(ranges: &[Range<u64>]) -> Vec<Range<u64>> {
	let mut ordered = ranges.to_vec();
	ordered.sort_unstable_by_key(|range| range.start);
	let mut joined: Vec<Range<u64>> = Vec::new();
	for range in ordered {
		match joined.last_mut() {
			Some(last) if last.end == range.start => last.end = range.end,
			_ => joined.push(range),
		}
	}
	joined
}

/// The values below `end` in none of the ordered `ranges`.
fn gaps(ranges: &[Range<u64>], end: u64) -> Vec<Range<u64>> {
	let starts = core::iter::once(0).chain(ranges.iter().map(|range| range.end));
	let ends = ranges.iter().map(|range| range.start).chain(core::iter::once(end));
	starts.zip(ends).map(|(start, end)| start..end).filter(|range| !range.is_empty()).collect()
}

fn range_tests(range: &Range<u64>, end: u64) -> usize {
	let is_one = range.end - range.start == 1;
	if is_one { 1 } else { usize::from(range.start != 0) + usize::from(range.end != end) }
}

/// Whether a value below `end` is in one range, or is not. Two values are two tests of equality.
fn in_range(class: Class, range: &Range<u64>, end: u64, is_signed: bool, holds: bool) -> Expression {
	let constant = |place: u64| u32::try_from(if is_signed { (place + END / 2) % END } else { place }).unwrap();
	let combine = |lhs: Expression, rhs: Expression, is_and: bool| if is_and { lhs.and(rhs) } else { lhs.or(rhs) };
	if end == 2 && range_tests(range, end) == 1 && (range.start == 1) == holds {
		return Expression::Value(class);
	}
	if range.end - range.start <= EQUALITIES && range_tests(range, end) == usize::try_from(range.end - range.start).unwrap() {
		let operator = if holds { CompareOperator::Equal } else { CompareOperator::NotEqual };
		return range
			.clone()
			.map(|value| Expression::Test { operator, class, constant: constant(value), is_left: false })
			.fold(Expression::Constant(!holds), |found, test| combine(found, test, !holds));
	}
	// `value < bound` and its complement `bound <= value`: a match keeps the first of the two
	let below = |bound: u64, holds: bool| {
		let operator = if holds { CompareOperator::LessThan { is_signed } } else { CompareOperator::LessThanEqual { is_signed } };
		Expression::Test { operator, class, constant: constant(bound), is_left: !holds }
	};
	let least = if range.start == 0 { Expression::Constant(holds) } else { below(range.start, !holds) };
	let greatest = if range.end == end { Expression::Constant(holds) } else { below(range.end, holds) };
	combine(least, greatest, holds)
}

/// What a walk found of a match.
struct Left {
	/// Holding the match keeps its address its own.
	_matcher: Arc<Mutex<Match>>,
	/// The condition of a match on an integer.
	condition: Option<Class>,
	/// For each output, the condition and what each branch gives.
	sources: Vec<Vec<Class>>,
	outputs: Vec<Class>,
}

/// The conditions a walk has seen and the branches it is in.
struct Walk {
	classes: Classes,
	/// The condition of each match around the region on an integer, and the branch taken.
	taken: Vec<(Class, u32)>,
	/// The same for the matches on paths.
	paths_taken: Vec<(Class, u16)>,
	/// The values that conditions of the region are written with and that it is not given.
	missing: Vec<Class>,
	/// The matches that the walk has left.
	left: HashMap<*const Mutex<Match>, Rc<Left>>,
	/// Whether matches may move by what their conditions mean. Only regions whose nodes are in order can
	/// be copied, and `left` is of the graph as the walk found it, so none does after another change.
	moves_matches: bool,
}

impl Walk {
	/// The expression to write for a class, or `None` when it stays as it is.
	fn rewritten(&self, class: Class) -> Option<Expression> {
		if !self.classes.is_boolean(class) || self.classes.constant(class).is_some() {
			return None;
		}
		self.expression(class)
	}

	/// Whether a value of a region is computed just as the expression says. One passed into the region
	/// is when it is the same value.
	fn is_written(&mut self, expression: &Expression, link: Link, nodes: &[Node], outputs: &[Vec<Class>]) -> bool {
		let link = identity_source(nodes, link);
		let class = |link: Link| outputs[usize::try_from(link.0).unwrap()][usize::from(link.1)];
		match (expression, &nodes[usize::try_from(link.0).unwrap()]) {
			(_, Node::BranchArguments(_) | Node::RepeatArguments(_) | Node::FunctionArguments(_)) => {
				self.classes.of_expression(expression) == class(link)
			}
			(&Expression::Value(value), _) => value == class(link),
			(&Expression::Test { operator, class: tested, constant, is_left }, Node::IntegerCompareOperation(compare)) => {
				let (value, other) = if is_left { (compare.rhs, compare.lhs) } else { (compare.lhs, compare.rhs) };
				compare.operator == operator && class(value) == tested && self.classes.constant(class(other)) == Some(constant)
			}
			(&Expression::Comparison(operator, lhs, rhs), Node::IntegerCompareOperation(compare)) => {
				compare.operator == operator && class(compare.lhs) == lhs && class(compare.rhs) == rhs
			}
			(Expression::Logic(operator, lhs, rhs), Node::IntegerBinaryOperation(binary)) => {
				binary.operator == *operator
					&& self.is_written(lhs, binary.lhs, nodes, outputs)
					&& self.is_written(rhs, binary.rhs, nodes, outputs)
			}
			_ => false,
		}
	}

	fn expression(&self, class: Class) -> Option<Expression> {
		let mut subjects = Subjects::of(&self.classes, class);
		let own: Vec<Subject> = subjects.values.keys().copied().collect();
		let own_comparisons = subjects.comparisons.clone();
		let mut around = self.taken.clone();
		let mut relevant = Vec::new();
		loop {
			let (met, apart): (Vec<_>, Vec<_>) = around.into_iter().partition(|&(condition, value)| {
				let mut other = Subjects::default();
				other.collect_equal(&self.classes, condition, value);
				subjects.intersects(&other)
			});
			if met.is_empty() {
				break;
			}
			for &(condition, value) in &met {
				subjects.collect_equal(&self.classes, condition, value);
			}
			relevant.extend(met);
			around = apart;
		}
		if subjects.count() > VARIABLE_LIMIT {
			return None;
		}
		let diagrams = Diagrams::new(&self.classes, &subjects);
		let care = relevant.iter().fold(diagrams.domain.clone(), |care, &(condition, value)| care.and(&diagrams.equal(condition, value)));
		let other_values = diagrams.values.iter().filter(|(subject, _)| !own.contains(subject));
		let other_comparisons = diagrams.comparisons.iter().filter(|(comparison, _)| !own_comparisons.contains(comparison));
		let others: Vec<BddVariable> = other_values
			.flat_map(|(_, bounds)| bounds.iter().map(|&(_, variable)| variable))
			.chain(other_comparisons.map(|&(_, variable)| variable))
			.collect();
		let care = care.exists(&others);
		let holds = diagrams.truth(class);
		let mut known = Known::default();
		let function = diagrams.total(Function { on: care.and(&holds), off: care.and_not(&holds) }, &mut known);
		diagrams.form(&function, &mut known)
	}

	/// Rewrites a region, and gives the classes of its results.
	fn region(&mut self, nodes: &mut Vec<Node>, arguments: &[Class]) -> (Simplified, Vec<Class>) {
		let mut simplified = Simplified::default();
		let mut outputs: Vec<Vec<Class>> = nodes.iter().map(|_| Vec::new()).collect();
		let mut links: HashMap<Class, Link> = HashMap::new();
		let mut results_of_region = Vec::new();
		for id in order(nodes) {
			let class = |link: Link| outputs[usize::try_from(link.0).unwrap()][usize::from(link.1)];
			let node = &nodes[id];
			let results = match node {
				Node::Match(region) => {
					let (is_changed, sources) = self.branches(&mut region.lock(), class, &links);
					if is_changed {
						simplified.matches.push(Arc::clone(region));
					}
					let mut results = self.classes.region_outputs(node, &sources, class);
					for (result, sources) in results.iter_mut().zip(&sources) {
						let is_boolean = sources[1..].iter().all(|&source| self.classes.is_boolean(source));
						let truth = self.classes.chosen_truth(sources);
						*result = self.classes.decided(*result, truth, is_boolean, &links);
						let table = self.classes.chosen_table(sources);
						self.classes.note_table(*result, table, &links);
					}
					let matcher = region.lock();
					let condition = (!matcher.is_on_path).then(|| class(matcher.condition));
					let left = Left { _matcher: Arc::clone(region), condition, sources, outputs: results.clone() };
					self.left.insert(Arc::as_ptr(region), Rc::new(left));
					results
				}
				Node::Repeat(region) => {
					let (is_changed, sources, condition) = self.body(region, class);
					if is_changed {
						simplified.repeats.push(Arc::clone(region));
					}
					let mut results = self.classes.region_outputs(node, &sources, class);
					// The last round gives the output, whatever the loop began with.
					for (result, sources) in results.iter_mut().zip(&sources) {
						let given = sources[1];
						let truth = self.truth_after(given, condition);
						*result = self.classes.decided(*result, truth, self.classes.is_boolean(given), &links);
						let table = self.table_after(given, condition);
						self.classes.note_table(*result, table, &links);
					}
					results
				}
				Node::FunctionResults(_) | Node::BranchResults(_) | Node::RepeatResults(_) => {
					node.for_each_outer(|link| results_of_region.push(class(link)));
					Vec::new()
				}
				Node::FunctionArguments(_) | Node::BranchArguments(_) | Node::RepeatArguments(_) => arguments.to_vec(),
				Node::Identity(identity) => identity.sources.iter().map(|&source| class(source)).collect(),
				_ => self.classes.outputs(node, class),
			};
			for (port, &class) in (0..).zip(&results) {
				links.entry(class).or_insert(Link(u32::try_from(id).unwrap(), port));
			}
			outputs[id] = results;
		}
		if self.moves_matches
			&& let Some(moved) = self.move_match(nodes, &outputs)
		{
			simplified.matches.extend(moved.matches);
			simplified.changed = true;
			self.moves_matches = false;
			return (simplified, results_of_region);
		}
		simplified.changed = self.rewrite(nodes, &outputs, &links) || !simplified.matches.is_empty() || !simplified.repeats.is_empty();
		self.moves_matches &= !simplified.changed;
		(simplified, results_of_region)
	}

	/// Moves a match that an earlier one decides, and gives the matches that changed.
	fn move_match(&mut self, nodes: &mut Vec<Node>, outputs: &[Vec<Class>]) -> Option<Simplified> {
		(0..nodes.len()).find_map(|id| {
			let later = Later::of(nodes, id)?;
			let class = |link: &Link| Link(outputs[usize::try_from(link.0).unwrap()][usize::from(link.1)], 0);
			let inputs: Vec<Link> = later.inputs().iter().map(class).collect();
			let earlier = (0..u32::try_from(nodes.len()).unwrap()).filter(|&earlier| usize::try_from(earlier).unwrap() != id);
			earlier.into_iter().find_map(|earlier| {
				if !later.is_after(nodes, earlier) {
					return None;
				}
				let decisions = self.decisions(nodes, earlier, &later, &inputs)?;
				later.move_by(nodes, &decisions)
			})
		})
	}

	/// What the branches of the match `id` say of a later match, given the classes that its condition is
	/// computed from around it, if any branch decides it.
	fn decisions(&mut self, nodes: &[Node], id: u32, later: &Later, inputs: &[Link]) -> Option<Decisions> {
		let Node::Match(matcher) = &nodes[usize::try_from(id).unwrap()] else {
			return None;
		};
		let left = Rc::clone(self.left.get(&Arc::as_ptr(matcher))?);
		let mut is_decided = false;
		let branches = (0..)
			.zip(&matcher.lock().branches)
			.map(|(value, branch)| {
				let branch = branch.lock();
				let given = |&Link(class, port): &Link| {
					let output = left.outputs.iter().position(|&output| output == class);
					Link(output.map_or(class, |output| left.sources[output][usize::try_from(value).unwrap() + 1]), port)
				};
				let inputs: Vec<Link> = inputs.iter().map(given).collect();
				let condition = later.condition(&inputs, |node| Link(self.classes.of(&node, 0), 0)).0;
				self.taken.extend(left.condition.map(|condition| (condition, value)));
				let taken = self.decided(condition);
				let mut ids = 0..u32::try_from(branch.nodes.len()).unwrap();
				let nested = if taken.is_none() { ids.find_map(|id| self.decisions(&branch.nodes, id, later, &inputs)) } else { None };
				is_decided |= taken.is_some() || nested.is_some();
				let decision = match (taken, nested) {
					(_, Some(nested)) => Decision::Nested(nested),
					(Some(taken), None) => Decision::Taken(taken, self.known(later.arguments(&inputs))),
					(None, None) => Decision::Open([0, 1].map(|value| {
						self.taken.push((condition, value));
						let known = self.known(later.arguments(&inputs));
						self.taken.pop();
						known
					})),
				};
				if left.condition.is_some() {
					self.taken.pop();
				}
				decision
			})
			.collect();
		is_decided.then_some(Decisions { id, branches })
	}

	/// The number that each value is in the branches that the walk is in, if they decide it.
	fn known(&self, values: &[Link]) -> Numbers {
		let number = |&Link(class, _): &Link| {
			let Table { condition, numbers } = self.classes.table(class)?;
			let Some(condition) = condition else {
				return Some(numbers[0]);
			};
			self.decided(condition).map(|value| numbers[usize::from(value)])
		};
		values.iter().map(number).collect()
	}

	/// What a Boolean is in the branches that the walk is in, if they decide it.
	fn decided(&self, condition: Class) -> Option<bool> {
		if let Some(value) = self.classes.constant(condition) {
			return Some(value != 0);
		}
		if !self.classes.is_boolean(condition) {
			return None;
		}
		match self.expression(condition)? {
			Expression::Constant(value) => Some(value),
			_ => None,
		}
	}

	/// Whether a branch changed, and the classes that decide each output: the condition's and the
	/// branches' results. The branches are given the values of `links` that their conditions need.
	fn branches(&mut self, matcher: &mut Match, class: impl Fn(Link) -> Class, links: &HashMap<Class, Link>) -> (bool, Vec<Vec<Class>>) {
		let condition = class(matcher.condition);
		let mut arguments: Vec<Class> = matcher.arguments.iter().map(|&argument| class(argument)).collect();
		let (mut changed, mut sources) = (false, alloc::vec![Vec::from([condition]); matcher.result_count().into()]);
		let mut missing = mem::take(&mut self.missing);
		for (value, branch) in (0..).zip(&matcher.branches) {
			let mut branch = branch.lock();
			if matcher.is_on_path {
				self.paths_taken.push((condition, value));
			} else {
				self.taken.push((condition, value.into()));
			}
			let inner = loop {
				let (simplified, inner) = self.region(&mut branch.nodes, &arguments);
				if simplified.changed {
					identity::remove(&mut branch.nodes);
					changed = true;
				}
				let mut is_given = false;
				for class in mem::take(&mut self.missing) {
					match links.get(&class) {
						Some(&link) if !arguments.contains(&class) => {
							matcher.arguments.push(link);
							arguments.push(class);
							is_given = true;
						}
						Some(_) => {}
						None => missing.push(class),
					}
				}
				if !is_given {
					break inner;
				}
				branch.set_argument_count(u16::try_from(arguments.len()).unwrap());
				changed = true;
			};
			if matcher.is_on_path {
				self.paths_taken.pop();
			} else {
				self.taken.pop();
			}
			for (sources, inner) in sources.iter_mut().zip(inner) {
				sources.push(inner);
			}
		}
		for branch in &matcher.branches {
			branch.lock().set_argument_count(u16::try_from(arguments.len()).unwrap());
		}
		self.missing = missing;
		(changed, sources)
	}

	/// What a value of the last round of a loop is as a Boolean. The condition to go on did not hold in it.
	fn truth_after(&mut self, value: Class, condition: Class) -> Option<Truth> {
		if value == condition {
			return Some(Truth::Is(self.classes.of(&Node::I32(0), 0)));
		}
		let truth = self.classes.truth(value)?;
		let (Truth::Is(value), Some(Truth::Is(condition))) = (truth, self.classes.truth(condition)) else {
			return Some(truth);
		};
		self.taken.push((condition, 0));
		let expression = self.expression(value);
		self.taken.pop();
		Some(expression.map_or(truth, |expression| Truth::Is(self.classes.of_expression(&expression))))
	}

	/// The same for a value that is one of two numbers.
	fn table_after(&mut self, value: Class, condition: Class) -> Option<Table> {
		let Table { condition: chosen, numbers } = self.classes.table(value)?;
		let Truth::Is(chosen) = self.truth_after(chosen?, condition)? else {
			return None;
		};
		Some(Table { condition: Some(chosen), numbers })
	}

	/// Whether the body changed, the classes that decide each output, which are the initial value and the
	/// body's result, and the class of the condition to go on. An argument that every round passes on is the value the loop is given.
	fn body(&mut self, region: &Mutex<Repeat>, class: impl Fn(Link) -> Class) -> (bool, Vec<Vec<Class>>, Class) {
		let mut repeat = region.lock();
		let arguments: Vec<Class> = (0..)
			.zip(&repeat.arguments)
			.map(|(port, &argument)| {
				let next = identity_source(&repeat.nodes, repeat.results().sources[usize::from(port)]);
				if next == Link(Repeat::ARGUMENTS_ID, port) {
					class(argument)
				} else {
					self.classes.changing(class(argument))
				}
			})
			.collect();
		let missing = self.missing.len();
		let (Simplified { changed, .. }, mut results) = self.region(&mut repeat.nodes, &arguments);
		let condition = results.pop().expect("a loop has a condition");
		// A loop would have to carry them.
		self.missing.truncate(missing);
		if changed {
			identity::remove(&mut repeat.nodes);
		}
		let sources = repeat.arguments.iter().zip(results).map(|(&argument, result)| Vec::from([class(argument), result])).collect();
		(changed, sources, condition)
	}

	/// Whether a region has the values that an expression is of. Those that it does not are noted.
	fn is_available(&mut self, expression: &Expression, links: &HashMap<Class, Link>) -> bool {
		let count = self.missing.len();
		self.missing.extend(expression.subjects().into_iter().filter(|subject| !links.contains_key(subject)));
		self.missing.len() == count
	}

	/// The constant or the expression to use for a value of a region, or `None` when it stays.
	fn replacement(&mut self, link: Link, nodes: &[Node], outputs: &[Vec<Class>], links: &HashMap<Class, Link>) -> Option<Replacement> {
		let class = outputs[usize::try_from(link.0).unwrap()][usize::from(link.1)];
		match self.classes.get(class).definition {
			Definition::Constant(value) => {
				let node = &nodes[usize::try_from(link.0).unwrap()];
				let is_computed = matches!(node, Node::Match(_) | Node::Repeat(_)) || is_test(node);
				return is_computed.then_some(Replacement::Constant(value));
			}
			Definition::Path(_) => return None,
			_ => {}
		}
		if let Some(&(_, value)) = self.taken.iter().find(|&&(condition, _)| condition == class) {
			return Some(Replacement::Constant(value));
		}
		if let Some(&(_, path)) = self.paths_taken.iter().find(|&&(condition, _)| condition == class) {
			return Some(Replacement::Path(path));
		}
		if let Some(&table) = self.classes.tables.get(&class) {
			return self.chosen_number(table, link, nodes, outputs, links);
		}
		let expression = self.rewritten(class)?;
		let is_new = !self.is_written(&expression, link, nodes, outputs);
		(is_new && self.is_available(&expression, links)).then_some(Replacement::Expression(expression))
	}

	/// The choice to use for a value that is one of two numbers, or `None` when it stays. It is made by the
	/// one of the condition and its opposite that is not the negative one.
	fn chosen_number(&mut self, table: Table, link: Link, nodes: &[Node], outputs: &[Vec<Class>], links: &HashMap<Class, Link>) -> Option<Replacement> {
		let Table { condition, numbers } = table;
		if numbers[0] == numbers[1] {
			return Some(Replacement::Constant(numbers[0]));
		}
		let expression = self.expression(condition?)?;
		if let Expression::Constant(value) = expression {
			return Some(Replacement::Constant(numbers[usize::from(value)]));
		}
		let is_negative = expression.is_negative(&|class| self.classes.is_boolean(class));
		if !is_negative && self.is_choice_on(&expression, link, nodes, outputs) {
			return None;
		}
		if !self.is_available(&expression, links) {
			return None;
		}
		Some(if is_negative {
			Replacement::Choice(expression.complement(), [numbers[1], numbers[0]])
		} else {
			Replacement::Choice(expression, numbers)
		})
	}

	/// Whether a value that is one of two numbers is computed from the condition as it is written here,
	/// or passed into the region.
	fn is_choice_on(&mut self, condition: &Expression, link: Link, nodes: &[Node], outputs: &[Vec<Class>]) -> bool {
		let link = identity_source(nodes, link);
		if self.classes.constant(outputs[usize::try_from(link.0).unwrap()][usize::from(link.1)]).is_some() || self.is_written(condition, link, nodes, outputs) {
			return true;
		}
		match &nodes[usize::try_from(link.0).unwrap()] {
			Node::BranchArguments(_) | Node::RepeatArguments(_) | Node::FunctionArguments(_) => true,
			Node::IntegerBinaryOperation(operation) => {
				self.is_choice_on(condition, operation.lhs, nodes, outputs) && self.is_choice_on(condition, operation.rhs, nodes, outputs)
			}
			Node::Match(matcher) => {
				let matcher = matcher.lock();
				let is_constant = |branch: &Arc<Mutex<Branch>>| {
					let branch = branch.lock();
					constant_at(&branch.nodes, branch.results().sources[usize::from(link.1)]).is_some()
				};
				matcher.branches.iter().all(is_constant) && self.is_written(condition, matcher.condition, nodes, outputs)
			}
			_ => false,
		}
	}

	/// The condition of a match of two or of a loop's end that is on a path, as a Boolean.
	fn choice(&mut self, node: &Node, outputs: &[Vec<Class>], links: &HashMap<Class, Link>) -> Option<Expression> {
		let link = match node {
			Node::Match(matcher) => {
				let matcher = matcher.lock();
				(matcher.is_on_path && matcher.branches.len() == 2).then_some(matcher.condition)?
			}
			Node::RepeatResults(results) => results.condition,
			_ => return None,
		};
		let class = outputs[usize::try_from(link.0).unwrap()][usize::from(link.1)];
		if let (Definition::Path(Some(path)), Node::RepeatResults(_)) = (&self.classes.get(class).definition, node) {
			return Some(Expression::Constant(*path != 0));
		}
		let &Truth::Is(truth) = self.classes.truths.get(&class)? else {
			return None;
		};
		let expression = self.expression(truth)?;
		self.is_available(&expression, links).then_some(expression)
	}

	/// The condition for a match of two to be on when its branches are swapped, if the one that it is on
	/// is the negative of the two. A match on one comparison is turned by the control folder.
	fn turned(&mut self, node: &Node, outputs: &[Vec<Class>], links: &HashMap<Class, Link>) -> Option<Expression> {
		let Node::Match(matcher) = node else {
			return None;
		};
		let link = {
			let matcher = matcher.lock();
			(!matcher.is_on_path && matcher.branches.len() == 2).then_some(matcher.condition)?
		};
		let expression = self.rewritten(outputs[usize::try_from(link.0).unwrap()][usize::from(link.1)])?;
		let is_turned = matches!(expression, Expression::Logic(..)) && expression.is_negative(&|class| self.classes.is_boolean(class));
		(is_turned && self.is_available(&expression, links)).then(|| expression.complement())
	}

	/// Rewrites every use of a condition that is not a part of a greater one.
	fn rewrite(&mut self, nodes: &mut Vec<Node>, outputs: &[Vec<Class>], links: &HashMap<Class, Link>) -> bool {
		let mut replacements: HashMap<Link, Option<Replacement>> = HashMap::new();
		let is_part = |walk: &Self, id: usize| {
			let is_logic = |&class: &Class| matches!(walk.classes.get(class).definition, Definition::Logic(..));
			match nodes[id] {
				Node::Identity(_) => true,
				Node::IntegerBinaryOperation(_) => outputs[id].iter().all(is_logic),
				_ => false,
			}
		};
		let users: Vec<usize> = (0..nodes.len()).filter(|&id| !is_part(self, id)).collect();
		for &id in &users {
			nodes[id].for_each_outer(|link| {
				replacements.entry(link).or_insert_with(|| self.replacement(link, nodes, outputs, links));
			});
		}
		let choices: Vec<(usize, Expression)> = (0..nodes.len())
			.filter_map(|id| Some((id, self.choice(&nodes[id], outputs, links)?)))
			.collect();
		let turned: Vec<(usize, Expression)> = (0..nodes.len())
			.filter_map(|id| Some((id, self.turned(&nodes[id], outputs, links)?)))
			.collect();
		let mut added: Vec<Node> = Vec::new();
		let count = nodes.len();
		let mut add = |node: Node| {
			added.push(node);
			Link(u32::try_from(count + added.len() - 1).unwrap(), 0)
		};
		let written: HashMap<Link, Link> = replacements
			.iter()
			.filter_map(|(&link, replacement)| {
				let new = match replacement.as_ref()? {
					&Replacement::Constant(value) => add(Node::I32(value.cast_signed())),
					&Replacement::Path(path) => add(Node::Path(Some(path))),
					Replacement::Expression(expression) => expression.build(&|class| links[&class], &mut add),
					Replacement::Choice(expression, numbers) => {
						let condition = expression.build(&|class| links[&class], &mut add);
						add(Node::Match(choice_between(condition, *numbers)))
					}
				};
				Some((link, new))
			})
			.collect();
		for &id in &users {
			nodes[id].for_each_mut_outer(|link| *link = written.get(link).copied().unwrap_or(*link));
		}
		for (id, choice) in &choices {
			let condition = choice.build(&|class| links[&class], &mut add);
			match &mut nodes[*id] {
				Node::Match(matcher) => {
					let mut matcher = matcher.lock();
					matcher.condition = condition;
					matcher.is_on_path = false;
				}
				Node::RepeatResults(results) => results.condition = condition,
				_ => unreachable!("only these have a condition"),
			}
		}
		for (id, expression) in &turned {
			let Node::Match(matcher) = &nodes[*id] else { unreachable!("only a match has branches") };
			let mut matcher = matcher.lock();
			matcher.condition = expression.build(&|class| links[&class], &mut add);
			matcher.branches.swap(0, 1);
		}
		nodes.append(&mut added);
		let changed = !written.is_empty() || !choices.is_empty() || !turned.is_empty();
		if changed {
			remove_unused(nodes);
		}
		changed
	}
}

/// Puts a constant in place of each node that nothing live uses. A condition that a rewrite replaced
/// would otherwise stand for the new one when equal nodes are merged.
fn remove_unused(nodes: &mut [Node]) {
	let live = live_nodes(nodes);
	for (node, is_live) in nodes.iter_mut().zip(live) {
		let is_boundary = matches!(node, Node::FunctionArguments(_) | Node::BranchArguments(_) | Node::RepeatArguments(_));
		if !is_live && !is_boundary {
			*node = Node::Null;
		}
	}
}

/// What to use in place of a value.
enum Replacement {
	Constant(u32),
	/// The arm that a match around the region took.
	Path(u16),
	Expression(Expression),
	/// The first number where the expression does not hold, and the second where it does.
	Choice(Expression, [u32; 2]),
}

fn choice_between(condition: Link, numbers: [u32; 2]) -> Arc<Mutex<Match>> {
	Match::create(Vec::new(), condition, |parent, count| {
		let branch = |number: u32| {
			Branch::create(Weak::clone(parent), count, |nodes, _| Vec::from([Node::add_i32_into(nodes, number.cast_signed())]))
		};
		numbers.map(branch).to_vec()
	})
}

/// Applies the rewrites to a function's region and to the regions nested in it, except its functions,
/// whose bodies run when they are called and not in the branch that makes them. Any other region is
/// left to the walk of its function, which sees every branch taken to it.
///
/// Where `moves_matches`, a match also moves into the branches of an earlier one that decide it.
pub fn simplify(region: &mut Region, moves_matches: bool) -> Simplified {
	if !matches!(region, Region::Function(_)) {
		return Simplified::default();
	}
	let mut walk = Walk {
		classes: Classes::default(),
		taken: Vec::new(),
		paths_taken: Vec::new(),
		missing: Vec::new(),
		left: HashMap::new(),
		moves_matches,
	};
	let arguments = walk.classes.arguments(u16::try_from(argument_count(region.nodes())).unwrap());
	walk.region(region.nodes_mut(), &arguments).0
}
