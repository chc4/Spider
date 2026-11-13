//! Known bits of 32-bit integers, and the rewrites they decide.
//!
//! The domain is Matthieu Lemerre's `(must0, must1)` pair (QEMU's z_mask / o_mask): a 0 in
//! `must0` means the bit has to be 0, a 1 in `must1` means it has to be 1, so every value it
//! stands for satisfies `must1 <= x <= must0` bitwise, the unknown bits are `must0 ^ must1`,
//! and a constant has `must0 == must1`. Join (the outputs of a match), meet, `&` and `|` work on
//! each field on its own with one operation. Addition, subtraction and multiplication use the
//! tristate-number rules (Vishwanathan et al., "Sound, Precise, and Fast Abstract Interpretation
//! with Tristate Numbers", arXiv 2105.05398; the Linux kernel's tnum_add / tnum_sub / tnum_mul),
//! on the value `must1` and the mask of unknown bits.
//!
//! Facts come from constants, narrow unsigned loads (their high bits are 0), comparisons (0 or
//! 1), the bit counts, the operations above, constant shifts, unsigned division and remainder by
//! a constant, and the outputs of a match (the join of what its branches return, each branch
//! seeing its arguments' facts). Anything else is unknown (loop values, calls, signed division).
//!
//! The rewrites: an integer operation whose result is fully known is that constant; `x & y` is
//! `x` when every bit `x` may have is known to be 1 in `y`; `x | y` is `x` when every bit `y` may
//! have is known to be 1 in `x`; `x ^ y` is `x` when `y` is known 0; a comparison the facts decide
//! is its result; a two-way match on `b == k` or `b != k` (k 0 or 1) of a value known to be 0 or 1
//! branches on b itself (the branches swapped for `b == 0`, `b != 1`). A region's pass applies
//! them to the branches of its matches and the bodies of its loops too, with the facts of their
//! arguments (a loop's carried values: a fixpoint from the seeds over what the body returns).

use alloc::sync::Arc;
use core::iter;

use hashbrown::HashMap;
use ir_graph::{
	Link, Node,
	operation::{
		Identity, LoadType,
		integer::{BinaryOperator, CompareOperation, CompareOperator, Type},
	},
	region::{Branch, Match, Repeat},
	tracer::identity_source,
};
use parking_lot::Mutex;

use crate::normalize::identity;

/// The known bits of a 32-bit value: `must0` has a 0 where the bit is known 0, `must1` a 1
/// where it is known 1.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Bits {
	/// The bits that may be 1.
	pub must0: u32,
	/// The bits that are 1.
	pub must1: u32,
}

/// The smallest `2^k - 1` at least `value`: the bits any value up to `value` may have.
const fn cover(value: u32) -> u32 {
	if value == 0 { 0 } else { u32::MAX >> value.leading_zeros() }
}

impl Bits {
	/// Nothing known.
	pub const TOP: Self = Self { must0: u32::MAX, must1: 0 };

	/// A constant.
	#[must_use]
	pub const fn constant(value: u32) -> Self {
		Self { must0: value, must1: value }
	}

	/// The unknown bits.
	#[must_use]
	pub const fn unknown(self) -> u32 {
		self.must0 ^ self.must1
	}

	/// The value, when every bit is known.
	#[must_use]
	pub const fn value(self) -> Option<u32> {
		if self.must0 == self.must1 { Some(self.must0) } else { None }
	}

	/// From a tristate number: the known value and the mask of unknown bits.
	const fn from_tnum(value: u32, mask: u32) -> Self {
		Self { must0: value | mask, must1: value & !mask }
	}

	/// What either may be (the join).
	#[must_use]
	pub const fn join(self, other: Self) -> Self {
		Self { must0: self.must0 | other.must0, must1: self.must1 & other.must1 }
	}

	/// The bits of `self & other` (each field on its own).
	#[must_use]
	pub const fn and(self, other: Self) -> Self {
		Self { must0: self.must0 & other.must0, must1: self.must1 & other.must1 }
	}

	/// The bits of `self | other` (each field on its own).
	#[must_use]
	pub const fn or(self, other: Self) -> Self {
		Self { must0: self.must0 | other.must0, must1: self.must1 | other.must1 }
	}

	/// The bits of `self ^ other`: known where both are.
	#[must_use]
	pub const fn xor(self, other: Self) -> Self {
		let unknown = self.unknown() | other.unknown();
		Self::from_tnum((self.must1 ^ other.must1) & !unknown, unknown)
	}

	/// The bits of the wrapping sum (tnum_add: the carries the unknown bits may cause are unknown).
	#[must_use]
	pub const fn add(self, other: Self) -> Self {
		let (av, am, bv, bm) = (self.must1, self.unknown(), other.must1, other.unknown());
		let sum_values = av.wrapping_add(bv);
		let sum_masks = am.wrapping_add(bm);
		let all = sum_values.wrapping_add(sum_masks);
		let carries = all ^ sum_values;
		let mask = carries | am | bm;
		Self::from_tnum(sum_values & !mask, mask)
	}

	/// The bits of the wrapping difference (tnum_sub).
	#[must_use]
	pub const fn sub(self, other: Self) -> Self {
		let (av, am, bv, bm) = (self.must1, self.unknown(), other.must1, other.unknown());
		let difference = av.wrapping_sub(bv);
		let alpha = difference.wrapping_add(am);
		let beta = difference.wrapping_sub(bm);
		let mask = (alpha ^ beta) | am | bm;
		Self::from_tnum(difference & !mask, mask)
	}

	/// The bits of the wrapping product (tnum_mul: shift-and-add of the partial products).
	#[must_use]
	pub const fn mul(self, other: Self) -> Self {
		// tnum_mul: the known product, plus each partial product's unknown part
		let (mut av, mut am, mut bv, mut bm) = (self.must1, self.unknown(), other.must1, other.unknown());
		let product = self.must1.wrapping_mul(other.must1);
		let mut unknown = Self::constant(0);
		while av != 0 || am != 0 {
			if av & 1 != 0 {
				unknown = unknown.add(Self::from_tnum(0, bm));
			} else if am & 1 != 0 {
				unknown = unknown.add(Self::from_tnum(0, bv | bm));
			}
			av >>= 1;
			am >>= 1;
			bv <<= 1;
			bm <<= 1;
		}
		Self::constant(product).add(unknown)
	}

	/// The bits of `self << amount` (the bits shifted in are 0).
	#[must_use]
	pub const fn shift_left(self, amount: u32) -> Self {
		Self { must0: self.must0 << amount, must1: self.must1 << amount }
	}

	/// The bits of `self >> amount`, logical or arithmetic.
	#[must_use]
	pub const fn shift_right(self, amount: u32, is_signed: bool) -> Self {
		if is_signed {
			// the sign bit's knowledge is copied in
			Self {
				must0: ((self.must0 as i32) >> amount) as u32,
				must1: ((self.must1 as i32) >> amount) as u32,
			}
		} else {
			Self { must0: self.must0 >> amount, must1: self.must1 >> amount }
		}
	}
}

fn index(link: Link) -> usize {
	usize::try_from(link.0).unwrap()
}

/// Known bits of a region's values, given its arguments' (a match's arguments seen from inside
/// one of its branches; unknown for a loop body or a function).
/// The known bits of a region's values, from the bits of its arguments (computed on demand).
pub struct Facts<'a> {
	nodes: &'a [Node],
	arguments: &'a [Bits],
	memo: HashMap<Link, Bits>,
	/// per match or loop node: the bits its inner regions' arguments have (a match's arguments,
	/// a loop's carried fixpoint) and those of its outputs, every port computed at once (one port
	/// at a time recomputed the inner regions per port and per level: exponential in the nesting)
	regions: HashMap<u32, (Vec<Bits>, Vec<Bits>)>,
}

impl<'a> Facts<'a> {
	/// The facts of `nodes`, a region whose arguments have the bits `arguments` (missing ones
	/// unknown).
	#[must_use]
	pub fn new(nodes: &'a [Node], arguments: &'a [Bits]) -> Self {
		Self { nodes, arguments, memo: HashMap::new(), regions: HashMap::new() }
	}

	/// The bits of the inner regions' arguments for the node at `id`: a match's arguments
	/// (each branch's), a loop's carried values (the fixpoint); None for other nodes.
	pub fn nested_arguments(&mut self, id: usize) -> Option<Vec<Bits>> {
		self.region(id).map(|(arguments, _)| arguments.clone())
	}

	/// A match's or a loop's (inner arguments, outputs), computed once.
	fn region(&mut self, id: usize) -> Option<&(Vec<Bits>, Vec<Bits>)> {
		let key = u32::try_from(id).unwrap();
		if !self.regions.contains_key(&key) {
			let entry = match &self.nodes[id] {
				Node::Match(matcher) => {
					let matcher = matcher.lock();
					let arguments: Vec<Bits> = matcher.arguments.iter().map(|&argument| self.of(argument)).collect();
					let mut outputs: Option<Vec<Bits>> = None;
					for branch in &matcher.branches {
						let branch = branch.lock();
						let sources = branch.results().sources.clone();
						let mut facts = Facts::new(&branch.nodes, &arguments);
						let bits: Vec<Bits> = sources.iter().map(|&source| facts.of(source)).collect();
						outputs = Some(match outputs {
							None => bits,
							Some(previous) => previous.iter().zip(&bits).map(|(a, b)| a.join(*b)).collect(),
						});
					}
					(arguments, outputs.unwrap_or_default())
				}
				Node::Repeat(repeat) => {
					let repeat = repeat.lock();
					let seeds: Vec<Bits> = repeat.arguments.iter().map(|&argument| self.of(argument)).collect();
					carried(&repeat, seeds)
				}
				_ => return None,
			};
			self.regions.insert(key, entry);
		}
		self.regions.get(&key)
	}

	/// The bits of the value at `link`.
	pub fn of(&mut self, link: Link) -> Bits {
		if let Some(&bits) = self.memo.get(&link) {
			return bits;
		}
		// a cycle cannot occur within a region (it is acyclic); the memo only saves work
		let bits = self.compute(link);
		self.memo.insert(link, bits);
		bits
	}

	fn compute(&mut self, link: Link) -> Bits {
		match &self.nodes[index(link)] {
			&Node::I32(value) => Bits::constant(value.cast_unsigned()),
			Node::Identity(identity) => self.of(identity.sources[usize::from(link.1)]),
			Node::BranchArguments(_) if link.0 == Branch::ARGUMENTS_ID => {
				self.arguments.get(usize::from(link.1)).copied().unwrap_or(Bits::TOP)
			}
			Node::RepeatArguments(_) if link.0 == Repeat::ARGUMENTS_ID => {
				self.arguments.get(usize::from(link.1)).copied().unwrap_or(Bits::TOP)
			}
			Node::Repeat(_) | Node::Match(_) => {
				self.region(index(link)).and_then(|(_, outputs)| outputs.get(usize::from(link.1)).copied()).unwrap_or(Bits::TOP)
			}
			Node::MemoryLoad(load) if link.1 == 0 => match load.kind {
				LoadType::I32_U8 => Bits { must0: 0xff, must1: 0 },
				LoadType::I32_U16 => Bits { must0: 0xffff, must1: 0 },
				_ => Bits::TOP,
			},
			Node::IntegerCompareOperation(_) => Bits { must0: 1, must1: 0 },
			Node::IntegerUnaryOperation(operation) if operation.kind == Type::I32 => Bits { must0: cover(32), must1: 0 },
			Node::IntegerBinaryOperation(operation) if operation.kind == Type::I32 => {
				let (lhs, rhs) = (self.of(operation.lhs), self.of(operation.rhs));
				binary(operation.operator, lhs, rhs)
			}
			_ => Bits::TOP,
		}
	}
}

/// A comparison of a 0/1 value b with 0 or 1 that tests b: b, and whether it is b's complement
/// (`b == 1`, `b != 0` are b; `b == 0`, `b != 1` its complement).
fn boolean_test(compare: &CompareOperation, lhs: Bits, rhs: Bits) -> Option<(Link, bool)> {
	if compare.kind != Type::I32 {
		return None;
	}
	let equal = match compare.operator {
		CompareOperator::Equal => true,
		CompareOperator::NotEqual => false,
		_ => return None,
	};
	let (value, bits, k) = match (lhs.value(), rhs.value()) {
		(None, Some(k)) => (compare.lhs, lhs, k),
		(Some(k), None) => (compare.rhs, rhs, k),
		_ => return None,
	};
	(k <= 1 && bits.must0 & !1 == 0).then_some((value, equal == (k == 0)))
}

/// A loop's carried values and its results: a fixpoint from the seeds, each round joining what
/// the body returns (must0 only grows and must1 only shrinks, so it ends within 64 rounds).
fn carried(repeat: &Repeat, seeds: Vec<Bits>) -> (Vec<Bits>, Vec<Bits>) {
	let mut carries = seeds;
	loop {
		let sources = repeat.results().sources.clone();
		let mut facts = Facts::new(&repeat.nodes, &carries);
		let results: Vec<Bits> = sources.iter().map(|&source| facts.of(source)).collect();
		let next: Vec<Bits> = carries.iter().zip(&results).map(|(carry, result)| carry.join(*result)).collect();
		if next == carries {
			return (carries, results);
		}
		carries = next;
	}
}

/// The known bits of a 32-bit binary operation's result.
fn binary(operator: BinaryOperator, lhs: Bits, rhs: Bits) -> Bits {
	let amount = rhs.value().map(|amount| amount & 31);
	match operator {
		BinaryOperator::And => lhs.and(rhs),
		BinaryOperator::Or => lhs.or(rhs),
		BinaryOperator::ExclusiveOr => lhs.xor(rhs),
		BinaryOperator::Add => lhs.add(rhs),
		BinaryOperator::Subtract => lhs.sub(rhs),
		BinaryOperator::Multiply => lhs.mul(rhs),
		BinaryOperator::ShiftLeft => amount.map_or(Bits::TOP, |amount| lhs.shift_left(amount)),
		BinaryOperator::ShiftRight { is_signed } => amount.map_or(Bits::TOP, |amount| lhs.shift_right(amount, is_signed)),
		BinaryOperator::Divide { is_signed: false } => match (lhs.value(), rhs.value()) {
			(Some(a), Some(b)) if b != 0 => Bits::constant(a / b),
			(_, Some(b)) if b != 0 => Bits { must0: cover(lhs.must0 / b), must1: 0 },
			_ => Bits::TOP,
		},
		BinaryOperator::Remainder { is_signed: false } => match (lhs.value(), rhs.value()) {
			(Some(a), Some(b)) if b != 0 => Bits::constant(a % b),
			// a power of two keeps the low bits as they are
			(_, Some(b)) if b.is_power_of_two() => lhs.and(Bits::constant(b - 1)),
			(_, Some(b)) if b != 0 => Bits { must0: cover(lhs.must0.min(b - 1)), must1: 0 },
			_ => Bits::TOP,
		},
		_ => Bits::TOP,
	}
}

/// What a comparison's operands decide: Some(result) when every value they may have gives it.
fn decided(operator: CompareOperator, lhs: Bits, rhs: Bits) -> Option<bool> {
	match operator {
		// a bit known on both sides and different: never equal
		CompareOperator::Equal | CompareOperator::NotEqual => {
			let differs = (lhs.must1 & !rhs.must0) | (rhs.must1 & !lhs.must0);
			let equal = if differs != 0 {
				Some(false)
			} else {
				lhs.value().zip(rhs.value()).map(|(a, b)| a == b)
			}?;
			Some(if operator == CompareOperator::Equal { equal } else { !equal })
		}
		// unsigned: the range of a value is [must1, must0]
		CompareOperator::LessThan { is_signed: false } => {
			if lhs.must0 < rhs.must1 {
				Some(true)
			} else if lhs.must1 >= rhs.must0 {
				Some(false)
			} else {
				None
			}
		}
		CompareOperator::LessThanEqual { is_signed: false } => {
			if lhs.must0 <= rhs.must1 {
				Some(true)
			} else if lhs.must1 > rhs.must0 {
				Some(false)
			} else {
				None
			}
		}
		_ => None,
	}
}

/// What one known-bits pass changed.
#[must_use = "propagate whether this pass changed the graph"]
pub struct Simplified {
	/// Whether anything changed, in the region or in a region nested in it.
	pub changed: bool,
	/// The region's matches whose branches changed.
	pub matches: Vec<Arc<Mutex<Match>>>,
	/// The region's loops whose bodies changed.
	pub repeats: Vec<Arc<Mutex<Repeat>>>,
}

/// Applies the known-bits rewrites to a region and to the regions nested in it, which see their
/// arguments' facts.
///
/// A nested region is optimized before the region around it, so the rewrites made in it here
/// can leave work for its own passes: the regions it reports must be optimized again.
pub fn simplify(nodes: &mut Vec<Node>) -> Simplified {
	simplify_with(nodes, &[])
}

/// Replaces every use of a region argument whose bits are all known with that constant, so the
/// region's passes see it as one (a constant passed into a match is the constant written in its
/// branch). Whether any use changed.
fn constant_arguments(nodes: &mut Vec<Node>, arguments: &[Bits]) -> bool {
	let mut changed = false;
	for (port, bits) in arguments.iter().enumerate() {
		let Some(value) = bits.value() else { continue };
		// a branch's arguments and a loop's are both node 0
		let argument = Link(Branch::ARGUMENTS_ID, u16::try_from(port).unwrap());
		let mut used = false;
		for node in nodes.iter() {
			node.for_each_outer(|link| used |= link == argument);
		}
		if !used {
			continue;
		}
		let constant = Node::add_i32_into(nodes, value.cast_signed());
		for node in nodes.iter_mut() {
			node.for_each_mut_outer(|link| {
				if *link == argument {
					*link = constant;
				}
			});
		}
		changed = true;
	}
	changed
}

fn simplify_with(nodes: &mut Vec<Node>, arguments: &[Bits]) -> Simplified {
	let arguments_replaced = constant_arguments(nodes, arguments);
	let mut rewrites: Vec<(usize, Rewrite)> = Vec::new();
	let mut nested: Vec<(usize, Vec<Bits>)> = Vec::new();
	// two-way matches on `b == k` / `b != k` (k 0 or 1) of a 0/1 value b: the new condition b, and
	// whether the branches swap
	let mut conditions: Vec<(usize, Link, bool)> = Vec::new();
	{
		let mut facts = Facts::new(nodes, arguments);
		for id in 0..nodes.len() {
			let here = Link(u32::try_from(id).unwrap(), 0);
			match &nodes[id] {
				Node::IntegerBinaryOperation(operation) if operation.kind == Type::I32 => {
					let result = facts.of(here);
					if let Some(value) = result.value() {
						rewrites.push((id, Rewrite::Constant(value)));
						continue;
					}
					let (lhs, rhs) = (facts.of(operation.lhs), facts.of(operation.rhs));
					let keep = match operation.operator {
						// x & y is x when y has a 1 wherever x may
						BinaryOperator::And if lhs.must0 & !rhs.must1 == 0 => Some(operation.lhs),
						BinaryOperator::And if rhs.must0 & !lhs.must1 == 0 => Some(operation.rhs),
						// x | y is x when x has a 1 wherever y may
						BinaryOperator::Or if rhs.must0 & !lhs.must1 == 0 => Some(operation.lhs),
						BinaryOperator::Or if lhs.must0 & !rhs.must1 == 0 => Some(operation.rhs),
						BinaryOperator::ExclusiveOr if rhs.must0 == 0 => Some(operation.lhs),
						BinaryOperator::ExclusiveOr if lhs.must0 == 0 => Some(operation.rhs),
						_ => None,
					};
					if let Some(kept) = keep {
						rewrites.push((id, Rewrite::Source(kept)));
					}
				}
				Node::IntegerCompareOperation(operation) if operation.kind == Type::I32 => {
					let (lhs, rhs) = (facts.of(operation.lhs), facts.of(operation.rhs));
					if let Some(result) = decided(operation.operator, lhs, rhs) {
						rewrites.push((id, Rewrite::Constant(u32::from(result))));
					} else if let Some((value, false)) = boolean_test(operation, lhs, rhs) {
						// b == 1 and b != 0 of a 0/1 value are b
						rewrites.push((id, Rewrite::Source(value)));
					}
				}
				Node::Match(matcher) => {
					let matcher = matcher.lock();
					let arguments: Vec<Bits> = matcher.arguments.iter().map(|&argument| facts.of(argument)).collect();
					if matcher.branches.len() == 2 {
						let source = identity_source(nodes, matcher.condition);
						if let Node::IntegerCompareOperation(compare) = &nodes[index(source)] {
							let (lhs, rhs) = (facts.of(compare.lhs), facts.of(compare.rhs));
							if let Some((value, swap)) = boolean_test(compare, lhs, rhs) {
								conditions.push((id, value, swap));
							}
						}
					}
					if arguments.iter().any(|bits| *bits != Bits::TOP) {
						nested.push((id, arguments));
					}
				}
				Node::Repeat(_) => {
					let carries = facts.nested_arguments(id).unwrap_or_default();
					if carries.iter().any(|bits| *bits != Bits::TOP) {
						nested.push((id, carries));
					}
				}
				_ => {}
			}
		}
	}
	let mut changed = arguments_replaced;
	for (id, rewrite) in rewrites {
		// already in the form the rewrite gives (a constant whose node is that constant)
		let source = match rewrite {
			Rewrite::Constant(value) => Node::add_i32_into(nodes, value.cast_signed()),
			Rewrite::Source(link) => identity_source(nodes, link),
		};
		nodes[id] = Node::Identity(Identity { sources: iter::once(source).collect() });
		changed = true;
	}
	for &(id, condition, swap) in &conditions {
		let Node::Match(matcher) = &nodes[id] else { continue };
		let mut matcher = matcher.lock();
		matcher.condition = condition;
		if swap {
			matcher.branches.swap(0, 1);
		}
		changed = true;
	}
	let (mut matches, mut repeats) = (Vec::new(), Vec::new());
	for (id, arguments) in nested {
		match &nodes[id] {
			Node::Match(region) => {
				let mut changed_here = false;
				for branch in &region.lock().branches {
					let mut branch = branch.lock();
					if simplify_with(&mut branch.nodes, &arguments).changed {
						identity::remove(&mut branch.nodes);
						changed_here = true;
					}
				}
				if changed_here {
					matches.push(Arc::clone(region));
					changed = true;
				}
			}
			Node::Repeat(region) => {
				let mut repeat = region.lock();
				if simplify_with(&mut repeat.nodes, &arguments).changed {
					identity::remove(&mut repeat.nodes);
					drop(repeat);
					repeats.push(Arc::clone(region));
					changed = true;
				}
			}
			_ => {}
		}
	}
	Simplified { changed, matches, repeats }
}

enum Rewrite {
	Constant(u32),
	Source(Link),
}

#[cfg(test)]
mod tests {
	use super::{Bits, binary, decided};
	use ir_graph::operation::integer::{BinaryOperator, CompareOperator};

	/// every value the bits stand for (for small masks)
	fn values(bits: Bits) -> Vec<u32> {
		let unknown = bits.unknown();
		let positions: Vec<u32> = (0..32).filter(|bit| unknown >> bit & 1 != 0).collect();
		assert!(positions.len() <= 8, "test masks stay small");
		(0..1_u32 << positions.len())
			.map(|choice| {
				positions.iter().enumerate().fold(bits.must1, |acc, (k, bit)| if choice >> k & 1 != 0 { acc | 1 << bit } else { acc })
			})
			.collect()
	}

	fn contains(bits: Bits, value: u32) -> bool {
		value & !bits.must0 == 0 && value & bits.must1 == bits.must1
	}

	const SAMPLES: [Bits; 8] = [
		Bits { must0: 0xff, must1: 0 },
		Bits { must0: 0x0f, must1: 0x05 },
		Bits { must0: 0x13, must1: 0x01 },
		Bits { must0: 0x3c, must1: 0x0c },
		Bits { must0: 7, must1: 7 },
		Bits { must0: 0, must1: 0 },
		Bits { must0: 0x101, must1: 0x100 },
		Bits { must0: 0x0e, must1: 0x02 },
	];

	/// soundness: every concrete result of every pair of member values is in the abstract result
	fn sound(operator: BinaryOperator, concrete: fn(u32, u32) -> u32) {
		for a in SAMPLES {
			for b in SAMPLES {
				let result = binary(operator, a, b);
				for x in values(a) {
					for y in values(b) {
						let r = concrete(x, y);
						assert!(contains(result, r), "{operator:?} {a:?} {b:?}: {x} {y} -> {r} not in {result:?}");
					}
				}
			}
		}
	}

	#[test]
	fn sound_and_or_xor() {
		sound(BinaryOperator::And, |x, y| x & y);
		sound(BinaryOperator::Or, |x, y| x | y);
		sound(BinaryOperator::ExclusiveOr, |x, y| x ^ y);
	}

	#[test]
	fn sound_add_sub_mul() {
		sound(BinaryOperator::Add, u32::wrapping_add);
		sound(BinaryOperator::Subtract, u32::wrapping_sub);
		sound(BinaryOperator::Multiply, u32::wrapping_mul);
	}

	#[test]
	fn sound_unsigned_division() {
		for a in SAMPLES {
			for b in [3_u32, 4, 7, 16] {
				let (q, r) = (binary(BinaryOperator::Divide { is_signed: false }, a, Bits::constant(b)), binary(BinaryOperator::Remainder { is_signed: false }, a, Bits::constant(b)));
				for x in values(a) {
					assert!(contains(q, x / b) && contains(r, x % b), "{a:?} / {b}");
				}
			}
		}
	}

	#[test]
	fn sound_shifts() {
		for a in SAMPLES {
			for k in [0_u32, 1, 3, 9] {
				for x in values(a) {
					assert!(contains(binary(BinaryOperator::ShiftLeft, a, Bits::constant(k)), x << k));
					assert!(contains(binary(BinaryOperator::ShiftRight { is_signed: false }, a, Bits::constant(k)), x >> k));
					assert!(contains(binary(BinaryOperator::ShiftRight { is_signed: true }, a, Bits::constant(k)), ((x as i32) >> k) as u32));
				}
			}
		}
	}

	#[test]
	fn constants_fold() {
		assert_eq!(binary(BinaryOperator::Add, Bits::constant(5), Bits::constant(7)), Bits::constant(12));
		assert_eq!(binary(BinaryOperator::Multiply, Bits::constant(6), Bits::constant(7)), Bits::constant(42));
		assert_eq!(binary(BinaryOperator::Subtract, Bits::constant(3), Bits::constant(5)), Bits::constant(3_u32.wrapping_sub(5)));
	}

	#[test]
	fn a_sixteen_bit_mask_of_a_sixteen_bit_value_changes_nothing() {
		let loaded = Bits { must0: 0xffff, must1: 0 };
		let mask = Bits::constant(0xffff);
		assert_eq!(loaded.must0 & !mask.must1, 0);
		assert_eq!(binary(BinaryOperator::And, loaded, mask), loaded);
	}

	#[test]
	fn comparisons_decided_only_when_sound() {
		for a in SAMPLES {
			for b in SAMPLES {
				let cases: [(CompareOperator, fn(u32, u32) -> bool); 4] = [
					(CompareOperator::Equal, |x, y| x == y),
					(CompareOperator::NotEqual, |x, y| x != y),
					(CompareOperator::LessThan { is_signed: false }, |x, y| x < y),
					(CompareOperator::LessThanEqual { is_signed: false }, |x, y| x <= y),
				];
				for (operator, concrete) in cases {
					if let Some(result) = decided(operator, a, b) {
						for x in values(a) {
							for y in values(b) {
								assert_eq!(concrete(x, y), result, "{operator:?} {a:?} {b:?}: {x} {y}");
							}
						}
					}
				}
			}
		}
	}
}
