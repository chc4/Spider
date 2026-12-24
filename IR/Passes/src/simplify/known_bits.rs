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
//! The facts are those of the abstract interpreter (`analysis::interpret`) with the known-bits
//! domain (`analysis::known_bits`). Its transfer of a node is [`operation`], which knows
//! constants, narrow unsigned loads (their high bits are 0), comparisons (0 or 1), the bit counts,
//! the operations above, constant shifts, and unsigned division and remainder by a constant. Every
//! other operation and every call is unknown. The interpreter joins what the branches of a match
//! return and takes a loop's carried values to a fixpoint.
//!
//! The rewrites: an integer operation whose result is fully known is that constant; `x & y` is
//! `x` when every bit `x` may have is known to be 1 in `y`; `x | y` is `x` when every bit `y` may
//! have is known to be 1 in `x`; `x ^ y` is `x` when `y` is known 0; a comparison the facts decide
//! is its result; a two-way match on `b == k` or `b != k` (k 0 or 1) of a value known to be 0 or 1
//! branches on b itself (the branches swapped for `b == 0`, `b != 1`). A region's pass applies
//! them to the branches of its matches and the bodies of its loops too, with the facts their
//! arguments have in the region.

use alloc::sync::Arc;
use core::iter;

use ir_graph::{
	Link, Node, Region,
	operation::{
		Identity, LoadType,
		integer::{BinaryOperator, CompareOperation, CompareOperator, Type},
	},
	region::{Branch, Match, Repeat},
	tracer::identity_source,
};
use parking_lot::Mutex;

use crate::{
	analysis::{
		interpret::{self, Interpretation, RegionFacts},
		known_bits::KnownBits,
	},
	normalize::identity,
};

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

/// The bits of output `port` of a node that is neither a region nor a pass-through, from the bits
/// `of` gives the values it uses.
pub fn operation(node: &Node, port: u16, mut of: impl FnMut(Link) -> Bits) -> Bits {
	match node {
		&Node::I32(value) => Bits::constant(value.cast_unsigned()),
		Node::MemoryLoad(load) if port == 0 => match load.kind {
			LoadType::I32_U8 => Bits { must0: 0xff, must1: 0 },
			LoadType::I32_U16 => Bits { must0: 0xffff, must1: 0 },
			_ => Bits::TOP,
		},
		Node::IntegerCompareOperation(compare) if compare.kind == Type::I32 => {
			decided(compare.operator, of(compare.lhs), of(compare.rhs))
				.map_or(Bits { must0: 1, must1: 0 }, |result| Bits::constant(u32::from(result)))
		}
		Node::IntegerCompareOperation(_) => Bits { must0: 1, must1: 0 },
		Node::IntegerUnaryOperation(operation) if operation.kind == Type::I32 => Bits { must0: cover(32), must1: 0 },
		Node::IntegerBinaryOperation(operation) if operation.kind == Type::I32 => {
			let (lhs, rhs) = (of(operation.lhs), of(operation.rhs));
			binary(operation.operator, lhs, rhs)
		}
		_ => Bits::TOP,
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

/// The known bits of a 32-bit binary operation's result.
pub(crate) fn binary(operator: BinaryOperator, lhs: Bits, rhs: Bits) -> Bits {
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
pub(crate) fn decided(operator: CompareOperator, lhs: Bits, rhs: Bits) -> Option<bool> {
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

/// What a pass that rewrites nested regions changed.
#[must_use = "propagate whether this pass changed the graph"]
#[derive(Default)]
pub struct Simplified {
	/// Whether anything changed, in the region or in a region nested in it.
	pub changed: bool,
	/// The region's matches whose branches changed.
	pub matches: Vec<Arc<Mutex<Match>>>,
	/// The region's loops whose bodies changed.
	pub repeats: Vec<Arc<Mutex<Repeat>>>,
}

impl Simplified {
	/// What a pass changed that rewrites the nodes of the region alone.
	pub const fn region(changed: bool) -> Self {
		Self { changed, matches: Vec::new(), repeats: Vec::new() }
	}
}

/// Applies the known-bits rewrites to a region and to the regions nested in it, which see their
/// arguments' facts.
///
/// A nested region is optimized before the region around it, so the rewrites made in it here
/// can leave work for its own passes: the regions it reports must be optimized again.
///
/// `folds_outputs` is whether a match's or loop's output whose bits are all known becomes that
/// constant, as a region's argument does.
pub fn simplify(region: &mut Region, folds_outputs: bool) -> Simplified {
	let unknown = vec![Bits::TOP; interpret::argument_count(region.nodes())];
	let interpretation = interpret::interpret_local(&KnownBits, region, &unknown, &());
	let facts = interpretation.region(region).expect("the region is interpreted");
	simplify_with(region.nodes_mut(), facts, &interpretation, folds_outputs)
}

/// The links of a region's arguments, and with `outputs` those of the outputs of its matches and
/// loops, whose bits are all known, each with its value.
fn known_ports(nodes: &[Node], facts: &RegionFacts<KnownBits>, outputs: bool) -> Vec<(Link, u32)> {
	// the arguments of every kind of region are node 0
	let arguments = (Branch::ARGUMENTS_ID, interpret::argument_count(nodes));
	let outputs = (0..).zip(nodes).filter(|_| outputs).filter_map(|(id, node)| match node {
		Node::Match(matcher) => Some((id, matcher.lock().result_count().into())),
		Node::Repeat(repeat) => Some((id, repeat.lock().result_count().into())),
		_ => None,
	});
	iter::once(arguments)
		.chain(outputs)
		.flat_map(|(id, count)| (0..count).map(move |port| Link(id, u16::try_from(port).unwrap())))
		.filter_map(|link| Some((link, facts.value(link).value()?)))
		.collect()
}

/// Replaces every use of the links in `known` with their constants, so the region's passes see them
/// as such (a constant passed into or out of a match is the constant written where it is used).
/// Whether any use changed.
fn constant_ports(nodes: &mut Vec<Node>, known: &[(Link, u32)]) -> bool {
	let mut changed = false;
	for &(port, value) in known {
		let mut used = false;
		for node in nodes.iter() {
			node.for_each_outer(|link| used |= link == port);
		}
		if !used {
			continue;
		}
		let constant = Node::add_i32_into(nodes, value.cast_signed());
		for node in nodes.iter_mut() {
			node.for_each_mut_outer(|link| {
				if *link == port {
					*link = constant;
				}
			});
		}
		changed = true;
	}
	changed
}

/// The rewrites of a region whose facts are `facts`, and of the regions nested in it, whose facts
/// are in `interpretation`. Every fact is read before the first rewrite, since a rewrite appends
/// nodes the facts do not cover.
fn simplify_with(nodes: &mut Vec<Node>, facts: &RegionFacts<KnownBits>, interpretation: &Interpretation<KnownBits>, folds_outputs: bool) -> Simplified {
	let known = known_ports(nodes, facts, folds_outputs);
	let mut rewrites: Vec<(usize, Rewrite)> = Vec::new();
	// the matches and loops whose regions see an argument with known bits
	let mut nested: Vec<usize> = Vec::new();
	// two-way matches on `b == k` / `b != k` (k 0 or 1) of a 0/1 value b: the new condition b, and
	// whether the branches swap
	let mut conditions: Vec<(usize, Link, bool)> = Vec::new();
	for id in 0..nodes.len() {
		let here = Link(u32::try_from(id).unwrap(), 0);
		match &nodes[id] {
			Node::IntegerBinaryOperation(operation) if operation.kind == Type::I32 => {
				if let Some(value) = facts.value(here).value() {
					rewrites.push((id, Rewrite::Constant(value)));
					continue;
				}
				let (lhs, rhs) = (*facts.value(operation.lhs), *facts.value(operation.rhs));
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
				let (lhs, rhs) = (*facts.value(operation.lhs), *facts.value(operation.rhs));
				if let Some(result) = decided(operation.operator, lhs, rhs) {
					rewrites.push((id, Rewrite::Constant(u32::from(result))));
				} else if let Some((value, false)) = boolean_test(operation, lhs, rhs) {
					// b == 1 and b != 0 of a 0/1 value are b
					rewrites.push((id, Rewrite::Source(value)));
				}
			}
			Node::Match(matcher) => {
				let matcher = matcher.lock();
				if matcher.branches.len() == 2 {
					let source = identity_source(nodes, matcher.condition);
					if let Node::IntegerCompareOperation(compare) = &nodes[index(source)] {
						let (lhs, rhs) = (*facts.value(compare.lhs), *facts.value(compare.rhs));
						if let Some((value, swap)) = boolean_test(compare, lhs, rhs) {
							conditions.push((id, value, swap));
						}
					}
				}
				if matcher.arguments.iter().any(|&argument| *facts.value(argument) != Bits::TOP) {
					nested.push(id);
				}
			}
			Node::Repeat(repeat) => {
				let body = interpretation.repeat(repeat).expect("a loop's body is interpreted");
				let carried = u16::try_from(repeat.lock().arguments.len()).unwrap();
				if (0..carried).any(|port| *body.value(Link(Repeat::ARGUMENTS_ID, port)) != Bits::TOP) {
					nested.push(id);
				}
			}
			_ => {}
		}
	}
	let mut changed = false;
	for (id, rewrite) in rewrites {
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
	// last, so that it also redirects the uses that the rewrites and conditions above made
	changed |= constant_ports(nodes, &known);
	let (mut matches, mut repeats) = (Vec::new(), Vec::new());
	for id in nested {
		match &nodes[id] {
			Node::Match(region) => {
				let mut changed_here = false;
				for branch in &region.lock().branches {
					let facts = interpretation.branch(branch).expect("a branch is interpreted");
					let mut branch = branch.lock();
					if simplify_with(&mut branch.nodes, facts, interpretation, folds_outputs).changed {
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
				let facts = interpretation.repeat(region).expect("a loop's body is interpreted");
				let mut repeat = region.lock();
				if simplify_with(&mut repeat.nodes, facts, interpretation, folds_outputs).changed {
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
	use super::{Bits, binary, decided, operation};
	use ir_graph::{
		Link, Node,
		operation::integer::{BinaryOperator, CompareOperation, CompareOperator, Type},
	};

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

	#[test]
	fn a_comparison_its_operands_decide_is_a_constant() {
		let compare = |operator| {
			Node::IntegerCompareOperation(CompareOperation { lhs: Link(0, 0), rhs: Link(1, 0), kind: Type::I32, operator })
		};
		let operands = |link: Link| if link.0 == 0 { Bits { must0: 0xff, must1: 1 } } else { Bits::constant(0) };
		assert_eq!(operation(&compare(CompareOperator::NotEqual), 0, operands), Bits::constant(1));
		assert_eq!(operation(&compare(CompareOperator::Equal), 0, operands), Bits::constant(0));
		let undecided = |link: Link| if link.0 == 0 { Bits { must0: 0xff, must1: 0 } } else { Bits::constant(0) };
		assert_eq!(operation(&compare(CompareOperator::NotEqual), 0, undecided), Bits { must0: 1, must1: 0 });
	}
}
