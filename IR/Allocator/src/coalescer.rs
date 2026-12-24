//! Pre-coloring copy coalescing: same-value unification, then aggressive
//! heaviest-first class merging gated on footprint disjointness.
//!
//! Interference is value-based (Boissinot et al.): a value fed by exactly one
//! source value holds that value, so the two share a class even though their
//! intervals overlap. Coalescing runs before any register is chosen (Bouchez,
//! Darte, Rastello), so merging is never blocked by register scarcity.

use alloc::vec::Vec;
use core::cmp::Reverse;

use crate::{classes::Classes, collector::Literal, policy::Policy, value};

const UNSET: u32 = u32::MAX - 1;
const CONFLICTED: u32 = u32::MAX;

// Spill slots, at or beyond the physical file, accept every kind.
fn accepts(registers: &[u8], register: u32, kind: u8) -> bool {
	registers
		.get(usize::try_from(register).unwrap())
		.is_none_or(|&mask| mask & kind == kind)
}

/// Coalesces copy edges into the class table before any register is chosen.
pub struct Coalescer {
	edges: Vec<(u32, u32)>,
	weighted: Vec<(u32, u32, u32)>,
}

impl Coalescer {
	/// Creates a new coalescer.
	#[must_use]
	pub const fn new() -> Self {
		Self {
			edges: Vec::new(),
			weighted: Vec::new(),
		}
	}

	/// Folds every coalescable copy edge into the class table.
	pub fn run(
		&mut self,
		policy: &dyn Policy,
		classes: &mut Classes,
		copies: &[(u32, u32)],
		phis: &[(u32, u32, Vec<u32>)],
		literals: &[(u32, Literal)],
	) {
		self.unify(classes, copies);

		// phis with the same incoming value on every edge are one value (a memory class's
		// carried contents and the loop value its store carries, say); each fold can let
		// more copies unify
		while Self::unify_phis(classes, copies, phis, literals) {
			while self.unify_pass(classes) {}
		}

		// one value in one register is one class, however its copies overlap (value-based
		// interference): a memory class's contents that every path leaves unchanged, say
		Self::unify_pinned_values(classes, copies, phis, literals);

		self.weigh(classes, copies);
		self.merge(policy, classes);
	}

	// A destination fed by one distinct class is a copy of that value and joins
	// it even where their intervals overlap. Same-class sources are self-moves,
	// not conflicts, and rotations feed carries from later values, so the pass
	// repeats until no class folds.
	fn unify(&mut self, classes: &mut Classes, copies: &[(u32, u32)]) {
		self.edges.clear();
		self.edges
			.extend(copies.iter().map(|&(from, to)| (to, from)));
		self.edges.sort_unstable();

		while self.unify_pass(classes) {}
	}

	fn unify_pass(&self, classes: &mut Classes) -> bool {
		let mut changed = false;
		let mut cursor = 0;

		while cursor < self.edges.len() {
			let destination = self.edges[cursor].0;
			let copy = classes.find(destination);
			let mut only = UNSET;

			while cursor < self.edges.len() && self.edges[cursor].0 == destination {
				let source = classes.find(self.edges[cursor].1);

				cursor += 1;

				if source == copy {
					continue;
				}

				if only == UNSET {
					only = source;
				} else if only != source {
					only = CONFLICTED;
				}
			}

			if only != UNSET && only != CONFLICTED {
				// a copy shares its source's register even where they overlap, but a
				// class has one register: two different pins never join, and a pinned
				// register holds this class only where no other class pinned there is
				let (left_pin, right_pin) = (classes.pin(only), classes.pin(copy));
				let pin = if left_pin == value::NONE { right_pin } else { left_pin };
				let pins_agree = left_pin == value::NONE || right_pin == value::NONE || left_pin == right_pin;

				if pins_agree && classes.pin_is_free(pin, only, copy) {
					classes.union(only, copy);
					changed = true;
				}
			}
		}

		changed
	}

	// Value numbers over copies and phis, independent of how values are coalesced: a
	// value fed by one copy is its source's number, a constant its literal's. Phis are
	// numbered optimistically (Alpern, Wegman, Zadeck): every phi of one merge point starts
	// in one class, which splits by the numbers of their incoming values until stable. A
	// split never rejoins, so this ends at the coarsest congruence, and it finds cyclic
	// equalities (a loop value and the memory class its store carries) that numbering
	// from distinct values cannot.
	//
	// A trivial phi, whose incoming values (but itself) all have one number, is that value
	// (a memory class's contents after a match none of whose arms rewrites it): it becomes a
	// single-source copy and the numbering is redone, until none is left. Each phi turns
	// into a copy at most once.
	pub(crate) fn value_numbers(
		count: usize,
		copies: &[(u32, u32)],
		phis: &[(u32, u32, Vec<u32>)],
		literals: &[(u32, Literal)],
	) -> Vec<u32> {
		let mut copies = copies.to_vec();
		let mut phis = phis.to_vec();

		loop {
			let number = Self::number_once(count, &copies, &phis, literals);
			let mut trivial = Vec::new();

			for (k, (phi, _, incoming)) in phis.iter().enumerate() {
				let own = number[usize::try_from(*phi).unwrap()];
				let mut others = incoming
					.iter()
					.filter(|&&value| value != *phi && number[usize::try_from(value).unwrap()] != own);

				if let Some(&first) = others.next() {
					let n = number[usize::try_from(first).unwrap()];

					// the rest are itself (a loop's back edge) or values numbered like it
					if others.all(|&value| number[usize::try_from(value).unwrap()] == n) {
						trivial.push((k, first));
					}
				}
			}

			if trivial.is_empty() {
				return number;
			}

			for &(k, first) in trivial.iter().rev() {
				let (phi, _, _) = phis.remove(k);

				copies.retain(|&(_, to)| to != phi);
				copies.push((first, phi));
			}
		}
	}

	fn number_once(
		count: usize,
		copies: &[(u32, u32)],
		phis: &[(u32, u32, Vec<u32>)],
		literals: &[(u32, Literal)],
	) -> Vec<u32> {
		let mut number: Vec<u32> = (0..u32::try_from(count).unwrap()).collect();

		// one number per literal, whichever node or store wrote it
		let mut by_literal: Vec<(Literal, u32)> = literals.iter().map(|&(value, literal)| (literal, value)).collect();

		by_literal.sort_unstable();

		for group in by_literal.chunk_by(|left, right| left.0 == right.0) {
			let first = group[0].1;

			for &(_, value) in group {
				number[usize::try_from(value).unwrap()] = first;
			}
		}

		let mut is_phi = alloc::vec![false; count];

		for (phi, _, _) in phis {
			is_phi[usize::try_from(*phi).unwrap()] = true;
		}

		// copies with a single source (a phi's sources are its edges)
		let mut sources: Vec<(u32, u32)> = copies.iter().map(|&(from, to)| (to, from)).collect();

		sources.sort_unstable();
		sources.dedup();

		let single: Vec<(u32, u32)> = sources
			.chunk_by(|left, right| left.0 == right.0)
			.filter(|group| group.len() == 1 && !is_phi[usize::try_from(group[0].0).unwrap()])
			.map(|group| group[0])
			.collect();

		// the optimistic start: one class per merge point and arity
		let mut keyed: Vec<((u32, usize), u32)> = phis.iter().map(|(phi, point, incoming)| ((*point, incoming.len()), *phi)).collect();

		keyed.sort_unstable();

		for group in keyed.chunk_by(|left, right| left.0 == right.0) {
			let first = group[0].1;

			for &(_, phi) in group {
				number[usize::try_from(phi).unwrap()] = first;
			}
		}

		loop {
			// copies take their source's number (through chains, to a fixpoint)
			loop {
				let mut moved = false;

				for &(to, from) in &single {
					let n = number[usize::try_from(from).unwrap()];

					if number[usize::try_from(to).unwrap()] != n {
						number[usize::try_from(to).unwrap()] = n;
						moved = true;
					}
				}

				if !moved {
					break;
				}
			}

			// split each class of phis by their incoming numbers
			let mut keyed: Vec<((u32, u32, Vec<u32>), u32)> = phis
				.iter()
				.map(|(phi, point, incoming)| {
					let key = incoming.iter().map(|&value| number[usize::try_from(value).unwrap()]).collect();

					((number[usize::try_from(*phi).unwrap()], *point, key), *phi)
				})
				.collect();

			keyed.sort_unstable();

			let mut changed = false;

			for group in keyed.chunk_by(|left, right| left.0 == right.0) {
				let first = group.iter().map(|&(_, phi)| phi).min().unwrap();

				for &(_, phi) in group {
					if number[usize::try_from(phi).unwrap()] != first {
						number[usize::try_from(phi).unwrap()] = first;
						changed = true;
					}
				}
			}

			if !changed {
				return number;
			}
		}
	}

	fn unify_pinned_values(
		classes: &mut Classes,
		copies: &[(u32, u32)],
		phis: &[(u32, u32, Vec<u32>)],
		literals: &[(u32, Literal)],
	) {
		let number = Self::value_numbers(classes.len(), copies, phis, literals);
		let mut keyed: Vec<(u32, u32, u32)> = (0..u32::try_from(classes.len()).unwrap())
			.filter_map(|value| {
				let root = classes.find(value);
				let pin = classes.pin(root);

				(pin != value::NONE).then(|| (pin, number[usize::try_from(value).unwrap()], value))
			})
			.collect();

		keyed.sort_unstable();

		for group in keyed.chunk_by(|left, right| (left.0, left.1) == (right.0, right.1)) {
			let first = classes.find(group[0].2);

			for &(_, _, value) in &group[1..] {
				let other = classes.find(value);

				if other != first {
					classes.union(first, other);
				}
			}
		}

		// an unpinned value with a pinned class's number is that value too: it joins the
		// class where the register holds nothing else meanwhile (a constant seeding a loop
		// value the var already holds, say)
		let mut pinned: Vec<(u32, u32)> = keyed.iter().map(|&(_, n, value)| (n, classes.find(value))).collect();

		pinned.sort_unstable();
		pinned.dedup();

		for value in 0..u32::try_from(classes.len()).unwrap() {
			let root = classes.find(value);

			if classes.pin(root) != value::NONE {
				continue;
			}

			let n = number[usize::try_from(value).unwrap()];
			let start = pinned.partition_point(|&(m, _)| m < n);

			for &(_, target) in pinned[start..].iter().take_while(|&&(m, _)| m == n) {
				let target = classes.find(target);
				let root = classes.find(value);

				if classes.pin(root) == value::NONE && classes.pin_is_free(classes.pin(target), target, root) {
					classes.union(target, root);
					break;
				}
			}
		}
	}

	// Phis with one value number are one value (a memory class's carried contents and the
	// loop value its store carries, say): join their classes where the pins allow.
	fn unify_phis(
		classes: &mut Classes,
		copies: &[(u32, u32)],
		phis: &[(u32, u32, Vec<u32>)],
		literals: &[(u32, Literal)],
	) -> bool {
		let number = Self::value_numbers(classes.len(), copies, phis, literals);
		let mut keyed: Vec<(u32, u32)> = phis.iter().map(|(phi, _, _)| (number[usize::try_from(*phi).unwrap()], *phi)).collect();

		keyed.sort_unstable();

		let mut changed = false;

		for pair in keyed.windows(2) {
			let ((left_number, left), (right_number, right)) = (pair[0], pair[1]);

			if left_number != right_number {
				continue;
			}

			let (left, right) = (classes.find(left), classes.find(right));

			if left == right {
				continue;
			}

			let (left_pin, right_pin) = (classes.pin(left), classes.pin(right));
			let pins_agree = left_pin == value::NONE || right_pin == value::NONE || left_pin == right_pin;
			let pin = if left_pin == value::NONE { right_pin } else { left_pin };

			if pins_agree && classes.pin_is_free(pin, left, right) {
				let (into, from) = if right_pin == value::NONE { (left, right) } else { (right, left) };

				classes.union(into, from);
				changed = true;
			}
		}

		changed
	}

	fn weigh(&mut self, classes: &mut Classes, copies: &[(u32, u32)]) {
		self.edges.clear();

		for &(from, to) in copies {
			let first = classes.find(from);
			let second = classes.find(to);

			if first != second {
				self.edges.push((first.min(second), first.max(second)));
			}
		}

		self.edges.sort_unstable();

		self.weighted.clear();

		for &(left, right) in &self.edges {
			match self.weighted.last_mut() {
				Some(last) if last.0 == left && last.1 == right => last.2 += 1,
				_ => self.weighted.push((left, right, 1)),
			}
		}

		self.weighted.sort_by_key(|entry| Reverse(entry.2));
	}

	// Endpoints re-resolve at attempt time because classes merge as the pass
	// runs. A blocked edge never becomes mergeable later, since footprints,
	// pins, and kind unions only grow, so one pass is complete.
	fn merge(&self, policy: &dyn Policy, classes: &mut Classes) {
		for &(first, second, _) in &self.weighted {
			let left = classes.find(first);
			let right = classes.find(second);

			if left == right {
				continue;
			}

			let left_pin = classes.pin(left);
			let right_pin = classes.pin(right);

			if left_pin != value::NONE && right_pin != value::NONE && left_pin != right_pin {
				continue;
			}

			// The pinned side absorbs, so a parameter class stays rooted at its
			// own value id, which the sweeper pre-activates by index.
			let (into, from) = if right_pin == value::NONE {
				(left, right)
			} else {
				(right, left)
			};
			let pin = classes.pin(into);
			let kind = classes.kind(left) | classes.kind(right);
			let is_placeable = pin == value::NONE || accepts(policy.registers(), pin, kind);

			if is_placeable && classes.is_disjoint(left, right) && classes.pin_is_free(pin, left, right) {
				classes.union(into, from);
			}
		}
	}
}
