//! Known bits as a domain of the abstract interpreter. Its facts decide the known-bits rewrites of
//! `simplify::known_bits`.

use ir_graph::Node;

use super::interpret::{Domain, Lattice, Opaque, RegionFacts};
use crate::simplify::known_bits::{self, Bits};

/// The rounds of a fixpoint iteration that join before a value still changing becomes unknown.
const JOINED_ROUNDS: u32 = 2;

impl Lattice for Bits {
	fn join(&self, other: &Self) -> Self {
		Bits::join(*self, *other)
	}

	/// A value that still changes after the first rounds is unknown. Joining alone takes a round
	/// for each bit a loop counter loses, and an outer loop repeats those rounds in each of its own.
	fn widen(&self, next: &Self, round: u32) -> Self {
		let joined = Bits::join(*self, *next);
		if round < JOINED_ROUNDS || joined == *self { joined } else { Bits::TOP }
	}
}

/// The known bits of 32-bit integers, with no effect state.
#[derive(Clone, Copy, Debug, Default)]
pub struct KnownBits;

impl Domain for KnownBits {
	type Value = Bits;
	type State = ();
	type Summary = Opaque;

	fn top(&self) -> Bits {
		Bits::TOP
	}

	fn top_state(&self) {}

	fn transfer(&self, node: &Node, operands: &RegionFacts<Self>, (): &mut ()) -> Vec<Bits> {
		(0..node.result_count()).map(|port| known_bits::operation(node, port, |link| *operands.value(link))).collect()
	}
}

#[cfg(test)]
mod tests {
	use super::{Bits, JOINED_ROUNDS, Lattice};

	#[test]
	fn a_value_still_changing_after_the_joined_rounds_is_unknown() {
		let counter = Bits { must0: 1, must1: 0 };
		let next = Bits { must0: 3, must1: 0 };
		assert_eq!(counter.widen(&next, 0), next);
		assert_eq!(counter.widen(&next, JOINED_ROUNDS), Bits::TOP);
		let constant = Bits::constant(0x21a_a4b9);
		assert_eq!(constant.widen(&constant, JOINED_ROUNDS), constant);
	}
}
