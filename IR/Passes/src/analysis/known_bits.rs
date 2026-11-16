//! Known bits as a domain of the abstract interpreter. Its facts decide the known-bits rewrites of
//! `simplify::known_bits`.

use ir_graph::Node;

use super::interpret::{Domain, Lattice, Opaque, RegionFacts};
use crate::simplify::known_bits::{self, Bits};

impl Lattice for Bits {
	fn join(&self, other: &Self) -> Self {
		Bits::join(*self, *other)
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
