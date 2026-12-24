//! The Policy trait separating allocator mechanism from target conventions.

use alloc::vec::Vec;

use ir_graph::{Link, Node};

/// What a node does to the target's memory classes and registers.
///
/// A memory class is a memory location the target keeps in a register of its own
/// (for a machine whose registers are memory cells): its contents are values
/// pinned to that register, a store copies a value into it and a load copies out
/// of it, so coalescing decides when a value lives in the location itself.
pub enum Effect {
	/// Nothing beyond its operands and results.
	None,
	/// Port 0 reads memory class `class`.
	Load(u32),
	/// Memory class `class` is overwritten, with the operand `value` when it is
	/// what the class then holds (a store of a value wider than the location gives
	/// `None`: the class holds a truncation of it, which is not that value).
	Store(u32, Option<Link>),
	/// Code the target cannot see runs here: it may read and then change the given
	/// memory classes (`all`: every class), and it overwrites the given registers.
	Clobber {
		/// Every memory class.
		all: bool,
		/// These memory classes (when not `all`).
		classes: Vec<u32>,
		/// Physical registers the node overwrites.
		registers: Vec<u32>,
	},
}

/// Target-specific allocation policy.
pub trait Policy {
	/// Returns the physical register kind masks, indexed by register id.
	fn registers(&self) -> &[u8];

	/// Returns the nonzero kind mask required by the given output port.
	fn kind(&self, node: &Node, port: u16) -> u8;

	/// Returns whether the target keeps the value that a match or a repeat gives at the
	/// given output port. One that it does not is neither copied from what the regions
	/// give nor read as a value, and [`Policy::kind`] gives it a kind that no other value has.
	fn keeps_output(&self, _node: &Node, _port: u16) -> bool {
		true
	}

	/// Returns whether the node's value should occupy a register.
	fn should_materialize(&self, node: &Node) -> bool;

	/// Returns the operand whose register the given output port would like to
	/// reuse, or `None`.
	fn reuse_hint(&self, node: &Node, port: u16) -> Option<Link>;

	/// Returns the operand the given output port is (a pass-through), or `None`. The
	/// port then shares the operand's value outright instead of a copy of it; a
	/// deferred operand leaves the port deferred.
	fn alias(&self, _node: &Node, _port: u16) -> Option<Link> {
		None
	}

	/// Returns the register of each memory class, indexed by class. These registers
	/// are never handed out: only a class's own contents (and the values coalesced
	/// with them) occupy one. They must lie beyond the physical file and any spill
	/// slot the function can need.
	fn memory_registers(&self) -> &[u32] {
		&[]
	}

	/// Returns the kind mask of a memory class's contents.
	fn memory_kind(&self) -> u8 {
		u8::MAX
	}

	/// Returns what the node does to memory classes and registers.
	fn effect(&self, _node: &Node) -> Effect {
		Effect::None
	}
}
