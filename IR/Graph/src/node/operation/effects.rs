//! What a function does to memories, for callers that cannot see its body.

use core::ops::Range;

/// The bytes that a call may reach in a memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Bytes {
	/// All of them but those in these ranges.
	AllBut(Vec<Range<i64>>),
	/// Those at addresses that the call is given.
	At(Vec<Pointer>),
}

/// An argument that is an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pointer {
	/// Which of the function's own arguments it is.
	pub argument: usize,
	/// How many bytes from there the function may reach.
	pub width: i64,
}

impl Bytes {
	/// None of the bytes.
	pub const NONE: Self = Self::At(Vec::new());
	/// Every byte.
	pub const ALL: Self = Self::AllBut(Vec::new());

	/// Whether these may include any of `bytes`. `address` gives an argument whose value is known.
	pub fn may_include(&self, bytes: &Range<i64>, address: impl Fn(usize) -> Option<i64>) -> bool {
		match self {
			Self::AllBut(kept) => !kept.iter().any(|kept| kept.start <= bytes.start && bytes.end <= kept.end),
			Self::At(pointers) => pointers.iter().any(|&Pointer { argument, width }| {
				address(argument).is_none_or(|start| start < bytes.end && bytes.start < start + width)
			}),
		}
	}
}

/// What a call may do to a memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reach {
	/// The memory, by its index in the module.
	pub memory: u16,
	/// What it may read.
	pub reads: Bytes,
	/// What it may write.
	pub writes: Bytes,
}
