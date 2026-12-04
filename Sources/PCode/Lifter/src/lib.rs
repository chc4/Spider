//! Lifts functions of SLEIGH p-code into the IR.
//!
//! Every function has the same interface: it takes the interface registers as its parameters and
//! returns their values as its results, so a call passes and receives exactly those registers.
//! Memory is one imported linear memory, addressed by the machine's addresses.

extern crate alloc;

use alloc::sync::Arc;
use core::fmt;

use parking_lot::Mutex;

use control_flow_graph::ControlFlowGraph;
use control_flow_lifter::{
	Arity, EnvironmentPlan, ExportKind, ExportPlan, FunctionBodies, ImportKind, ImportPlan,
	LocalKind, ModuleLifter,
};
use ir_graph::region::Function as Region;

mod lower;

/// An address space of p-code.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Space {
	/// A constant: the offset is the value.
	Constant,
	/// The machine's registers.
	Register,
	/// SLEIGH's temporaries.
	Unique,
	/// The machine's memory.
	Memory,
}

/// A sized location in a space.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Varnode {
	/// The space of the location.
	pub space: Space,
	/// The offset of the location in its space.
	pub offset: u64,
	/// The size of the location in bytes.
	pub size: u8,
}

/// The function a call transfers to.
#[derive(Clone, Copy, Debug)]
pub enum Callee {
	/// The defined function of this index.
	Function(usize),
	/// The import of this index.
	Import(usize),
}

/// What an op computes. The inputs and output follow SLEIGH's p-code. A load or store takes no
/// space input because memory is one space. A call takes no inputs because it names its callee.
#[derive(Clone, Copy, Debug)]
#[expect(missing_docs, reason = "each variant is the p-code opcode of its name")]
pub enum Operation {
	Copy,
	Load,
	Store,
	Call(Callee),
	/// A call through the address the first input holds, to the import of this index. The import
	/// takes the address as a parameter after the interface registers.
	CallIndirect(usize),
	IntAdd,
	IntSub,
	IntMult,
	IntAnd,
	IntOr,
	IntXor,
	IntLeft,
	IntRight,
	IntSRight,
	IntEqual,
	IntNotEqual,
	IntLess,
	IntLessEqual,
	IntSLess,
	IntCarry,
	IntSCarry,
	IntSBorrow,
	IntZExt,
	IntSExt,
	IntNegate,
	Subpiece,
	BoolNegate,
	BoolAnd,
	BoolOr,
	BoolXor,
}

/// One p-code op.
#[derive(Clone, Debug)]
pub struct Op {
	/// What the op computes.
	pub operation: Operation,
	/// Where the result goes.
	pub output: Option<Varnode>,
	/// The operands.
	pub inputs: Vec<Varnode>,
}

/// Where a block goes once its ops have run. Blocks are named by their index in their function.
#[derive(Clone, Debug)]
pub enum Exit {
	/// The function returns.
	Return,
	/// Control cannot get past the block.
	Halt,
	/// Goes to the block of this index.
	Jump(usize),
	/// Branches on a boolean.
	Branch {
		/// The boolean.
		condition: Varnode,
		/// The block when it is true.
		taken: usize,
		/// The block when it is false.
		otherwise: usize,
	},
	/// Jumps through an address.
	Switch {
		/// The address. It holds the address of one of the cases.
		target: Varnode,
		/// Each address the target may hold, with the block it starts.
		cases: Vec<(u64, usize)>,
	},
}

/// A basic block.
#[derive(Clone, Debug)]
pub struct Block {
	/// The ops in the order they run.
	pub ops: Vec<Op>,
	/// Where the block goes next.
	pub exit: Exit,
}

/// A function defined in p-code. Its first block is its entry.
#[derive(Clone, Debug)]
pub struct Function {
	/// The name the module exports the function by.
	pub name: Arc<str>,
	/// The function's blocks.
	pub blocks: Vec<Block>,
}

/// A host entity's name.
#[derive(Clone, Debug)]
pub struct Import {
	/// The namespace the host names the entity in.
	pub namespace: Arc<str>,
	/// The entity's name in its namespace.
	pub identifier: Arc<str>,
}

/// Functions of p-code and what they take from their host.
#[derive(Clone, Debug)]
pub struct Module {
	/// The registers every function takes and returns, in order. Each is at most 4 bytes.
	pub interface: Vec<Varnode>,
	/// The functions the module defines.
	pub functions: Vec<Function>,
	/// The functions the host provides. Each has the interface of the defined functions.
	pub imports: Vec<Import>,
	/// The memory the host provides.
	pub memory: Import,
}

/// Why a function cannot be lifted.
#[derive(Debug)]
pub struct Error {
	/// The index of the function among the defined ones.
	pub function: usize,
	/// What about it cannot be lifted.
	pub reason: String,
}

impl fmt::Display for Error {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "function {}: {}", self.function, self.reason)
	}
}

impl core::error::Error for Error {}

/// A lifted module.
pub struct Lifted {
	/// The module's root function. Running it instantiates the module.
	pub root: Arc<Mutex<Region>>,
	/// The regions of the defined functions, by index.
	pub functions: Vec<Arc<Mutex<Region>>>,
}

struct Bodies {
	lowered: Vec<lower::Lowered>,
	interface: u16,
}

impl FunctionBodies for Bodies {
	fn count(&self) -> usize {
		self.lowered.len()
	}

	fn build(
		&mut self,
		index: usize,
		graph: &mut ControlFlowGraph,
		locals: &mut Vec<LocalKind>,
	) -> Arity {
		let lowered = &mut self.lowered[index];

		*graph = core::mem::take(&mut lowered.graph);
		*locals = core::mem::take(&mut lowered.locals);

		Arity {
			parameters: self.interface,
			results: self.interface,
		}
	}
}

impl Module {
	/// Lifts the module.
	///
	/// # Errors
	///
	/// A function has an op or exit that the lowering does not handle.
	pub fn lift(&self) -> Result<Lifted, Error> {
		let lowered = (0..self.functions.len())
			.map(|index| lower::lower(self, index))
			.collect::<Result<Vec<_>, _>>()?;
		let named = |import: &Import, kind| ImportPlan {
			namespace: Arc::clone(&import.namespace),
			identifier: Arc::clone(&import.identifier),
			kind,
		};
		let mut environment = EnvironmentPlan::new();

		environment.imports = self
			.imports
			.iter()
			.map(|import| named(import, ImportKind::Function))
			.chain(core::iter::once(named(&self.memory, ImportKind::Memory)))
			.collect();
		environment.exports = self
			.functions
			.iter()
			.zip(0..)
			.map(|(function, index)| ExportPlan {
				identifier: Arc::clone(&function.name),
				kind: ExportKind::Function,
				index: u32::try_from(self.imports.len()).unwrap() + index,
			})
			.collect();

		let mut bodies = Bodies {
			lowered,
			interface: u16::try_from(self.interface.len()).unwrap(),
		};
		let mut lifter = ModuleLifter::new();
		let root = lifter.run(&environment, &mut bodies);

		Ok(Lifted {
			root,
			functions: lifter.functions().to_vec(),
		})
	}
}
