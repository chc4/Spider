//! Appends instructions and basic blocks to a control flow graph under construction.

#![expect(
	clippy::too_many_arguments,
	reason = "CFG instruction constructors mirror their struct fields"
)]
#![expect(
	missing_docs,
	reason = "each undocumented method appends the one instruction it names"
)]

use core::{iter, mem};

use list::resizable::Resizable;

use control_flow_graph::{
	BasicBlock, ControlFlowGraph,
	instruction::{
		Call, DataDrop, ElementsDrop, ExtendType, F32Constant, F64Constant, GlobalGet, GlobalSet,
		I32Constant, I64Constant, Instruction, IntegerBinaryOperation, IntegerCompareOperation,
		IntegerConvertToNumber, IntegerExtend, IntegerNarrow, IntegerTransmuteToNumber,
		IntegerUnaryOperation, IntegerWiden, LoadType, LocalBranch, LocalSet, Location, MemoryCopy,
		MemoryFill, MemoryGrow, MemoryInit, MemoryLoad, MemorySize, MemoryStore, Name,
		NumberBinaryOperation, NumberCompareOperation, NumberNarrow, NumberTransmuteToInteger,
		NumberTruncateToInteger, NumberUnaryOperation, NumberWiden, RefFunction, RefIsNull,
		RefNull, StoreType, TableCopy, TableFill, TableGet, TableGrow, TableInit, TableSet,
		TableSize, integer, number,
	},
};

/// The register the builder's compound instructions keep their intermediate values in.
pub const SCRATCH: u16 = Name::D as u16;

fn fill_predecessors(basic_blocks: &mut [BasicBlock]) {
	for predecessor_usize in 0..basic_blocks.len() {
		let predecessor = predecessor_usize.try_into().unwrap();
		let successors = mem::take(&mut basic_blocks[predecessor_usize].successors);

		for &successor in &successors {
			let successor_usize = usize::from(successor);

			basic_blocks[successor_usize].predecessors.push(predecessor);
		}

		basic_blocks[predecessor_usize].successors = successors;
	}
}

/// A graph under construction. Instructions append to the open block, which the next added basic
/// block closes.
pub struct CodeBuilder {
	instructions: Vec<Instruction>,
	basic_blocks: Vec<BasicBlock>,
}

impl CodeBuilder {
	/// A builder with no instructions or blocks.
	pub const fn new() -> Self {
		Self {
			instructions: Vec::new(),
			basic_blocks: Vec::new(),
		}
	}

	/// Drops every instruction and block.
	pub fn clear(&mut self) {
		self.instructions.clear();
		self.basic_blocks.clear();
	}

	/// Fills in the predecessors of the blocks built, then swaps the built blocks and
	/// instructions with those of `graph`.
	pub fn swap_contents(&mut self, graph: &mut ControlFlowGraph) {
		let ControlFlowGraph {
			instructions,
			basic_blocks,
		} = graph;

		fill_predecessors(&mut self.basic_blocks);

		mem::swap(&mut self.instructions, instructions);
		mem::swap(&mut self.basic_blocks, basic_blocks);
	}

	/// The identifier the next basic block takes.
	pub fn next_block(&self) -> u16 {
		self.basic_blocks.len().try_into().unwrap()
	}

	/// Closes the open block and returns its identifier. Each of its `successors` edges goes to
	/// the next block until [`Self::set_jump_destination`] moves it.
	pub fn add_basic_block(&mut self, successors: usize) -> u16 {
		let basic_blocks = self.basic_blocks.len().try_into().unwrap();
		let instructions = self.instructions.len().try_into().unwrap();
		let start = self.basic_blocks.last().map_or(0, |block| block.end);

		self.basic_blocks.push(BasicBlock {
			predecessors: Resizable::new(),
			successors: iter::repeat_n(basic_blocks + 1, successors).collect(),
			start,
			end: instructions,
		});

		basic_blocks
	}

	pub fn add_local_set(&mut self, destination: u16, source: u16) {
		let local_set = Instruction::LocalSet(LocalSet {
			destination,
			source,
		});

		self.instructions.push(local_set);
	}

	/// Copies the `count` registers starting at `source` to those starting at `destination`.
	/// The ranges may overlap.
	pub fn add_locals_set(&mut self, destination: u16, source: u16, count: u16) {
		if destination <= source {
			for offset in 0..count {
				self.add_local_set(destination + offset, source + offset);
			}
		} else {
			for offset in (0..count).rev() {
				self.add_local_set(destination + offset, source + offset);
			}
		}
	}

	/// Closes the open block with a branch to the successor `source` indexes.
	pub fn add_local_branch(&mut self, source: u16, successors: usize) -> u16 {
		let instruction = Instruction::LocalBranch(LocalBranch { source });

		self.instructions.push(instruction);

		self.add_basic_block(successors)
	}

	/// Runs the code `on_false` adds when `condition` is zero, and the code `on_true` adds
	/// otherwise.
	pub fn add_if<F, T>(&mut self, condition: u16, on_false: F, on_true: T)
	where
		F: FnOnce(&mut Self),
		T: FnOnce(&mut Self),
	{
		let condition_id = self.add_local_branch(condition, 2);

		on_false(self);

		let false_id = self.add_basic_block(1);

		on_true(self);

		let true_id = self.add_basic_block(1);

		self.set_jump_destination(condition_id, 0, condition_id + 1);
		self.set_jump_destination(condition_id, 1, false_id + 1);
		self.set_jump_destination(false_id, 0, true_id + 1);
	}

	/// Copies `on_true` to `destination` when `condition` is nonzero, and `on_false` otherwise.
	pub fn add_select(&mut self, destination: u16, condition: u16, on_false: u16, on_true: u16) {
		self.add_i32_compare_constant(SCRATCH, condition, 0, integer::CompareOperator::NotEqual);

		self.add_if(
			SCRATCH,
			|this| this.add_local_set(destination, on_false),
			|this| this.add_local_set(destination, on_true),
		);
	}

	pub fn add_i32_constant(&mut self, destination: u16, data: i32) {
		let instruction = Instruction::I32Constant(I32Constant { destination, data });

		self.instructions.push(instruction);
	}

	pub fn add_i64_constant(&mut self, destination: u16, data: i64) {
		let instruction = Instruction::I64Constant(I64Constant { destination, data });

		self.instructions.push(instruction);
	}

	pub fn add_f32_constant(&mut self, destination: u16, data: f32) {
		let instruction = Instruction::F32Constant(F32Constant { destination, data });

		self.instructions.push(instruction);
	}

	pub fn add_f64_constant(&mut self, destination: u16, data: f64) {
		let instruction = Instruction::F64Constant(F64Constant { destination, data });

		self.instructions.push(instruction);
	}

	/// Closes the open block with a trap. The block keeps one edge to the next block.
	pub fn add_unreachable(&mut self) -> u16 {
		self.instructions.push(Instruction::Unreachable);

		self.add_basic_block(1)
	}

	/// Closes the open block with a trap. The block has no successors.
	pub fn add_trap(&mut self) -> u16 {
		self.instructions.push(Instruction::Unreachable);

		self.add_basic_block(0)
	}

	pub fn add_call(
		&mut self,
		destinations: (u16, u16),
		sources: (u16, u16),
		function: u16,
		resources: u64,
	) {
		let instruction = Instruction::Call(Call {
			destinations,
			sources,
			function,
			resources,
			effects: None,
			takes_memories: false,
		});

		self.instructions.push(instruction);
	}

	pub fn add_ref_is_null(&mut self, destination: u16, source: u16) {
		let instruction = Instruction::RefIsNull(RefIsNull {
			destination,
			source,
		});

		self.instructions.push(instruction);
	}

	pub fn add_ref_null(&mut self, destination: u16) {
		let instruction = Instruction::RefNull(RefNull { destination });

		self.instructions.push(instruction);
	}

	pub fn add_ref_function(&mut self, destination: u16, function: u16) {
		let instruction = Instruction::RefFunction(RefFunction {
			destination,
			function,
		});

		self.instructions.push(instruction);
	}

	pub fn add_integer_unary_operation(
		&mut self,
		destination: u16,
		source: u16,
		kind: integer::Type,
		operator: integer::UnaryOperator,
	) {
		let instruction = Instruction::IntegerUnaryOperation(IntegerUnaryOperation {
			destination,
			source,
			kind,
			operator,
		});

		self.instructions.push(instruction);
	}

	pub fn add_integer_binary_operation(
		&mut self,
		destination: u16,
		lhs: u16,
		rhs: u16,
		kind: integer::Type,
		operator: integer::BinaryOperator,
	) {
		let instruction = Instruction::IntegerBinaryOperation(IntegerBinaryOperation {
			destination,
			lhs,
			rhs,
			kind,
			operator,
		});

		self.instructions.push(instruction);
	}

	pub fn add_integer_compare_operation(
		&mut self,
		destination: u16,
		lhs: u16,
		rhs: u16,
		kind: integer::Type,
		operator: integer::CompareOperator,
	) {
		let instruction = Instruction::IntegerCompareOperation(IntegerCompareOperation {
			destination,
			lhs,
			rhs,
			kind,
			operator,
		});

		self.instructions.push(instruction);
	}

	/// Compares `lhs` with the constant `rhs`.
	pub fn add_i32_compare_constant(
		&mut self,
		destination: u16,
		lhs: u16,
		rhs: i32,
		operator: integer::CompareOperator,
	) {
		self.add_i32_constant(SCRATCH, rhs);
		self.add_integer_compare_operation(destination, lhs, SCRATCH, integer::Type::I32, operator);
	}

	pub fn add_integer_narrow(&mut self, destination: u16, source: u16) {
		let instruction = Instruction::IntegerNarrow(IntegerNarrow {
			destination,
			source,
		});

		self.instructions.push(instruction);
	}

	pub fn add_integer_widen(&mut self, destination: u16, source: u16) {
		let instruction = Instruction::IntegerWiden(IntegerWiden {
			destination,
			source,
		});

		self.instructions.push(instruction);
	}

	pub fn add_integer_extend(&mut self, destination: u16, source: u16, kind: ExtendType) {
		let instruction = Instruction::IntegerExtend(IntegerExtend {
			destination,
			source,
			kind,
		});

		self.instructions.push(instruction);
	}

	pub fn add_integer_convert_to_number(
		&mut self,
		destination: u16,
		source: u16,
		is_signed: bool,
		to: number::Type,
		from: integer::Type,
	) {
		let instruction = Instruction::IntegerConvertToNumber(IntegerConvertToNumber {
			destination,
			source,
			is_signed,
			to,
			from,
		});

		self.instructions.push(instruction);
	}

	pub fn add_integer_transmute_to_number(
		&mut self,
		destination: u16,
		source: u16,
		from: integer::Type,
	) {
		let instruction = Instruction::IntegerTransmuteToNumber(IntegerTransmuteToNumber {
			destination,
			source,
			from,
		});

		self.instructions.push(instruction);
	}

	pub fn add_number_unary_operation(
		&mut self,
		destination: u16,
		source: u16,
		kind: number::Type,
		operator: number::UnaryOperator,
	) {
		let instruction = Instruction::NumberUnaryOperation(NumberUnaryOperation {
			destination,
			source,
			kind,
			operator,
		});

		self.instructions.push(instruction);
	}

	pub fn add_number_binary_operation(
		&mut self,
		destination: u16,
		lhs: u16,
		rhs: u16,
		kind: number::Type,
		operator: number::BinaryOperator,
	) {
		let instruction = Instruction::NumberBinaryOperation(NumberBinaryOperation {
			destination,
			lhs,
			rhs,
			kind,
			operator,
		});

		self.instructions.push(instruction);
	}

	pub fn add_number_compare_operation(
		&mut self,
		destination: u16,
		lhs: u16,
		rhs: u16,
		kind: number::Type,
		operator: number::CompareOperator,
	) {
		let instruction = Instruction::NumberCompareOperation(NumberCompareOperation {
			destination,
			lhs,
			rhs,
			kind,
			operator,
		});

		self.instructions.push(instruction);
	}

	pub fn add_number_narrow(&mut self, destination: u16, source: u16) {
		let instruction = Instruction::NumberNarrow(NumberNarrow {
			destination,
			source,
		});

		self.instructions.push(instruction);
	}

	pub fn add_number_widen(&mut self, destination: u16, source: u16) {
		let instruction = Instruction::NumberWiden(NumberWiden {
			destination,
			source,
		});

		self.instructions.push(instruction);
	}

	pub fn add_number_truncate_to_integer(
		&mut self,
		destination: u16,
		source: u16,
		is_signed: bool,
		is_saturating: bool,
		to: integer::Type,
		from: number::Type,
	) {
		let instruction = Instruction::NumberTruncateToInteger(NumberTruncateToInteger {
			destination,
			source,
			is_signed,
			is_saturating,
			to,
			from,
		});

		self.instructions.push(instruction);
	}

	pub fn add_number_transmute_to_integer(
		&mut self,
		destination: u16,
		source: u16,
		from: number::Type,
	) {
		let instruction = Instruction::NumberTransmuteToInteger(NumberTransmuteToInteger {
			destination,
			source,
			from,
		});

		self.instructions.push(instruction);
	}

	pub fn add_global_get(&mut self, destination: u16, source: u16) {
		let instruction = Instruction::GlobalGet(GlobalGet {
			destination,
			source,
		});

		self.instructions.push(instruction);
	}

	pub fn add_global_set(&mut self, destination: u16, source: u16) {
		let instruction = Instruction::GlobalSet(GlobalSet {
			destination,
			source,
		});

		self.instructions.push(instruction);
	}

	pub fn add_table_get(&mut self, destination: u16, source: Location) {
		let instruction = Instruction::TableGet(TableGet {
			destination,
			source,
		});

		self.instructions.push(instruction);
	}

	pub fn add_table_set(&mut self, destination: Location, source: u16) {
		let instruction = Instruction::TableSet(TableSet {
			destination,
			source,
		});

		self.instructions.push(instruction);
	}

	pub fn add_table_size(&mut self, destination: u16, table: u16) {
		let instruction = Instruction::TableSize(TableSize { destination, table });

		self.instructions.push(instruction);
	}

	pub fn add_table_grow(&mut self, destination: u16, table: u16, size: u16, initializer: u16) {
		let instruction = Instruction::TableGrow(TableGrow {
			destination,
			table,
			size,
			initializer,
		});

		self.instructions.push(instruction);
	}

	pub fn add_table_fill(&mut self, destination: Location, source: u16, size: u16) {
		let instruction = Instruction::TableFill(TableFill {
			destination,
			source,
			size,
		});

		self.instructions.push(instruction);
	}

	pub fn add_table_copy(&mut self, destination: Location, source: Location, size: u16) {
		let instruction = Instruction::TableCopy(TableCopy {
			destination,
			source,
			size,
		});

		self.instructions.push(instruction);
	}

	pub fn add_table_init(&mut self, destination: Location, source: Location, size: u16) {
		let instruction = Instruction::TableInit(TableInit {
			destination,
			source,
			size,
		});

		self.instructions.push(instruction);
	}

	pub fn add_elements_drop(&mut self, source: u16) {
		let instruction = Instruction::ElementsDrop(ElementsDrop { source });

		self.instructions.push(instruction);
	}

	/// Adds the constant `offset` to `destination`.
	pub fn apply_memory_offset(&mut self, destination: u16, offset: u64) {
		if offset == 0 {
			return;
		}

		let raw_offset = u32::try_from(offset).unwrap();
		let signed_offset = i32::from_ne_bytes(raw_offset.to_ne_bytes());

		self.add_i32_constant(SCRATCH, signed_offset);
		self.add_integer_binary_operation(
			destination,
			destination,
			SCRATCH,
			integer::Type::I32,
			integer::BinaryOperator::Add,
		);
	}

	pub fn add_memory_load(&mut self, destination: u16, source: Location, kind: LoadType) {
		let instruction = Instruction::MemoryLoad(MemoryLoad {
			destination,
			source,
			kind,
		});

		self.instructions.push(instruction);
	}

	pub fn add_memory_store(&mut self, destination: Location, source: u16, kind: StoreType) {
		let instruction = Instruction::MemoryStore(MemoryStore {
			destination,
			source,
			kind,
		});

		self.instructions.push(instruction);
	}

	pub fn add_memory_size(&mut self, destination: u16, memory: u16) {
		let instruction = Instruction::MemorySize(MemorySize {
			destination,
			memory,
		});

		self.instructions.push(instruction);
	}

	pub fn add_memory_grow(&mut self, destination: u16, memory: u16, size: u16) {
		let instruction = Instruction::MemoryGrow(MemoryGrow {
			destination,
			memory,
			size,
		});

		self.instructions.push(instruction);
	}

	pub fn add_memory_fill(&mut self, destination: Location, byte: u16, size: u16) {
		let instruction = Instruction::MemoryFill(MemoryFill {
			destination,
			byte,
			size,
		});

		self.instructions.push(instruction);
	}

	pub fn add_memory_copy(&mut self, destination: Location, source: Location, size: u16) {
		let instruction = Instruction::MemoryCopy(MemoryCopy {
			destination,
			source,
			size,
		});

		self.instructions.push(instruction);
	}

	pub fn add_memory_init(&mut self, destination: Location, source: Location, size: u16) {
		let instruction = Instruction::MemoryInit(MemoryInit {
			destination,
			source,
			size,
		});

		self.instructions.push(instruction);
	}

	pub fn add_data_drop(&mut self, source: u16) {
		let instruction = Instruction::DataDrop(DataDrop { source });

		self.instructions.push(instruction);
	}

	/// Points the edge `branch` of the block `source` at `destination`.
	pub fn set_jump_destination(&mut self, source: u16, branch: u16, destination: u16) {
		let source_index = usize::from(source);
		let branch_index = usize::from(branch);

		self.basic_blocks[source_index].successors[branch_index] = destination;
	}
}
