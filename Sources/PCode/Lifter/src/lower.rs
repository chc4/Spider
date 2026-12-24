//! Lowers a function of p-code into an unstructured control flow graph.
//!
//! Each register and temporary a function names is one 32-bit local, which holds its value
//! zero-extended. An op on values narrower than 4 bytes computes in 32 bits and truncates its result
//! to its size.

use alloc::collections::BTreeMap;

use control_flow_builder::{CodeBuilder, SCRATCH};
use control_flow_graph::{
	ControlFlowGraph,
	instruction::{ExtendType, LoadType, Location, Name, StoreType, integer},
};
use control_flow_lifter::LocalKind;

use super::{Callee, Error, Exit, Module, Op, Operation, Space, Varnode};

/// The memory's index among the module's memories.
const MEMORY: u16 = 0;

/// The 32-bit registers an op may use for its constants and intermediate values.
const TEMPORARIES: u16 = 12;

/// The 64-bit registers an op may use for its constants and intermediate values.
const WIDE_TEMPORARIES: u16 = 4;

/// The sizes of the values that ops other than arithmetic handle.
const SIZES: &[u8] = &[1, 2, 4];

/// The sizes of the values that arithmetic handles. An 8-byte value is held in a 64-bit register.
const VALUES: &[u8] = &[1, 2, 4, 8];

/// A function's graph and the kinds of its declared locals.
pub struct Lowered {
	pub graph: ControlFlowGraph,
	pub locals: Vec<LocalKind>,
}

struct Lowering<'a> {
	module: &'a Module,
	function: usize,
	code: CodeBuilder,
	/// The local of each register and temporary, by its space and offset.
	storage: BTreeMap<(Space, u64), u16>,
	first_temporary: u16,
	used_temporaries: u16,
	first_wide_temporary: u16,
	used_wide_temporaries: u16,
}

fn is_storage(space: Space) -> bool {
	matches!(space, Space::Register | Space::Unique)
}

fn bits(size: u8) -> i32 {
	i32::from(size) * 8
}

/// The type of the register that holds a value of `size` bytes.
fn kind(size: u8) -> integer::Type {
	if size > 4 {
		integer::Type::I64
	} else {
		integer::Type::I32
	}
}

/// The 32-bit pattern of the low `size` bytes of `value`.
fn low_i32(value: u64, size: u8) -> i32 {
	let mask = if size >= 4 {
		u64::from(u32::MAX)
	} else {
		(1 << bits(size)) - 1
	};

	i32::from_ne_bytes(u32::try_from(value & mask).unwrap().to_ne_bytes())
}

/// The local of each register and temporary the function names, and the kinds of the locals
/// past its interface.
fn layout(
	module: &Module,
	function: usize,
) -> Result<(BTreeMap<(Space, u64), u16>, Vec<LocalKind>), Error> {
	let error = |reason: String| Error { function, reason };
	let mut sizes: BTreeMap<(Space, u64), u8> = BTreeMap::new();
	let blocks = &module.functions[function].blocks;
	let named = blocks
		.iter()
		.flat_map(|block| {
			let exit = match &block.exit {
				Exit::Branch { condition, .. } => Some(*condition),
				Exit::Switch { target, .. } => Some(*target),
				Exit::Return | Exit::Halt | Exit::Jump(_) => None,
			};

			block
				.ops
				.iter()
				.flat_map(|op| op.output.iter().chain(&op.inputs))
				.copied()
				.chain(exit)
		})
		.chain(module.interface.iter().copied());

	for varnode in named {
		if !VALUES.contains(&varnode.size) {
			return Err(error(format!("{varnode:?} is not 1, 2, 4 or 8 bytes")));
		}

		if !is_storage(varnode.space) {
			continue;
		}

		let size = *sizes
			.entry((varnode.space, varnode.offset))
			.or_insert(varnode.size);

		if size != varnode.size {
			return Err(error(format!(
				"{varnode:?} is also named with {size} bytes"
			)));
		}
	}

	for (&(space, offset), &size) in &sizes {
		let next = sizes.range((space, offset + 1)..).next();

		if let Some((&(next_space, next_offset), _)) = next
			&& next_space == space
			&& offset + u64::from(size) > next_offset
		{
			return Err(error(format!(
				"{space:?} {offset:#x} overlaps {next_offset:#x}"
			)));
		}
	}

	let base = Name::COUNT;
	let interface = u16::try_from(module.interface.len()).unwrap();
	let mut storage = BTreeMap::new();

	for (varnode, register) in module.interface.iter().zip(base..) {
		if varnode.space != Space::Register || varnode.size > 4 {
			return Err(error(format!(
				"the interface names {varnode:?}, which is no register of at most 4 bytes"
			)));
		}

		storage.insert((varnode.space, varnode.offset), register);
	}

	// The slot after the interface holds an indirect call's address.
	let mut locals = vec![LocalKind::I32];

	for (key, &size) in &sizes {
		if !storage.contains_key(key) {
			storage.insert(
				*key,
				base + interface + u16::try_from(locals.len()).unwrap(),
			);
			locals.push(match kind(size) {
				integer::Type::I64 => LocalKind::I64,
				integer::Type::I32 => LocalKind::I32,
			});
		}
	}

	Ok((storage, locals))
}

impl Lowering<'_> {
	fn error(&self, reason: String) -> Error {
		Error {
			function: self.function,
			reason,
		}
	}

	fn temporary(&mut self) -> u16 {
		assert!(
			self.used_temporaries < TEMPORARIES,
			"an op uses more temporaries than the lowering reserves"
		);

		self.used_temporaries += 1;

		self.first_temporary + self.used_temporaries - 1
	}

	fn wide_temporary(&mut self) -> u16 {
		assert!(
			self.used_wide_temporaries < WIDE_TEMPORARIES,
			"an op uses more 64-bit temporaries than the lowering reserves"
		);

		self.used_wide_temporaries += 1;

		self.first_wide_temporary + self.used_wide_temporaries - 1
	}

	/// A register holding the value of `varnode`.
	fn source(&mut self, varnode: Varnode) -> Result<u16, Error> {
		match varnode.space {
			Space::Constant if varnode.size > 4 => {
				let register = self.wide_temporary();

				self.code
					.add_i64_constant(register, i64::from_ne_bytes(varnode.offset.to_ne_bytes()));

				Ok(register)
			}
			Space::Constant => Ok(self.constant(low_i32(varnode.offset, varnode.size))),
			Space::Memory if varnode.size > 4 => {
				Err(self.error(format!("{varnode:?} is a read of more than 4 bytes")))
			}
			Space::Register | Space::Unique => Ok(self.storage[&(varnode.space, varnode.offset)]),
			Space::Memory => {
				let register = self.temporary();
				let address = self.constant(low_i32(varnode.offset, 4));
				let kind = match varnode.size {
					1 => LoadType::I32_U8,
					2 => LoadType::I32_U16,
					_ => LoadType::I32,
				};
				let source = Location {
					reference: MEMORY,
					offset: address,
				};

				self.code.add_memory_load(register, source, kind);

				Ok(register)
			}
		}
	}

	fn destination(&self, varnode: Varnode) -> Result<u16, Error> {
		if is_storage(varnode.space) {
			Ok(self.storage[&(varnode.space, varnode.offset)])
		} else {
			Err(self.error(format!("{varnode:?} is no register to write")))
		}
	}

	fn constant(&mut self, value: i32) -> u16 {
		let register = self.temporary();

		self.code.add_i32_constant(register, value);

		register
	}

	fn binary(&mut self, destination: u16, lhs: u16, rhs: u16, operator: integer::BinaryOperator) {
		self.code
			.add_integer_binary_operation(destination, lhs, rhs, integer::Type::I32, operator);
	}

	fn compare(
		&mut self,
		destination: u16,
		lhs: u16,
		rhs: u16,
		operator: integer::CompareOperator,
	) {
		self.code.add_integer_compare_operation(
			destination,
			lhs,
			rhs,
			integer::Type::I32,
			operator,
		);
	}

	/// Clears the bits of `register` above its low `size` bytes.
	fn truncate(&mut self, register: u16, size: u8) {
		if size < 4 {
			let mask = self.constant(low_i32(u64::MAX, size));

			self.binary(register, register, mask, integer::BinaryOperator::And);
		}
	}

	/// The value of the `size`-byte `register` shifted to the top of 32 bits. There, 32-bit
	/// arithmetic carries and overflows as `size`-byte arithmetic does.
	fn raised(&mut self, register: u16, size: u8) -> u16 {
		if size == 4 {
			return register;
		}

		let raised = self.temporary();
		let shift = self.constant(32 - bits(size));

		self.binary(raised, register, shift, integer::BinaryOperator::ShiftLeft);

		raised
	}

	/// The `size`-byte `register` sign-extended to the width of its type.
	fn signed(&mut self, register: u16, size: u8) -> u16 {
		if size >= 4 {
			return register;
		}

		let raised = self.raised(register, size);
		let shift = self.constant(32 - bits(size));

		self.binary(
			raised,
			raised,
			shift,
			integer::BinaryOperator::ShiftRight { is_signed: true },
		);

		raised
	}

	/// Refuses `op` unless it has `inputs` inputs, an output exactly when `output` holds, and
	/// operands of only the `sizes` listed.
	fn check(&self, op: &Op, inputs: usize, output: bool, sizes: &[u8]) -> Result<(), Error> {
		let fits = op.inputs.len() == inputs
			&& op.output.is_some() == output
			&& op
				.inputs
				.iter()
				.chain(&op.output)
				.all(|varnode| sizes.contains(&varnode.size));

		if fits {
			Ok(())
		} else {
			Err(self.error(format!("{op:?} has operands this lowering does not handle")))
		}
	}

	/// Refuses `op` unless its inputs and output have the same size.
	fn same_size(&self, op: &Op) -> Result<u8, Error> {
		let size = op.output.map_or(op.inputs[0].size, |output| output.size);

		if op.inputs.iter().all(|input| input.size == size) {
			Ok(size)
		} else {
			Err(self.error(format!("{op:?} mixes sizes")))
		}
	}

	/// Refuses `op` unless its inputs have the same size and its output is a boolean.
	fn compared_size(&self, op: &Op) -> Result<u8, Error> {
		let size = op.inputs[0].size;

		if op.inputs[1].size == size && op.output.is_some_and(|output| output.size == 1) {
			Ok(size)
		} else {
			Err(self.error(format!("{op:?} mixes sizes")))
		}
	}

	fn lower_op(&mut self, op: &Op) -> Result<(), Error> {
		use integer::{BinaryOperator as B, CompareOperator as C};

		self.used_temporaries = 0;
		self.used_wide_temporaries = 0;

		match op.operation {
			Operation::Copy => {
				self.check(op, 1, true, VALUES)?;
				self.same_size(op)?;

				let source = self.source(op.inputs[0])?;

				self.code
					.add_local_set(self.destination(op.output.unwrap())?, source);
			}
			Operation::Load => {
				self.check(op, 1, true, SIZES)?;

				let output = op.output.unwrap();
				let kind = match output.size {
					1 => LoadType::I32_U8,
					2 => LoadType::I32_U16,
					_ => LoadType::I32,
				};
				let source = Location {
					reference: MEMORY,
					offset: self.address(op.inputs[0])?,
				};

				self.code
					.add_memory_load(self.destination(output)?, source, kind);
			}
			Operation::Store => {
				self.check(op, 2, false, SIZES)?;

				let kind = match op.inputs[1].size {
					1 => StoreType::I32_I8,
					2 => StoreType::I32_I16,
					_ => StoreType::I32,
				};
				let destination = Location {
					reference: MEMORY,
					offset: self.address(op.inputs[0])?,
				};
				let source = self.source(op.inputs[1])?;

				self.code.add_memory_store(destination, source, kind);
			}
			Operation::Call(callee) => {
				self.check(op, 0, false, SIZES)?;

				let function = match callee {
					Callee::Import(index) => index,
					Callee::Function(index) => self.module.imports.len() + index,
				};

				self.call(function, 0);
			}
			Operation::CallIndirect(import) => {
				self.check(op, 1, false, &[4])?;

				let target = self.source(op.inputs[0])?;
				let slot = Name::COUNT + u16::try_from(self.module.interface.len()).unwrap();

				self.code.add_local_set(slot, target);
				self.call(import, 1);
			}
			Operation::CallOther(import) => {
				self.check(op, op.inputs.len(), op.output.is_some(), SIZES)?;

				// Reading an input's value takes up to two temporaries, and the result takes one.
				let inputs = u16::try_from(op.inputs.len()).unwrap_or(u16::MAX);

				if inputs.saturating_add(3) > TEMPORARIES {
					return Err(self.error(format!(
						"{op:?} has more inputs than the lowering has temporaries for"
					)));
				}

				let parameters = self.first_temporary + self.used_temporaries;

				for &input in &op.inputs {
					let parameter = self.temporary();
					let value = self.source(input)?;

					self.code.add_local_set(parameter, value);
					self.used_temporaries = parameter + 1 - self.first_temporary;
				}

				let result = self.temporary();
				let results = u16::from(op.output.is_some());

				self.code
					.add_ref_function(SCRATCH, u16::try_from(import).unwrap());
				self.code.add_call(
					(result, result + results),
					(parameters, parameters + inputs),
					SCRATCH,
					0,
					false,
				);

				if let Some(output) = op.output {
					let destination = self.destination(output)?;

					self.code.add_local_set(destination, result);
					self.truncate(destination, output.size);
				}
			}
			Operation::IntAdd
			| Operation::IntSub
			| Operation::IntMult
			| Operation::IntAnd
			| Operation::IntOr
			| Operation::IntXor => {
				self.check(op, 2, true, VALUES)?;

				let size = self.same_size(op)?;
				let operator = match op.operation {
					Operation::IntAdd => B::Add,
					Operation::IntSub => B::Subtract,
					Operation::IntMult => B::Multiply,
					Operation::IntAnd => B::And,
					Operation::IntOr => B::Or,
					_ => B::ExclusiveOr,
				};
				let lhs = self.source(op.inputs[0])?;
				let rhs = self.source(op.inputs[1])?;
				let destination = self.destination(op.output.unwrap())?;

				self.code
					.add_integer_binary_operation(destination, lhs, rhs, kind(size), operator);
				self.truncate(destination, size);
			}
			Operation::IntLeft | Operation::IntRight | Operation::IntSRight => {
				self.lower_shift(op)?;
			}
			Operation::IntEqual
			| Operation::IntNotEqual
			| Operation::IntLess
			| Operation::IntLessEqual
			| Operation::IntSLess => {
				self.check(op, 2, true, VALUES)?;

				let size = self.compared_size(op)?;
				let mut lhs = self.source(op.inputs[0])?;
				let mut rhs = self.source(op.inputs[1])?;
				let operator = match op.operation {
					Operation::IntEqual => C::Equal,
					Operation::IntNotEqual => C::NotEqual,
					Operation::IntLess => C::LessThan { is_signed: false },
					Operation::IntLessEqual => C::LessThanEqual { is_signed: false },
					_ => {
						lhs = self.signed(lhs, size);
						rhs = self.signed(rhs, size);

						C::LessThan { is_signed: true }
					}
				};

				self.code.add_integer_compare_operation(
					self.destination(op.output.unwrap())?,
					lhs,
					rhs,
					kind(size),
					operator,
				);
			}
			Operation::IntCarry | Operation::IntSCarry | Operation::IntSBorrow => {
				self.check(op, 2, true, SIZES)?;

				let size = self.compared_size(op)?;
				let lhs = self.source(op.inputs[0])?;
				let rhs = self.source(op.inputs[1])?;
				let lhs = self.raised(lhs, size);
				let rhs = self.raised(rhs, size);
				let result = self.temporary();
				let other = self.temporary();
				let zero = self.constant(0);
				let destination = self.destination(op.output.unwrap())?;

				match op.operation {
					Operation::IntCarry => {
						self.binary(result, lhs, rhs, B::Add);
						self.compare(destination, result, lhs, C::LessThan { is_signed: false });
					}
					Operation::IntSCarry => {
						// The sum overflows when it differs in sign from both operands.
						self.binary(result, lhs, rhs, B::Add);
						self.binary(other, result, rhs, B::ExclusiveOr);
						self.binary(result, result, lhs, B::ExclusiveOr);
						self.binary(result, result, other, B::And);
						self.compare(destination, result, zero, C::LessThan { is_signed: true });
					}
					_ => {
						// The difference overflows when the operands differ in sign and it differs
						// in sign from the minuend.
						self.binary(result, lhs, rhs, B::Subtract);
						self.binary(result, result, lhs, B::ExclusiveOr);
						self.binary(other, lhs, rhs, B::ExclusiveOr);
						self.binary(result, result, other, B::And);
						self.compare(destination, result, zero, C::LessThan { is_signed: true });
					}
				}
			}
			Operation::IntZExt | Operation::IntSExt => {
				self.check(op, 1, true, VALUES)?;

				let input = op.inputs[0];
				let output = op.output.unwrap();

				if input.size >= output.size {
					return Err(self.error(format!("{op:?} does not extend")));
				}

				let mut source = self.source(input)?;
				let destination = self.destination(output)?;
				let signed = matches!(op.operation, Operation::IntSExt);

				if signed {
					source = self.signed(source, input.size);
				}

				if output.size > 4 {
					self.code.add_integer_widen(destination, source);

					if signed {
						self.code
							.add_integer_extend(destination, destination, ExtendType::I64_S32);
					}
				} else {
					self.code.add_local_set(destination, source);
					self.truncate(destination, output.size);
				}
			}
			Operation::IntNegate => {
				self.check(op, 1, true, SIZES)?;

				let size = self.same_size(op)?;
				let source = self.source(op.inputs[0])?;
				let ones = self.constant(-1);
				let destination = self.destination(op.output.unwrap())?;

				self.binary(destination, source, ones, B::ExclusiveOr);
				self.truncate(destination, size);
			}
			Operation::LzCount => {
				self.check(op, 1, true, SIZES)?;

				let size = op.inputs[0].size;
				let source = self.source(op.inputs[0])?;
				let output = op.output.unwrap();
				let destination = self.destination(output)?;

				self.code.add_integer_unary_operation(
					destination,
					source,
					integer::Type::I32,
					integer::UnaryOperator::LeadingZeros,
				);

				if size < 4 {
					let above = self.constant(32 - bits(size));

					self.binary(destination, destination, above, B::Subtract);
				}

				self.truncate(destination, output.size);
			}
			Operation::Subpiece => {
				self.check(op, 2, true, VALUES)?;

				let [input, piece] = [op.inputs[0], op.inputs[1]];
				let output = op.output.unwrap();

				if piece.space != Space::Constant
					|| piece.offset + u64::from(output.size) > u64::from(input.size)
				{
					return Err(self.error(format!("{op:?} takes no constant piece of its input")));
				}

				let source = self.source(input)?;
				let destination = self.destination(output)?;
				let shift = i32::try_from(piece.offset).unwrap() * 8;

				match (input.size > 4, output.size > 4) {
					(false, _) => {
						let amount = self.constant(shift);

						self.binary(
							destination,
							source,
							amount,
							B::ShiftRight { is_signed: false },
						);
					}
					(true, true) => self.code.add_local_set(destination, source),
					(true, false) => {
						let amount = self.wide_temporary();
						let piece = self.wide_temporary();

						self.code.add_i64_constant(amount, i64::from(shift));
						self.code.add_integer_binary_operation(
							piece,
							source,
							amount,
							integer::Type::I64,
							B::ShiftRight { is_signed: false },
						);
						self.code.add_integer_narrow(destination, piece);
					}
				}

				self.truncate(destination, output.size);
			}
			Operation::BoolNegate => {
				self.check(op, 1, true, &[1])?;

				let source = self.source(op.inputs[0])?;
				let one = self.constant(1);

				self.binary(
					self.destination(op.output.unwrap())?,
					source,
					one,
					B::ExclusiveOr,
				);
			}
			Operation::BoolAnd | Operation::BoolOr | Operation::BoolXor => {
				self.check(op, 2, true, &[1])?;

				let operator = match op.operation {
					Operation::BoolAnd => B::And,
					Operation::BoolOr => B::Or,
					_ => B::ExclusiveOr,
				};
				let lhs = self.source(op.inputs[0])?;
				let rhs = self.source(op.inputs[1])?;

				self.binary(self.destination(op.output.unwrap())?, lhs, rhs, operator);
			}
		}

		Ok(())
	}

	fn address(&mut self, varnode: Varnode) -> Result<u16, Error> {
		if varnode.size == 4 {
			self.source(varnode)
		} else {
			Err(self.error(format!("the address {varnode:?} is not 4 bytes")))
		}
	}

	/// Calls the function of this index with the interface registers and `extra` registers after
	/// them, and takes the interface registers back.
	fn call(&mut self, function: usize, extra: u16) {
		let base = Name::COUNT;
		let interface = u16::try_from(self.module.interface.len()).unwrap();

		self.code
			.add_ref_function(SCRATCH, u16::try_from(function).unwrap());
		self.code.add_call(
			(base, base + interface),
			(base, base + interface + extra),
			SCRATCH,
			0,
			false,
		);
	}

	/// Lowers a shift. Shifting by at least the width of the input leaves no bits of it, or only
	/// its sign.
	fn lower_shift(&mut self, op: &Op) -> Result<(), Error> {
		use integer::{BinaryOperator as B, CompareOperator as C};

		self.check(op, 2, true, VALUES)?;

		let output = op.output.unwrap();
		let size = op.inputs[0].size;

		if output.size != size || op.inputs[1].size > 4 {
			return Err(self.error(format!("{op:?} mixes sizes")));
		}

		let kind = kind(size);
		let mut value = self.source(op.inputs[0])?;
		let mut amount = self.source(op.inputs[1])?;
		let destination = self.destination(output)?;
		let width = self.constant(bits(size));
		let within = self.temporary();

		self.compare(within, amount, width, C::LessThan { is_signed: false });

		if kind == integer::Type::I64 {
			let wide = self.wide_temporary();

			self.code.add_integer_widen(wide, amount);
			amount = wide;
		}

		let (operator, beyond) = match op.operation {
			Operation::IntLeft => (B::ShiftLeft, None),
			Operation::IntRight => (B::ShiftRight { is_signed: false }, None),
			_ => {
				value = self.signed(value, size);

				let sign = match kind {
					integer::Type::I64 => {
						let sign = self.wide_temporary();

						self.code.add_i64_constant(sign, 63);

						sign
					}
					integer::Type::I32 => self.constant(31),
				};

				(B::ShiftRight { is_signed: true }, Some(sign))
			}
		};

		self.code.add_if(
			within,
			|code| match (beyond, kind) {
				(Some(sign), _) => {
					code.add_integer_binary_operation(destination, value, sign, kind, operator);
				}
				(None, integer::Type::I64) => code.add_i64_constant(destination, 0),
				(None, integer::Type::I32) => code.add_i32_constant(destination, 0),
			},
			|code| {
				code.add_integer_binary_operation(destination, value, amount, kind, operator);
			},
		);
		self.truncate(destination, size);

		Ok(())
	}

	/// Lowers the function's blocks, each starting a block of the graph.
	fn lower(&mut self) -> Result<(), Error> {
		let blocks = &self.module.functions[self.function].blocks;
		let mut starts = Vec::with_capacity(blocks.len());
		// A jump can go to the function's first block, but not to the graph's entry.
		let mut edges: Vec<(u16, u16, usize)> = alloc::vec![(self.code.add_basic_block(1), 0, 0)];

		for block in blocks {
			starts.push(self.code.next_block());

			for op in &block.ops {
				self.lower_op(op)?;
			}

			self.used_temporaries = 0;

			match &block.exit {
				Exit::Return => {
					self.code.add_basic_block(0);
				}
				Exit::Halt => {
					self.code.add_trap();
				}
				&Exit::Jump(next) => edges.push((self.code.add_basic_block(1), 0, next)),
				&Exit::Branch {
					condition,
					taken,
					otherwise,
				} => {
					if condition.size != 1 {
						return Err(
							self.error(format!("the condition {condition:?} is not a boolean"))
						);
					}

					let condition = self.source(condition)?;
					let id = self.code.add_local_branch(condition, 2);

					edges.push((id, 0, otherwise));
					edges.push((id, 1, taken));
				}
				Exit::Switch { target, cases } => {
					if target.size != 4 {
						return Err(
							self.error(format!("the switch target {target:?} is not 4 bytes"))
						);
					}

					let target = self.source(*target)?;

					for &(address, next) in cases {
						self.code.add_i32_compare_constant(
							SCRATCH,
							target,
							low_i32(address, 4),
							integer::CompareOperator::Equal,
						);

						edges.push((self.code.add_local_branch(SCRATCH, 2), 1, next));
					}

					self.code.add_trap();
				}
			}
		}

		for (source, branch, block) in edges {
			let Some(&destination) = starts.get(block) else {
				return Err(self.error(format!("an exit goes to block {block}, past the last")));
			};

			self.code.set_jump_destination(source, branch, destination);
		}

		Ok(())
	}
}

/// Lowers the defined function of this index.
pub fn lower(module: &Module, function: usize) -> Result<Lowered, Error> {
	let (storage, mut locals) = layout(module, function)?;
	let parameters = u16::try_from(module.interface.len()).unwrap();
	let first_temporary = Name::COUNT + parameters + u16::try_from(locals.len()).unwrap();
	let first_wide_temporary = first_temporary + TEMPORARIES;

	locals.extend((0..TEMPORARIES).map(|_| LocalKind::I32));
	locals.extend((0..WIDE_TEMPORARIES).map(|_| LocalKind::I64));

	let mut lowering = Lowering {
		module,
		function,
		code: CodeBuilder::new(),
		storage,
		first_temporary,
		used_temporaries: 0,
		first_wide_temporary,
		used_wide_temporaries: 0,
	};

	lowering.lower()?;

	let mut graph = ControlFlowGraph::new();

	lowering.code.swap_contents(&mut graph);

	Ok(Lowered { graph, locals })
}
