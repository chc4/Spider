//! Lifted functions of constant operands, once optimized, return what p-code defines them to.

use std::sync::Arc;

use parking_lot::Mutex;

use ir_graph::{Node, operation::Apply, region::Function as Region};
use ir_passes::catalog::Optimizations;
use ir_passes::simplify::known_bits::Simplified;
use ir_passes::normalize::paths;
use ir_pipeline::{OptimizationConfiguration, Optimizer};
use p_code_lifter::{
	Block, Callee, Captured, Exit, Function, Import, Module, Op, Operation, Space, Varnode,
};

const R0: Varnode = Varnode {
	space: Space::Register,
	offset: 0x20,
	size: 4,
};

fn constant(value: u64, size: u8) -> Varnode {
	Varnode {
		space: Space::Constant,
		offset: value,
		size,
	}
}

fn unique(offset: u64, size: u8) -> Varnode {
	Varnode {
		space: Space::Unique,
		offset,
		size,
	}
}

fn mask(size: u8) -> u64 {
	u64::MAX >> (64 - u32::from(size) * 8)
}

fn signed(value: u64, size: u8) -> i64 {
	let shift = 64 - u32::from(size) * 8;

	(value << shift).cast_signed() >> shift
}

fn module(functions: Vec<Function>) -> Module {
	Module {
		interface: vec![R0],
		functions,
		imports: Vec::new(),
		memory: Import {
			namespace: "host".into(),
			identifier: "memory".into(),
		},
	}
}

/// The constant each function of the module returns in r0 once optimized.
fn returned(module: &Module) -> Vec<Option<u32>> {
	let lifted = module.lift().unwrap();
	paths::into_integers(&lifted.root);
	let configuration = OptimizationConfiguration::with_maximum_rounds(Optimizations::all());

	Optimizer::new().run(&lifted.root, &configuration, &mut |_, _| Simplified::default());

	lifted.functions.iter().map(constant_result).collect()
}

fn constant_result(function: &Arc<Mutex<Region>>) -> Option<u32> {
	let function = function.lock();
	let source = function.results().sources[0];

	match function.nodes[usize::try_from(source.0).unwrap()] {
		Node::I32(value) => Some(value.cast_unsigned()),
		_ => None,
	}
}

/// What p-code defines an op on these operands to compute.
fn reference(operation: Operation, inputs: &[(u64, u8)], output: u8) -> u64 {
	let [(a, size), rest @ ..] = inputs else {
		unreachable!()
	};
	let (a, size) = (*a, *size);
	let b = rest.first().map_or(0, |&(b, _)| b);
	let width = u64::from(size) * 8;
	let fits = |value: i64| {
		let bound = 1_i64 << (width - 1);

		(-bound..bound).contains(&value)
	};
	let value = match operation {
		Operation::IntAdd => a.wrapping_add(b),
		Operation::IntSub => a.wrapping_sub(b),
		Operation::IntMult => a.wrapping_mul(b),
		Operation::IntAnd | Operation::BoolAnd => a & b,
		Operation::IntOr | Operation::BoolOr => a | b,
		Operation::IntXor | Operation::BoolXor => a ^ b,
		Operation::IntLeft if b >= width => 0,
		Operation::IntLeft => a << b,
		Operation::IntRight if b >= width => 0,
		Operation::IntRight => a >> b,
		Operation::IntSRight => (signed(a, size) >> b.min(63)).cast_unsigned(),
		Operation::IntEqual => u64::from(a == b),
		Operation::IntNotEqual => u64::from(a != b),
		Operation::IntLess => u64::from(a < b),
		Operation::IntLessEqual => u64::from(a <= b),
		Operation::IntSLess => u64::from(signed(a, size) < signed(b, size)),
		Operation::IntCarry => u64::from(a + b > mask(size)),
		Operation::IntSCarry => u64::from(!fits(signed(a, size) + signed(b, size))),
		Operation::IntSBorrow => u64::from(!fits(signed(a, size) - signed(b, size))),
		Operation::IntZExt => a,
		Operation::IntSExt => signed(a, size).cast_unsigned(),
		Operation::IntNegate => !a,
		Operation::LzCount => u64::from((a << (64 - width)).leading_zeros()).min(width),
		Operation::Subpiece => a >> (b * 8),
		Operation::BoolNegate => a ^ 1,
		_ => unreachable!(),
	};

	value & mask(output)
}

struct Case {
	operation: Operation,
	inputs: Vec<(u64, u8)>,
	output: u8,
	/// The 4-byte piece of an 8-byte result the case returns.
	piece: u64,
}

impl Case {
	/// What p-code defines the case to return.
	fn expected(&self) -> u32 {
		let value = reference(self.operation, &self.inputs, self.output) >> (self.piece * 8);

		u32::try_from(value & mask(4)).unwrap()
	}

	/// A function that applies the op and returns its result, or the case's piece of it, in r0.
	fn function(&self, name: &str) -> Function {
		let result = unique(0x100, self.output);
		let (into_r0, inputs) = match self.output {
			4 => (Operation::Copy, vec![result]),
			8 => (Operation::Subpiece, vec![result, constant(self.piece, 4)]),
			_ => (Operation::IntZExt, vec![result]),
		};

		Function {
			name: name.into(),
			blocks: vec![Block {
				ops: vec![
					Op {
						operation: self.operation,
						output: Some(result),
						inputs: self
							.inputs
							.iter()
							.map(|&(value, size)| constant(value, size))
							.collect(),
					},
					Op {
						operation: into_r0,
						output: Some(R0),
						inputs,
					},
				],
				exit: Exit::Return,
			}],
		}
	}
}

fn edges(size: u8) -> Vec<u64> {
	let sign = 1 << (u32::from(size) * 8 - 1);

	[
		0,
		1,
		2,
		0x5a,
		sign - 1,
		sign,
		sign + 1,
		mask(size) - 1,
		mask(size),
	]
	.into_iter()
	.map(|value| value & mask(size))
	.collect()
}

fn cases() -> Vec<Case> {
	use Operation as O;

	let mut cases = Vec::new();
	let sizes = [1, 2, 4, 8];
	let binary = [
		O::IntAdd,
		O::IntSub,
		O::IntMult,
		O::IntAnd,
		O::IntOr,
		O::IntXor,
	];
	let compare = [
		O::IntEqual,
		O::IntNotEqual,
		O::IntLess,
		O::IntLessEqual,
		O::IntSLess,
	];
	let overflow = [O::IntCarry, O::IntSCarry, O::IntSBorrow];
	let mut push = |operation, inputs, output| {
		let pieces: &[u64] = if output == 8 { &[0, 4] } else { &[0] };

		for &piece in pieces {
			cases.push(Case {
				operation,
				inputs: Vec::clone(&inputs),
				output,
				piece,
			});
		}
	};

	for size in sizes {
		let width = u64::from(size) * 8;

		for a in edges(size) {
			for b in edges(size) {
				for operation in binary {
					push(operation, vec![(a, size), (b, size)], size);
				}

				for operation in compare {
					push(operation, vec![(a, size), (b, size)], 1);
				}

				for operation in overflow.into_iter().filter(|_| size <= 4) {
					push(operation, vec![(a, size), (b, size)], 1);
				}
			}

			for amount in [0, 1, width - 1, width, width + 1, 200] {
				for operation in [O::IntLeft, O::IntRight, O::IntSRight] {
					push(operation, vec![(a, size), (amount, 4)], size);
				}
			}

			if size <= 4 {
				push(O::IntNegate, vec![(a, size)], size);
				push(O::LzCount, vec![(a, size)], 4);
			}

			for output in sizes.into_iter().filter(|&output| output > size) {
				push(O::IntZExt, vec![(a, size)], output);
				push(O::IntSExt, vec![(a, size)], output);
			}

			for output in sizes.into_iter().filter(|&output| output <= size) {
				for piece in 0..=u64::from(size - output) {
					push(O::Subpiece, vec![(a, size), (piece, 4)], output);
				}
			}
		}
	}

	for a in [0, 1] {
		push(O::BoolNegate, vec![(a, 1)], 1);

		for b in [0, 1] {
			for operation in [O::BoolAnd, O::BoolOr, O::BoolXor] {
				push(operation, vec![(a, 1), (b, 1)], 1);
			}
		}
	}

	cases
}

#[test]
fn every_op_computes_what_p_code_defines() {
	let cases = cases();
	let functions = (0..cases.len())
		.map(|index| cases[index].function(&format!("case{index}")))
		.collect();
	let wrong: Vec<String> = returned(&module(functions))
		.into_iter()
		.zip(&cases)
		.filter_map(|(got, case)| {
			let expected = case.expected();

			(got != Some(expected)).then(|| {
				format!(
					"{:?} {:x?} -> {} bytes at {}: expected {expected:#x}, got {got:x?}",
					case.operation, case.inputs, case.output, case.piece
				)
			})
		})
		.collect();

	assert!(
		wrong.is_empty(),
		"{} of {} wrong:\n{}",
		wrong.len(),
		cases.len(),
		wrong.join("\n")
	);
}

/// A block that sets r0 to `value` and returns.
fn returning(value: u64) -> Block {
	Block {
		ops: vec![Op {
			operation: Operation::Copy,
			output: Some(R0),
			inputs: vec![constant(value, 4)],
		}],
		exit: Exit::Return,
	}
}

#[test]
fn exits_go_to_the_blocks_they_select() {
	let branch = |condition| Function {
		name: format!("branch{condition}").into(),
		blocks: vec![
			Block {
				ops: Vec::new(),
				exit: Exit::Branch {
					condition: constant(condition, 1),
					taken: 2,
					otherwise: 1,
				},
			},
			returning(10),
			returning(20),
		],
	};
	let switch = |target| Function {
		name: format!("switch{target:x}").into(),
		blocks: vec![
			Block {
				ops: Vec::new(),
				exit: Exit::Switch {
					target: constant(target, 4),
					cases: vec![(0x0200_0000, 2), (0x0200_0010, 1), (0x8000_0000, 3)],
				},
			},
			returning(10),
			returning(20),
			returning(30),
		],
	};
	let jump = Function {
		name: "jump".into(),
		blocks: vec![
			Block {
				ops: Vec::new(),
				exit: Exit::Jump(2),
			},
			returning(10),
			returning(20),
		],
	};
	let functions = vec![
		branch(0),
		branch(1),
		switch(0x0200_0000),
		switch(0x0200_0010),
		switch(0x8000_0000),
		jump,
	];

	assert_eq!(
		returned(&module(functions)),
		[10, 20, 20, 10, 30, 20].map(Some)
	);
}

#[test]
fn wider_values_than_eight_bytes_are_refused() {
	let wide = Function {
		name: "wide".into(),
		blocks: vec![Block {
			ops: vec![Op {
				operation: Operation::IntZExt,
				output: Some(unique(0, 16)),
				inputs: vec![R0],
			}],
			exit: Exit::Return,
		}],
	};

	assert!(module(vec![wide]).lift().is_err());
}

#[test]
fn an_eight_byte_read_of_memory_is_refused() {
	let read = Function {
		name: "read".into(),
		blocks: vec![Block {
			ops: vec![Op {
				operation: Operation::Copy,
				output: Some(unique(0, 8)),
				inputs: vec![Varnode {
					space: Space::Memory,
					offset: 0x0200_0100,
					size: 8,
				}],
			}],
			exit: Exit::Return,
		}],
	};

	assert!(module(vec![read]).lift().is_err());
}

#[test]
fn a_user_defined_op_calls_its_import_with_its_inputs() {
	let user = Function {
		name: "user".into(),
		blocks: vec![Block {
			ops: vec![
				Op {
					operation: Operation::CallOther(0),
					output: Some(unique(0, 1)),
					inputs: vec![constant(7, 4), constant(0x1ff, 1)],
				},
				Op {
					operation: Operation::IntZExt,
					output: Some(R0),
					inputs: vec![unique(0, 1)],
				},
			],
			exit: Exit::Return,
		}],
	};
	let module = Module {
		imports: vec![Import {
			namespace: "user".into(),
			identifier: "op".into(),
		}],
		..module(vec![user])
	};
	let lifted = module.lift().unwrap();
	paths::into_integers(&lifted.root);
	let configuration = OptimizationConfiguration::with_maximum_rounds(Optimizations::all());

	Optimizer::new().run(&lifted.root, &configuration, &mut |_, _| Simplified::default());

	assert!(constant_result(&lifted.functions[0]).is_none());

	let function = lifted.functions[0].lock();
	let node = |link: ir_graph::Link| &function.nodes[usize::try_from(link.0).unwrap()];
	let applies: Vec<&Apply> = function
		.nodes
		.iter()
		.filter_map(|node| match node {
			Node::Apply(apply) => Some(apply),
			_ => None,
		})
		.collect();
	let [apply] = applies.as_slice() else {
		panic!("{} calls", applies.len());
	};
	// A lifted call passes the closure first and the state last.
	let arguments: Vec<Option<i32>> = apply.arguments[1..apply.arguments.len() - 1]
		.iter()
		.map(|&link| match node(link) {
			&Node::I32(value) => Some(value),
			_ => None,
		})
		.collect();

	assert_eq!(arguments, [Some(7), Some(0xff)]);
	// The call gives the op's output, then the state.
	assert_eq!(apply.result_count, 2);
}

#[test]
fn a_register_named_both_whole_and_in_part_is_refused() {
	let part = Function {
		name: "part".into(),
		blocks: vec![Block {
			ops: vec![Op {
				operation: Operation::Copy,
				output: Some(Varnode { size: 1, ..R0 }),
				inputs: vec![constant(1, 1)],
			}],
			exit: Exit::Return,
		}],
	};

	assert!(module(vec![part]).lift().is_err());
}

/// A function that stores `value` in `size` bytes at an address, then reads it back into r0
/// with a load when `load` is set, and as a memory operand otherwise.
fn round_trip(size: u8, value: u64, load: bool) -> Function {
	const AT: u64 = 0x0200_0100;

	let read = if load {
		Op {
			operation: Operation::Load,
			output: Some(unique(0, size)),
			inputs: vec![constant(AT, 4)],
		}
	} else {
		Op {
			operation: Operation::Copy,
			output: Some(unique(0, size)),
			inputs: vec![Varnode {
				space: Space::Memory,
				offset: AT,
				size,
			}],
		}
	};
	let into_r0 = Op {
		operation: if size == 4 {
			Operation::Copy
		} else {
			Operation::IntZExt
		},
		output: Some(R0),
		inputs: vec![unique(0, size)],
	};

	Function {
		name: format!("round_trip{size}_{load}").into(),
		blocks: vec![Block {
			ops: vec![
				Op {
					operation: Operation::Store,
					output: None,
					inputs: vec![constant(AT, 4), constant(value, size)],
				},
				read,
				into_r0,
			],
			exit: Exit::Return,
		}],
	}
}

#[test]
fn memory_reads_what_was_stored_at_its_address() {
	let sizes = [1, 2, 4];
	let functions = sizes
		.into_iter()
		.flat_map(|size| [true, false].map(|load| round_trip(size, 0xfedc_ba98, load)))
		.collect();
	let expected: Vec<Option<u32>> = sizes
		.into_iter()
		.flat_map(|size| [Some(u32::try_from(0xfedc_ba98 & mask(size)).unwrap()); 2])
		.collect();

	assert_eq!(returned(&module(functions)), expected);
}

#[test]
fn a_closure_captures_the_callees_and_the_memory_its_function_uses() {
	let call = |callee| Op {
		operation: Operation::Call(callee),
		output: None,
		inputs: Vec::new(),
	};
	let caller = Function {
		name: "caller".into(),
		blocks: vec![Block {
			ops: vec![
				call(Callee::Import(0)),
				call(Callee::Function(1)),
				Op {
					operation: Operation::Load,
					output: Some(R0),
					inputs: vec![constant(0x0200_0100, 4)],
				},
			],
			exit: Exit::Return,
		}],
	};
	let leaf = Function {
		name: "leaf".into(),
		blocks: vec![returning(0)],
	};
	let module = Module {
		imports: vec![Import {
			namespace: "host".into(),
			identifier: "f".into(),
		}],
		..module(vec![caller, leaf])
	};
	let lifted = module.lift().unwrap();

	assert_eq!(
		lifted.captures,
		vec![
			vec![
				Captured::Function(Callee::Import(0)),
				Captured::Function(Callee::Function(1)),
				Captured::Memory,
			],
			Vec::new(),
		]
	);
}
