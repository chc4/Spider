//! The control flow of the operand stack's block levels, and the memory instructions that count in
//! pages.

use control_flow_builder::CodeBuilder;
use control_flow_graph::instruction::{MemorySize, integer};

use super::stack_builder::{Jump, Level, SHARED_LOCAL};

pub fn try_add_stack_adjustment(code: &mut CodeBuilder, base: u16, top: u16, count: u16) -> bool {
	let source = top.wrapping_sub(count);

	if count == 0 || base == source || top == u16::MAX {
		return false;
	}

	code.add_locals_set(base, source, count);

	true
}

fn convert_pages_to_bytes(code: &mut CodeBuilder, destination: u16, source: u16) {
	code.add_i32_constant(SHARED_LOCAL, MemorySize::PAGE_SIZE.try_into().unwrap());
	code.add_integer_binary_operation(
		destination,
		source,
		SHARED_LOCAL,
		integer::Type::I32,
		integer::BinaryOperator::Multiply,
	);
}

fn convert_bytes_to_pages(code: &mut CodeBuilder, destination: u16, source: u16) {
	code.add_i32_constant(SHARED_LOCAL, MemorySize::PAGE_SIZE.try_into().unwrap());
	code.add_integer_binary_operation(
		destination,
		source,
		SHARED_LOCAL,
		integer::Type::I32,
		integer::BinaryOperator::Divide { is_signed: false },
	);
}

pub fn add_paged_memory_size(code: &mut CodeBuilder, destination: u16, memory: u16) {
	code.add_memory_size(destination, memory);
	convert_bytes_to_pages(code, destination, destination);
}

fn add_sized_memory_grow(code: &mut CodeBuilder, destination: u16, memory: u16, size: u16) {
	convert_pages_to_bytes(code, SHARED_LOCAL, size);

	code.add_memory_grow(destination, memory, SHARED_LOCAL);
	code.add_i32_compare_constant(
		SHARED_LOCAL,
		destination,
		-1,
		integer::CompareOperator::Equal,
	);

	code.add_if(
		SHARED_LOCAL,
		|this| {
			convert_bytes_to_pages(this, destination, destination);
		},
		|_| {},
	);
}

pub fn add_paged_memory_grow(code: &mut CodeBuilder, destination: u16, memory: u16, size: u16) {
	let page_limit = MemorySize::PAGE_LIMIT.try_into().unwrap();

	code.add_i32_compare_constant(
		SHARED_LOCAL,
		size,
		page_limit,
		integer::CompareOperator::LessThanEqual { is_signed: false },
	);

	code.add_if(
		SHARED_LOCAL,
		|this| this.add_i32_constant(destination, -1),
		|this| add_sized_memory_grow(this, destination, memory, size),
	);
}

fn set_jump_destinations(code: &mut CodeBuilder, destination: u16, jumps: &[Jump]) {
	for &Jump { source, branch, .. } in jumps {
		code.set_jump_destination(source, branch, destination);
	}
}

fn add_jump_adjustments(code: &mut CodeBuilder, base: u16, parameters: u16, jumps: &mut [Jump]) {
	for Jump {
		stack,
		source,
		branch,
	} in jumps
	{
		if !try_add_stack_adjustment(code, base, *stack, parameters) {
			continue;
		}

		let new_destination = code.add_basic_block(1);

		code.set_jump_destination(*source, *branch, new_destination);

		*source = new_destination;
		*branch = 0;
	}
}

pub fn handle_level(code: &mut CodeBuilder, level: Level, top: u16) {
	let Level {
		parameters,
		results,
		base,
		destination,
		mut jumps,
	} = level;

	try_add_stack_adjustment(code, base, top, results);

	let fallthrough_exit = code.add_basic_block(1);

	if let Some(target) = destination {
		add_jump_adjustments(code, base, parameters, &mut jumps);
		set_jump_destinations(code, target, &jumps);
	} else {
		add_jump_adjustments(code, base, results, &mut jumps);

		let next_destination = code.next_block();

		set_jump_destinations(code, next_destination, &jumps);
	}

	let next_block = code.next_block();

	code.set_jump_destination(fallthrough_exit, 0, next_block);
}
