//! Lifts a module whose functions are control flow graphs into the IR data flow graph.

extern crate alloc;

use alloc::sync::Arc;
use core::iter;

use control_flow_graph::instruction::Reference;
use list::resizable::Resizable;
use parking_lot::Mutex;

use ir_graph::{
	Link, Node,
	operation::{
		Aggregate, Apply, Export, Extract, Fence, Import, Location, MemoryNew, MutableNew,
		MutableSet, TableNew, TableSet,
	},
	region::Function,
};

use self::{entities::Entities, function::FunctionLifter, graph_builder::GraphBuilder};

pub use self::{
	constant_expression::ConstantExpression,
	environment::{
		DataModePlan, DataPlan, ElementItemPlan, ElementKindPlan, ElementPlan, EnvironmentPlan,
		ExportKind, ExportPlan, ImportKind, ImportPlan, MemoryPlan, TablePlan,
	},
	function::{Arity, FunctionBodies, LocalKind},
};

mod constant_expression;
mod dependencies;
mod entities;
mod environment;
mod function;
mod graph_builder;
mod interval;
mod slots;
mod synthesis;
mod topological_compactor;

const MEMORY_CONTENT_FIELD: u32 = 0;
const MEMORY_SIZE_FIELD: u32 = 1;
const MEMORY_MAXIMUM_FIELD: u32 = 2;

fn add_mutable_from_null(nodes: &mut Vec<Node>) -> Link {
	let null = Node::add_null_into(nodes);

	MutableNew::add_into(nodes, null)
}

fn create_memory(
	nodes: &mut Vec<Node>,
	initializer: Vec<(Arc<[u8]>, u32)>,
	size: u32,
	maximum: u32,
) -> Link {
	let size = Node::add_i32_into(nodes, size.cast_signed());
	let maximum = Node::add_i32_into(nodes, maximum.cast_signed());

	let content = MemoryNew::add_into(nodes, initializer, size);
	let content = MutableNew::add_into(nodes, content);
	let size = MutableNew::add_into(nodes, size);

	Aggregate::add_into(nodes, vec![content, size, maximum])
}

fn create_data(nodes: &mut Vec<Node>, initializer: Arc<[u8]>) -> Link {
	let size = Node::add_i32_into(nodes, initializer.len().try_into().unwrap());
	let content = MemoryNew::add_into(nodes, vec![(initializer, 0)], size);

	MutableNew::add_into(nodes, content)
}

impl ElementItemPlan {
	fn emit_into(self, nodes: &mut Vec<Node>, entities: &Entities) -> Link {
		match self {
			Self::Function(function) => entities.emit_function_reference(nodes, function),
			Self::Expression(expression) => expression.emit_into(nodes, entities),
		}
	}
}

/// Lifts a module into an IR data flow graph.
pub struct ModuleLifter {
	function_lifter: FunctionLifter,
	entities: Entities,
	graph_builder: GraphBuilder,
	defined: Vec<Arc<Mutex<Function>>>,
	captures: Vec<Vec<Reference>>,
}

impl ModuleLifter {
	/// Creates a new module lifter.
	#[must_use]
	pub const fn new() -> Self {
		Self {
			function_lifter: FunctionLifter::new(),
			entities: Entities::new(),
			graph_builder: GraphBuilder::new(),
			defined: Vec::new(),
			captures: Vec::new(),
		}
	}

	/// The regions of the functions the last run defined, in their order.
	#[must_use]
	pub fn functions(&self) -> &[Arc<Mutex<Function>>] {
		&self.defined
	}

	/// What the closure of each function the last run defined captures, in the order of its
	/// fields after the function's code.
	#[must_use]
	pub fn captures(&self) -> &[Vec<Reference>] {
		&self.captures
	}

	fn create_import(&mut self, nodes: &mut Vec<Node>, import: &ImportPlan) {
		let namespace = Arc::clone(&import.namespace);
		let identifier = Arc::clone(&import.identifier);
		let value = Import::add_into(nodes, namespace, identifier);

		match import.kind {
			ImportKind::Function => {
				let slot = MutableNew::add_into(nodes, value);

				self.entities.functions.push(slot);
			}
			ImportKind::Table => self.entities.tables.push(value),
			ImportKind::Memory => self.entities.memories.push(value),
			ImportKind::Global => self.entities.globals.push(value),
		}
	}

	fn populate_element(&self, nodes: &mut Vec<Node>, element: &ElementPlan, table: Link) -> Link {
		let mut link = table;

		for (&item, offset) in element.items.iter().zip(0_i32..) {
			let source = item.emit_into(nodes, &self.entities);
			let destination = Location {
				reference: link,
				offset: Node::add_i32_into(nodes, offset),
			};

			link = TableSet::add_into(nodes, destination, source);
		}

		link
	}

	fn create_element(nodes: &mut Vec<Node>, element: &ElementPlan) -> Link {
		let Ok(count) = u32::try_from(element.items.len()) else {
			unreachable!()
		};

		TableNew::add_into(nodes, Vec::new(), count, count)
	}

	// Population happens after function installation so that function
	// reference items read the slots through their post-installation states.
	// Declared segments are dropped without ever being readable, so only
	// active and passive segments receive their items.
	fn populate_elements(&mut self, nodes: &mut Vec<Node>, environment: &EnvironmentPlan) {
		for (index, element) in environment.elements.iter().enumerate() {
			if matches!(element.kind, ElementKindPlan::Declared) {
				continue;
			}

			let table = self.entities.elements[index];
			let link = self.populate_element(nodes, element, table);

			self.entities.elements[index] = link;
		}
	}

	fn create_entities(
		&mut self,
		nodes: &mut Vec<Node>,
		environment: &EnvironmentPlan,
		declared_function_count: usize,
	) {
		for import in &environment.imports {
			self.create_import(nodes, import);
		}

		self.entities.functions.extend(
			iter::repeat_with(|| add_mutable_from_null(nodes)).take(declared_function_count),
		);

		self.entities.globals.extend(
			iter::repeat_with(|| add_mutable_from_null(nodes)).take(environment.globals.len()),
		);

		self.entities.tables.extend(
			environment
				.tables
				.iter()
				.map(|table| TableNew::add_into(nodes, Vec::new(), table.minimum, table.maximum)),
		);

		self.entities.memories.extend(
			environment
				.memories
				.iter()
				.map(|memory| create_memory(nodes, Vec::new(), memory.minimum, memory.maximum)),
		);

		self.entities.datas.extend(
			environment
				.datas
				.iter()
				.map(|data| create_data(nodes, Arc::clone(&data.bytes))),
		);

		self.entities.elements.extend(
			environment
				.elements
				.iter()
				.map(|element| Self::create_element(nodes, element)),
		);
	}

	fn install_functions(&mut self, nodes: &mut Vec<Node>, bodies: &mut dyn FunctionBodies) {
		let import_count = self.entities.functions.len() - bodies.count();

		self.defined.clear();
		self.captures.clear();

		for index in 0..bodies.count() {
			let (function, region) =
				self.function_lifter
					.build_function(nodes, bodies, index, &self.entities);

			self.defined.push(region);
			self.captures.push(self.function_lifter.captured());
			let slot = self.entities.functions[import_count + index];

			self.entities.functions[import_count + index] =
				MutableSet::add_into(nodes, slot, function);
		}
	}

	fn lower_initialization(
		&mut self,
		nodes: &mut Vec<Node>,
		environment: &EnvironmentPlan,
	) -> Link {
		self.graph_builder.clear();

		synthesis::synthesize_initialization(&mut self.graph_builder, environment);

		self.function_lifter
			.build_synthesized(nodes, self.graph_builder.finish(), &self.entities)
	}

	// Every entity state feeds the fence so the compactor keeps root-level
	// writes whose only readers run later, inside called function bodies.
	fn create_fence(&self, nodes: &mut Vec<Node>, state: Link) -> Link {
		let mut states = vec![state];

		self.entities.collect_states_into(&mut states);

		let fence = Fence::add_into(nodes, Resizable::Heap(states));

		Link(fence, 0)
	}

	fn resolve_export(&self, nodes: &mut Vec<Node>, export: &ExportPlan) -> Link {
		let Ok(index) = usize::try_from(export.index) else {
			unreachable!()
		};

		match export.kind {
			ExportKind::Function => self.entities.emit_function_reference(nodes, export.index),
			ExportKind::Table => self.entities.tables[index],
			ExportKind::Memory => self.entities.memories[index],
			ExportKind::Global => self.entities.globals[index],
		}
	}

	fn emit_exports(&self, nodes: &mut Vec<Node>, environment: &EnvironmentPlan) -> Vec<Link> {
		environment
			.exports
			.iter()
			.map(|export| {
				let value = self.resolve_export(nodes, export);

				Export::add_into(nodes, Arc::clone(&export.identifier), value)
			})
			.collect()
	}

	/// Lifts the module of this environment and these function bodies into a root function.
	/// The defined functions' indices follow the imported functions'.
	#[must_use = "use the lifted root function"]
	pub fn run(
		&mut self,
		environment: &EnvironmentPlan,
		bodies: &mut dyn FunctionBodies,
	) -> Arc<Mutex<Function>> {
		self.entities.clear();

		Function::create(1, |nodes, arguments| {
			self.create_entities(nodes, environment, bodies.count());
			self.install_functions(nodes, bodies);
			self.populate_elements(nodes, environment);

			let initialization = self.lower_initialization(nodes, environment);
			let trap = self.create_fence(nodes, Link(arguments, 0));
			let function = Extract::add_into(nodes, initialization, 0);
			let apply = Apply::add_into(nodes, function, vec![initialization, trap], 1);

			let mut states = self.emit_exports(nodes, environment);

			states.push(Link(apply, 0));

			// A single fenced result keeps every export observed without
			// returning one value per export, which targets cap.
			let fence = Fence::add_into(nodes, Resizable::Heap(states));

			vec![Link(fence, 0)]
		})
	}
}

impl Default for ModuleLifter {
	fn default() -> Self {
		Self::new()
	}
}
