use alloc::sync::Arc;

use super::constant_expression::ConstantExpression;

/// An entity the module takes from its host.
pub struct ImportPlan {
	/// The namespace the host names the entity in.
	pub namespace: Arc<str>,
	/// The entity's name in its namespace.
	pub identifier: Arc<str>,
	/// What the entity is.
	pub kind: ImportKind,
}

/// The kind of an imported entity. Imports of a kind take that kind's lowest indices.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ImportKind {
	/// A function.
	Function,
	/// A table.
	Table,
	/// A linear memory.
	Memory,
	/// A global variable.
	Global,
}

/// An entity the module gives its host.
pub struct ExportPlan {
	/// The name the host sees.
	pub identifier: Arc<str>,
	/// What the entity is.
	pub kind: ExportKind,
	/// The entity's index among those of its kind.
	pub index: u32,
}

/// The kind of an exported entity.
#[derive(Clone, Copy)]
pub enum ExportKind {
	/// A function.
	Function,
	/// A table.
	Table,
	/// A linear memory.
	Memory,
	/// A global variable.
	Global,
}

/// A table the module defines.
#[derive(Clone, Copy)]
pub struct TablePlan {
	/// The table's starting size.
	pub minimum: u32,
	/// The size the table may grow to.
	pub maximum: u32,
	/// The value every element starts with, when not null.
	pub initializer: Option<ConstantExpression>,
}

/// A linear memory the module defines.
#[derive(Clone, Copy)]
pub struct MemoryPlan {
	/// The memory's starting size, in bytes.
	pub minimum: u32,
	/// The size, in bytes, the memory may grow to.
	pub maximum: u32,
}

/// An element segment: values a table can be filled from.
pub struct ElementPlan {
	/// The segment's values.
	pub items: Vec<ElementItemPlan>,
	/// When the segment is copied into a table.
	pub kind: ElementKindPlan,
}

/// A value of an element segment.
#[derive(Clone, Copy)]
pub enum ElementItemPlan {
	/// A reference to the function of this index.
	Function(u32),
	/// A computed value.
	Expression(ConstantExpression),
}

/// When an element segment is copied into a table.
#[derive(Clone, Copy)]
pub enum ElementKindPlan {
	/// At instantiation, into this table at this offset.
	Active {
		/// The table's index.
		table: u32,
		/// The first element written.
		offset: ConstantExpression,
	},
	/// Only by the functions that copy it.
	Passive,
	/// Never: the segment only declares the functions it references.
	Declared,
}

/// A data segment: bytes a memory can be filled from.
pub struct DataPlan {
	/// The segment's bytes.
	pub bytes: Arc<[u8]>,
	/// When the segment is copied into a memory.
	pub kind: DataModePlan,
}

/// When a data segment is copied into a memory.
#[derive(Clone, Copy)]
pub enum DataModePlan {
	/// Only by the functions that copy it.
	Passive,
	/// At instantiation, into this memory at this offset.
	Active {
		/// The memory's index.
		memory: u32,
		/// The first byte written.
		offset: ConstantExpression,
	},
}

/// Everything a module holds besides its functions' bodies.
pub struct EnvironmentPlan {
	/// The entities taken from the host.
	pub imports: Vec<ImportPlan>,
	/// The starting values of the globals the module defines.
	pub globals: Vec<ConstantExpression>,
	/// The tables the module defines.
	pub tables: Vec<TablePlan>,
	/// The memories the module defines.
	pub memories: Vec<MemoryPlan>,
	/// The element segments.
	pub elements: Vec<ElementPlan>,
	/// The data segments.
	pub datas: Vec<DataPlan>,
	/// The entities given to the host.
	pub exports: Vec<ExportPlan>,
	/// The function called once the module is instantiated.
	pub start: Option<u32>,
}

impl EnvironmentPlan {
	/// An environment with no entities.
	#[must_use]
	pub const fn new() -> Self {
		Self {
			imports: Vec::new(),
			globals: Vec::new(),
			tables: Vec::new(),
			memories: Vec::new(),
			elements: Vec::new(),
			datas: Vec::new(),
			exports: Vec::new(),
			start: None,
		}
	}

	/// The number of imports of a kind.
	#[must_use]
	pub fn imported_count(&self, kind: ImportKind) -> usize {
		self.imports
			.iter()
			.filter(|import| import.kind == kind)
			.count()
	}
}

impl Default for EnvironmentPlan {
	fn default() -> Self {
		Self::new()
	}
}
