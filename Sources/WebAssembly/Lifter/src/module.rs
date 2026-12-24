use alloc::sync::Arc;

use wasmparser::{
	ConstExpr, ElementItems, ExternalKind, FunctionBody, Imports, Operator, Parser, Payload,
	SectionLimited, TableInit, TypeRef,
};

use control_flow_graph::instruction::MemorySize;
use control_flow_lifter::{
	ConstantExpression, DataModePlan, DataPlan, ElementItemPlan, ElementKindPlan, ElementPlan,
	EnvironmentPlan, ExportKind, ExportPlan, ImportKind, ImportPlan, MemoryPlan, TablePlan,
};
use web_assembly_builder::Types;

#[expect(
	clippy::wildcard_enum_match_arm,
	reason = "catch-all for operators invalid in constant expressions"
)]
fn constant_expression(expression: &ConstExpr<'_>) -> ConstantExpression {
	let mut reader = expression.get_operators_reader();

	match reader.read().unwrap() {
		Operator::GlobalGet { global_index } => ConstantExpression::GlobalGet(global_index),
		Operator::I32Const { value } => ConstantExpression::I32(value),
		Operator::I64Const { value } => ConstantExpression::I64(value),
		Operator::F32Const { value } => ConstantExpression::F32(value.into()),
		Operator::F64Const { value } => ConstantExpression::F64(value.into()),
		Operator::RefNull { .. } => ConstantExpression::RefNull,
		Operator::RefFunc { function_index } => ConstantExpression::RefFunction(function_index),
		operator => unimplemented!("{operator:?}"),
	}
}

fn import_kind(kind: TypeRef, types: &mut Types) -> ImportKind {
	match kind {
		TypeRef::Func(type_index) => {
			types.add_function(type_index);

			ImportKind::Function
		}
		TypeRef::Table(_) => ImportKind::Table,
		TypeRef::Memory(_) => ImportKind::Memory,
		TypeRef::Global(_) => ImportKind::Global,
		TypeRef::Tag(_) => unimplemented!("`Tag` imports"),
		TypeRef::FuncExact(_) => unimplemented!("`FuncExact` imports"),
	}
}

fn import(import: wasmparser::Import<'_>, types: &mut Types) -> ImportPlan {
	ImportPlan {
		namespace: Arc::<str>::from(import.module),
		identifier: Arc::<str>::from(import.name),
		kind: import_kind(import.ty, types),
	}
}

fn imports(section: SectionLimited<'_, Imports<'_>>, types: &mut Types) -> Vec<ImportPlan> {
	section
		.into_iter()
		.map(Result::unwrap)
		.map(|group| match group {
			Imports::Single(_, single) => import(single, types),
			Imports::Compact1 { .. } => unimplemented!("`Compact1` imports"),
			Imports::Compact2 { .. } => unimplemented!("`Compact2` imports"),
		})
		.collect()
}

fn table(table: &wasmparser::Table<'_>) -> TablePlan {
	let initializer = match &table.init {
		TableInit::RefNull => None,
		TableInit::Expr(expression) => Some(constant_expression(expression)),
	};

	TablePlan {
		minimum: table.ty.initial.try_into().unwrap(),
		maximum: table
			.ty
			.maximum
			.map_or(u32::MAX, |maximum| maximum.try_into().unwrap()),
		initializer,
	}
}

fn tables(section: SectionLimited<'_, wasmparser::Table<'_>>) -> Vec<TablePlan> {
	section
		.into_iter()
		.map(Result::unwrap)
		.map(|entry| table(&entry))
		.collect()
}

fn memory(memory: wasmparser::MemoryType) -> MemoryPlan {
	let page = u32::try_from(MemorySize::PAGE_SIZE).unwrap();

	MemoryPlan {
		minimum: u32::try_from(memory.initial).unwrap().saturating_mul(page),
		maximum: memory.maximum.map_or(u32::MAX, |maximum| {
			u32::try_from(maximum).unwrap().saturating_mul(page)
		}),
	}
}

fn memories(section: SectionLimited<'_, wasmparser::MemoryType>) -> Vec<MemoryPlan> {
	section
		.into_iter()
		.map(Result::unwrap)
		.map(memory)
		.collect()
}

fn globals(section: SectionLimited<'_, wasmparser::Global<'_>>) -> Vec<ConstantExpression> {
	section
		.into_iter()
		.map(Result::unwrap)
		.map(|global| constant_expression(&global.init_expr))
		.collect()
}

fn export_kind(kind: ExternalKind) -> ExportKind {
	match kind {
		ExternalKind::Func => ExportKind::Function,
		ExternalKind::Table => ExportKind::Table,
		ExternalKind::Memory => ExportKind::Memory,
		ExternalKind::Global => ExportKind::Global,
		ExternalKind::Tag => unimplemented!("`Tag`"),
		ExternalKind::FuncExact => unimplemented!("`FuncExact`"),
	}
}

fn exports(section: SectionLimited<'_, wasmparser::Export<'_>>) -> Vec<ExportPlan> {
	section
		.into_iter()
		.map(Result::unwrap)
		.map(|export| ExportPlan {
			identifier: Arc::<str>::from(export.name),
			kind: export_kind(export.kind),
			index: export.index,
		})
		.collect()
}

fn element_items(items: ElementItems<'_>) -> Vec<ElementItemPlan> {
	match items {
		ElementItems::Functions(section) => section
			.into_iter()
			.map(Result::unwrap)
			.map(ElementItemPlan::Function)
			.collect(),
		ElementItems::Expressions(_, section) => section
			.into_iter()
			.map(Result::unwrap)
			.map(|expression| ElementItemPlan::Expression(constant_expression(&expression)))
			.collect(),
	}
}

fn element_kind(kind: &wasmparser::ElementKind<'_>) -> ElementKindPlan {
	match kind {
		wasmparser::ElementKind::Passive => ElementKindPlan::Passive,
		wasmparser::ElementKind::Active {
			table_index,
			offset_expr: offset_expression,
		} => ElementKindPlan::Active {
			table: table_index.unwrap_or(0),
			offset: constant_expression(offset_expression),
		},
		wasmparser::ElementKind::Declared => ElementKindPlan::Declared,
	}
}

fn elements(section: SectionLimited<'_, wasmparser::Element<'_>>) -> Vec<ElementPlan> {
	section
		.into_iter()
		.map(Result::unwrap)
		.map(|element| ElementPlan {
			items: element_items(element.items),
			kind: element_kind(&element.kind),
		})
		.collect()
}

fn data_mode(kind: &wasmparser::DataKind<'_>) -> DataModePlan {
	match kind {
		wasmparser::DataKind::Passive => DataModePlan::Passive,
		wasmparser::DataKind::Active {
			memory_index,
			offset_expr: offset_expression,
		} => DataModePlan::Active {
			memory: *memory_index,
			offset: constant_expression(offset_expression),
		},
	}
}

fn datas(section: SectionLimited<'_, wasmparser::Data<'_>>) -> Vec<DataPlan> {
	section
		.into_iter()
		.map(Result::unwrap)
		.map(|data| DataPlan {
			bytes: Arc::<[u8]>::from(data.data),
			kind: data_mode(&data.kind),
		})
		.collect()
}

pub struct Module<'data> {
	pub code: Vec<FunctionBody<'data>>,
	pub environment: EnvironmentPlan,
	/// The `spider.resources` custom section: (function index, resource mask) of each import that
	/// acts on resources.
	resources: Vec<(u32, u64)>,
}

/// Reads an unsigned LEB128 number at `at`.
fn read_uleb(data: &[u8], at: &mut usize) -> u64 {
	let (mut value, mut shift) = (0_u64, 0);
	loop {
		let byte = data[*at];
		*at += 1;
		value |= u64::from(byte & 0x7f) << shift;
		if byte & 0x80 == 0 {
			return value;
		}
		shift += 7;
	}
}

impl<'data> Module<'data> {
	const fn new() -> Self {
		Self {
			code: Vec::new(),
			environment: EnvironmentPlan::new(),
			resources: Vec::new(),
		}
	}

	#[expect(
		clippy::wildcard_enum_match_arm,
		reason = "catch-all for unsupported payloads"
	)]
	fn handle_payload(&mut self, payload: Payload<'data>, types: &mut Types) {
		match payload {
			// `spider.resources`: a count, then (function index, resource mask) pairs, all LEB128
			Payload::CustomSection(section) if section.name() == "spider.resources" => {
				let data = section.data();
				let mut at = 0;
				let count = read_uleb(data, &mut at);
				for _ in 0..count {
					let function = u32::try_from(read_uleb(data, &mut at)).unwrap();
					let mask = read_uleb(data, &mut at);
					self.resources.push((function, mask));
				}
			}
			// `spider.independent`: a count, then the index of each import that acts on no memory, table
			// or global, all LEB128
			Payload::CustomSection(section) if section.name() == "spider.independent" => {
				let data = section.data();
				let mut at = 0;
				let count = read_uleb(data, &mut at);
				let functions = (0..count).map(|_| u32::try_from(read_uleb(data, &mut at)).unwrap());

				types.set_independent(functions.collect());
			}
			Payload::Version { .. }
			| Payload::DataCountSection { .. }
			| Payload::CustomSection(_)
			| Payload::End(_) => {}

			Payload::TypeSection(section) => types.add_sub_types(section),
			Payload::ImportSection(section) => {
				self.environment.imports = imports(section, types);
			}
			Payload::FunctionSection(section) => types.add_functions(section),
			Payload::TableSection(section) => {
				self.environment.tables = tables(section);
			}
			Payload::MemorySection(section) => {
				self.environment.memories = memories(section);
			}
			Payload::TagSection(section) => {
				if section.count() != 0 {
					unimplemented!("`Tag`s are not supported yet");
				}
			}
			Payload::GlobalSection(section) => self.environment.globals = globals(section),
			Payload::ExportSection(section) => {
				self.environment.exports = exports(section);
			}
			Payload::StartSection { func: function, .. } => {
				self.environment.start = Some(function);
			}
			Payload::ElementSection(section) => {
				self.environment.elements = elements(section);
			}
			Payload::DataSection(section) => self.environment.datas = datas(section),

			Payload::CodeSectionStart { count, .. } => {
				self.code.reserve_exact(count.try_into().unwrap());
			}
			Payload::CodeSectionEntry(body) => self.code.push(body),

			payload => unimplemented!("{payload:?}"),
		}
	}

	pub fn load(data: &'data [u8], types: &mut Types) -> Self {
		let mut module = Self::new();
		types.clear();

		for payload in Parser::new(0).parse_all(data).map(Result::unwrap) {
			module.handle_payload(payload, types);
		}

		module.resolve_resources(types);

		module
	}

	/// The resources of every function: an import's as declared, a defined function's the union
	/// of those of the functions it calls (to a fixpoint, so recursion is covered).
	fn resolve_resources(&self, types: &mut Types) {
		if self.resources.is_empty() {
			return;
		}
		let imports = self.environment.imported_count(ImportKind::Function);
		let mut masks = vec![0_u64; imports + self.code.len()];
		for &(function, mask) in &self.resources {
			masks[usize::try_from(function).unwrap()] |= mask;
		}
		let callees: Vec<Vec<usize>> = self
			.code
			.iter()
			.map(|body| {
				body.get_operators_reader()
					.unwrap()
					.into_iter()
					.filter_map(|op| match op.unwrap() {
						Operator::Call { function_index } => {
							Some(usize::try_from(function_index).unwrap())
						}
						_ => None,
					})
					.collect()
			})
			.collect();
		let mut changed = true;
		while changed {
			changed = false;
			for (k, calls) in callees.iter().enumerate() {
				let mask = calls.iter().fold(masks[imports + k], |m, &c| m | masks[c]);
				if mask != masks[imports + k] {
					masks[imports + k] = mask;
					changed = true;
				}
			}
		}
		types.set_resources(masks);
	}
}
