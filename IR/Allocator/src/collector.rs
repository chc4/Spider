//! The interval collector: one walk producing exact value intervals, copy
//! edges, and the per-port arena bindings.

use alloc::{sync::Arc, vec::Vec};
use core::mem;

use parking_lot::Mutex;

use ir_graph::{
	Link, Node, Shape,
	region::{Branch, Function, Match, Repeat, branch, repeat},
};

use crate::{
	arena::{Arena, DEFERRED, Handoff},
	policy::{Effect, Policy},
	value::{self, Value},
};

// [start, end] less the holes, as disjoint start-sorted runs.
fn subtract(start: u32, end: u32, mut holes: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
	holes.sort_unstable();

	let mut runs = Vec::new();
	let mut cursor = start;

	for (low, high) in holes {
		if high < cursor || low > end {
			continue;
		}

		if low > cursor {
			runs.push((cursor, low - 1));
		}

		cursor = cursor.max(high + 1);
	}

	if cursor <= end {
		runs.push((cursor, end));
	}

	if runs.is_empty() {
		runs.push((start, start));
	}

	runs
}

// The literal an integer constant node produces.
fn literal(node: &Node) -> Option<i64> {
	match node {
		Node::I32(value) => Some(i64::from(*value)),
		Node::I64(value) => Some(*value),
		_ => None,
	}
}

/// Collects exact value intervals and copy edges for one emitted function.
pub struct Collector {
	values: Vec<Value>,
	arena: Arena,
	binding_stack: Vec<u32>,
	branch_values: Vec<u32>,
	branch_contents: Vec<u32>,
	copies: Vec<(u32, u32)>,
	nodes_start: usize,
	clock: u32,
	// memory classes: the value each class holds at this point of the walk (its
	// contents, pinned to the class's register), the contents a deferred load read
	// (observed where the load is evaluated), each enclosing repeat's carried
	// contents, and whether the entry contents are still to be minted
	contents: Vec<u32>,
	deferred_loads: Vec<(usize, Link, u32)>,
	// phis: a value, its merge point (one id per match and per repeat) and its incoming
	// values in edge order (a loop carry: seed, then rotation; a match result or merge:
	// one per arm), and each enclosing repeat's phis; only phis of one merge point can be
	// the same value
	phis: Vec<(u32, u32, Vec<u32>)>,
	repeat_phis: Vec<Vec<usize>>,
	// whether the target keeps each output of each enclosing repeat
	kept_carries: Vec<Vec<bool>>,
	merge_points: u32,
	match_points: Vec<u32>,
	// values that hold a constant (a materialized constant, or a memory class's contents
	// stored from one), by its literal: the same value wherever it was written
	literals: Vec<(u32, i64)>,
	// arm-exact liveness: every observation (value, time), and each match's span and its
	// arms' spans (the arms are laid out one after another, but a value whose last use is
	// inside the match is live only in the arms that read it)
	observations: Vec<(u32, u32)>,
	matches: Vec<(u32, u32, Vec<(u32, u32)>)>,
	open_arms: Vec<Vec<(u32, u32)>>,
	carried_contents: Vec<Vec<u32>>,
	contents_pending: bool,
	// handoffs (arena::Handoff) with the memory classes' contents where each happens (a
	// snapshot of `contents`, by its start in `handoff_contents`); each open match's arms
	// (region, snapshot at the arm's end); each open repeat's body region
	handoffs: Vec<HandoffAt>,
	handoff_contents: Vec<u32>,
	open_arm_ends: Vec<Vec<(u32, usize)>>,
	body_regions: Vec<u32>,
}

/// A handoff (its kind, region and port) with its copy's source and destination values and
/// the start of the contents snapshot taken where it happens.
pub struct HandoffAt {
	pub kind: Handoff,
	pub region: u32,
	pub port: u16,
	pub source: u32,
	pub destination: u32,
	pub contents: usize,
}

impl Collector {
	#[must_use]
	pub const fn new() -> Self {
		Self {
			values: Vec::new(),
			arena: Arena::new(),
			binding_stack: Vec::new(),
			branch_values: Vec::new(),
			branch_contents: Vec::new(),
			copies: Vec::new(),
			nodes_start: 0,
			clock: 0,
			contents: Vec::new(),
			deferred_loads: Vec::new(),
			phis: Vec::new(),
			repeat_phis: Vec::new(),
			kept_carries: Vec::new(),
			merge_points: 0,
			match_points: Vec::new(),
			literals: Vec::new(),
			observations: Vec::new(),
			matches: Vec::new(),
			open_arms: Vec::new(),
			carried_contents: Vec::new(),
			contents_pending: false,
			handoffs: Vec::new(),
			handoff_contents: Vec::new(),
			open_arm_ends: Vec::new(),
			body_regions: Vec::new(),
		}
	}

	/// The memory classes' contents now, as a snapshot (its start in `handoff_contents`).
	fn snapshot_contents(&mut self) -> usize {
		let at = self.handoff_contents.len();

		self.handoff_contents.extend_from_slice(&self.contents);
		at
	}

	fn record_handoff(&mut self, kind: Handoff, region: u32, port: usize, source: u32, destination: u32, contents: usize) {
		if self.contents.is_empty() {
			return;
		}
		self.handoffs.push(HandoffAt { kind, region, port: u16::try_from(port).unwrap(), source, destination, contents });
	}

	fn enter_region(&mut self, nodes: &[Node]) -> usize {
		let saved = self.nodes_start;

		self.nodes_start = self.arena.begin_region(nodes);

		saved
	}

	#[track_caller]
	fn read_port(&self, link: Link) -> u32 {
		debug_assert!(
			self.arena.peek(self.nodes_start, link) != DEFERRED,
			"deferred port {}.{} read (region nodes from {})",
			link.0,
			link.1,
			self.nodes_start
		);

		self.arena.read(self.nodes_start, link)
	}

	fn bind_port(&mut self, link: Link, entry: u32) {
		self.arena.bind(self.nodes_start, link, entry);
	}

	fn mint(&mut self, kind: u8) -> u32 {
		debug_assert_ne!(kind, 0, "policies must return nonzero kind masks");

		let id = u32::try_from(self.values.len()).unwrap();

		self.values.push(Value::at(self.clock, kind));

		id
	}

	fn mint_pinned(&mut self, kind: u8, pin: u32) -> u32 {
		let id = u32::try_from(self.values.len()).unwrap();

		self.values.push(Value::pinned(self.clock, kind, pin));

		id
	}

	// The value is live at least until now.
	fn observe_value(&mut self, value: u32) {
		let entry = &mut self.values[usize::try_from(value).unwrap()];

		entry.end = entry.end.max(self.clock);
		self.observations.push((value, self.clock));
	}

	// New contents for class `class` from now: a pinned value, seeded by `source`
	// (a copy into the class) when there is one.
	fn redefine(&mut self, policy: &dyn Policy, class: usize, source: Option<u32>) -> u32 {
		let value = self.mint_pinned(policy.memory_kind(), policy.memory_registers()[class]);

		if let Some(source) = source {
			self.copies.push((source, value));
		}

		self.contents[class] = value;

		value
	}

	fn observe_contents(&mut self) {
		for index in 0..self.contents.len() {
			self.observe_value(self.contents[index]);
		}
	}

	fn observe(&mut self, policy: &dyn Policy, nodes: &[Node], link: Link) {
		let node = &nodes[usize::try_from(link.0).unwrap()];

		// a pass-through port is its one operand: read that, not every source the node
		// passes (a fence joins many, and the chains behind them would be walked again
		// at every use)
		if let Some(operand) = policy.alias(node, link.1) {
			self.observe(policy, nodes, operand);

			return;
		}

		if !policy.should_materialize(node) {
			// a deferred load reads its class where it is evaluated, here
			let start = self.nodes_start;

			if let Some(&(_, _, contents)) = self
				.deferred_loads
				.iter()
				.find(|&&(at_start, at, _)| at_start == start && at == link)
			{
				self.observe_value(contents);
			}

			stacker::maybe_grow(0x1_0000, 0x10_0000, || {
				node.for_each_outer(|operand| self.observe(policy, nodes, operand));
			});

			return;
		}

		// a port aliasing a deferred operand is read where that operand is evaluated
		if self.arena.peek(self.nodes_start, link) == DEFERRED {
			if let Some(operand) = policy.alias(node, link.1) {
				self.observe(policy, nodes, operand);
			}

			return;
		}

		let value = self.read_port(link);

		self.values[usize::try_from(value).unwrap()].end = self.clock;
		self.observations.push((value, self.clock));
	}

	fn observe_sources(&mut self, policy: &dyn Policy, nodes: &[Node], sources: &[Link]) {
		for &source in sources {
			self.observe(policy, nodes, source);
		}
	}

	// Deferral elides only the value port; a live state token on a later port
	// still mints. A hinted port is its own value seeded by a copy from its
	// operand, which coalescing usually collapses.
	fn port_entry(
		&mut self,
		policy: &dyn Policy,
		materialized: bool,
		node: &Node,
		port: u16,
	) -> u32 {
		// a port that is its operand (a pass-through) is that operand's value, not a
		// copy, deferred or not
		if let Some(operand) = policy.alias(node, port) {
			return self.arena.peek(self.nodes_start, operand);
		}

		if !materialized && port == 0 {
			return DEFERRED;
		}

		let value = self.mint(policy.kind(node, port));

		if let Some(literal) = literal(node) {
			self.literals.push((value, literal));
		}

		if let Some(operand) = policy.reuse_hint(node, port) {
			let source = self.read_port(operand);

			self.copies.push((source, value));
		}

		value
	}

	fn emit_ports(&mut self, policy: &dyn Policy, materialized: bool, id: u32, node: &Node) {
		for port in 0..node.result_count() {
			let link = Link(id, port);

			if self.arena.is_bound(self.nodes_start, link) {
				continue;
			}

			let entry = self.port_entry(policy, materialized, node, port);

			self.bind_port(link, entry);
		}
	}

	fn visit_generic(&mut self, policy: &dyn Policy, nodes: &[Node], id: u32, node: &Node) {
		let materialized = policy.should_materialize(node);

		// A deferred node is inlined at its single use, so its operands are observed
		// there; a materialized node reads its operands here at its definition.
		if materialized {
			node.for_each_outer(|link| self.observe(policy, nodes, link));
		}

		// code that sees memory classes reads them here, before it may change them
		let effect = if self.contents.is_empty() { Effect::None } else { policy.effect(node) };

		if let Effect::Clobber { all, classes, .. } = &effect {
			for class in 0..self.contents.len() {
				if *all || classes.contains(&u32::try_from(class).unwrap()) {
					self.observe_value(self.contents[class]);
				}
			}
		}

		self.clock += 1;

		// what the hidden code may change, it changes during the node: the fresh contents
		// come a tick before the node's results, which only exist once it returns
		let effect = if matches!(effect, Effect::Clobber { .. }) {
			self.apply_effect(policy, nodes, id, effect);
			self.clock += 1;
			Effect::None
		} else {
			effect
		};

		self.emit_ports(policy, materialized, id, node);
		self.apply_effect(policy, nodes, id, effect);
		self.clock += 1;
	}

	fn apply_effect(&mut self, policy: &dyn Policy, nodes: &[Node], id: u32, effect: Effect) {
		match effect {
			Effect::None => {}
			Effect::Load(class) => {
				let contents = self.contents[usize::try_from(class).unwrap()];
				let link = Link(id, 0);

				self.observe_value(contents);

				if self.arena.peek(self.nodes_start, link) == DEFERRED {
					self.deferred_loads.push((self.nodes_start, link, contents));
				} else {
					let value = self.read_port(link);

					self.copies.push((contents, value));
				}
			}
			Effect::Store(class, source) => {
				let entry = source
					.map(|link| self.arena.peek(self.nodes_start, link))
					.filter(|&entry| entry != DEFERRED);
				let contents = self.redefine(policy, usize::try_from(class).unwrap(), entry);

				// a constant evaluated at the store: the class holds that literal
				if entry.is_none() {
					if let Some(literal) = source.and_then(|link| literal(&nodes[usize::try_from(link.0).unwrap()])) {
						self.literals.push((contents, literal));
					}
				}
			}
			Effect::Clobber { all, classes, registers } => {
				for class in 0..self.contents.len() {
					if all || classes.contains(&u32::try_from(class).unwrap()) {
						self.redefine(policy, class, None);
					}
				}

				for register in registers {
					self.mint_pinned(u8::MAX, register);
				}
			}
		}
	}

	fn bind_branch_arguments(&mut self, arguments_start: usize, sources_start: usize) {
		for index in arguments_start..sources_start {
			let port = u16::try_from(index - arguments_start).unwrap();

			self.bind_port(Link(Branch::ARGUMENTS_ID, port), self.binding_stack[index]);
		}
	}

	fn record_branch_results(&mut self, results: &branch::Results, sources_start: usize, kept: &[bool]) {
		for (column, (&source, &is_kept)) in results.sources.iter().zip(kept).enumerate() {
			let value = if is_kept { self.read_port(source) } else { value::NONE };

			self.binding_stack[sources_start + column] = value;
			self.branch_values.push(value);
		}
	}

	fn visit_branch(
		&mut self,
		policy: &dyn Policy,
		arc: &Arc<Mutex<Branch>>,
		arguments_start: usize,
		sources_start: usize,
		entry_contents: &[u32],
		kept: &[bool],
	) {
		let guard = arc.lock();
		let saved_nodes = self.enter_region(&guard.nodes);
		let region = self.arena.region_count() - 1;
		let arm_start = self.clock;

		// each arm starts from its own copy of the contents, so a class rewritten in
		// one arm does not stay live (in walk order) across the others; one tick after
		// the contents it copies were last read, so the two never share a time point
		self.clock += 1;

		for (class, &contents) in entry_contents.iter().enumerate() {
			self.redefine(policy, class, Some(contents));
		}

		self.bind_branch_arguments(arguments_start, sources_start);

		// an argument is the parent's value: where it sits in a memory class, the arm may find
		// the class already holding it on entry
		if !self.contents.is_empty() {
			let snapshot = self.handoff_contents.len();

			self.handoff_contents.extend_from_slice(entry_contents);

			for index in arguments_start..sources_start {
				let value = self.binding_stack[index];

				self.record_handoff(Handoff::MatchArgument, region, index - arguments_start, value, value, snapshot);
			}
		}

		self.walk_unbounded(policy, &guard.nodes);
		self.record_branch_results(guard.results(), sources_start, kept);
		self.observe_contents();
		self.branch_contents.extend_from_slice(&self.contents);

		let snapshot = self.snapshot_contents();

		if let Some(arms) = self.open_arm_ends.last_mut() {
			arms.push((region, snapshot));
		}

		let arm_end = self.clock;

		if let Some(arms) = self.open_arms.last_mut() {
			arms.push((arm_start, arm_end));
		}

		drop(guard);

		self.nodes_start = saved_nodes;
	}

	// A pass-through column, where every arm hands the same value, needs no
	// special case: unify folds the port onto that single source outright.
	fn record_branch_handoffs(
		&mut self,
		arm_count: usize,
		result_count: usize,
		column: usize,
		result: u32,
	) {
		let base = self.branch_values.len() - arm_count * result_count;

		for arm in 0..arm_count {
			let source = self.branch_values[base + arm * result_count + column];

			self.copies.push((source, result));

			if let Some(&(region, snapshot)) = self.open_arm_ends.last().and_then(|arms| arms.get(arm)) {
				self.record_handoff(Handoff::BranchResult, region, column, source, result, snapshot);
			}
		}
	}

	fn push_match_arguments(&mut self, matcher: &Match) -> usize {
		let arguments_start = self.binding_stack.len();

		for &argument in &matcher.arguments {
			self.binding_stack.push(self.read_port(argument));
		}

		arguments_start
	}

	fn bind_match_results(
		&mut self,
		policy: &dyn Policy,
		nodes: &[Node],
		id: u32,
		matcher: &Match,
		kept: &[bool],
	) {
		let node = &nodes[usize::try_from(id).unwrap()];
		let result_count = usize::from(matcher.result_count());
		let arm_count = matcher.branches.len();

		// The branches left their per-arm column values atop `branch_values`.
		let branch_values_start = self.branch_values.len() - arm_count * result_count;

		for column in 0..result_count {
			let port = u16::try_from(column).unwrap();
			let result = self.mint(policy.kind(node, port));

			self.bind_port(Link(id, port), result);

			if !kept[column] {
				continue;
			}

			let incoming = (0..arm_count)
				.map(|arm| self.branch_values[branch_values_start + arm * result_count + column])
				.collect();

			let point = *self.match_points.last().unwrap();

			self.phis.push((result, point, incoming));
			self.record_branch_handoffs(arm_count, result_count, column, result);
		}

		self.branch_values.truncate(branch_values_start);
	}

	fn visit_match(
		&mut self,
		policy: &dyn Policy,
		nodes: &[Node],
		id: u32,
		arc: &Arc<Mutex<Match>>,
	) {
		let matcher = arc.lock();

		self.observe(policy, nodes, matcher.condition);
		self.clock += 1;

		let arguments_start = self.push_match_arguments(&matcher);
		let sources_start = self.binding_stack.len();

		self.binding_stack.resize(
			sources_start + usize::from(matcher.result_count()),
			value::NONE,
		);

		let node = &nodes[usize::try_from(id).unwrap()];
		let kept: Vec<bool> = (0..matcher.result_count()).map(|port| policy.keeps_output(node, port)).collect();
		let entry_contents = self.contents.clone();
		let contents_start = self.branch_contents.len();

		self.match_points.push(self.merge_points);
		self.merge_points += 1;

		let match_start = self.clock;

		self.open_arms.push(Vec::new());
		self.open_arm_ends.push(Vec::new());

		self.observe_contents();

		for branch in &matcher.branches {
			self.visit_branch(policy, branch, arguments_start, sources_start, &entry_contents, &kept);
		}

		// the arms' final contents were read at this time: with memory classes, results
		// start after it, so a result can share a class's register with a merge
		if !self.contents.is_empty() {
			self.clock += 1;
		}

		self.bind_match_results(policy, nodes, id, &matcher, &kept);
		self.open_arm_ends.pop();
		self.merge_contents(policy, contents_start, matcher.branches.len());
		self.match_points.pop();

		let arms = self.open_arms.pop().unwrap_or_default();

		self.matches.push((match_start, self.clock, arms));
		self.clock += 1;

		drop(matcher);

		self.binding_stack.truncate(arguments_start);
	}

	// After a match each class holds what its arm left: a merge, like a result.
	fn merge_contents(&mut self, policy: &dyn Policy, contents_start: usize, arms: usize) {
		let classes = self.contents.len();

		// the arms' final contents were read at this time: the merge starts after it
		self.clock += 1;

		for class in 0..classes {
			let merged = self.redefine(policy, class, None);
			let mut incoming = Vec::with_capacity(arms);

			for arm in 0..arms {
				let source = self.branch_contents[contents_start + arm * classes + class];

				self.copies.push((source, merged));
				incoming.push(source);
			}

			let point = *self.match_points.last().unwrap();

			self.phis.push((merged, point, incoming));
		}

		self.branch_contents.truncate(contents_start);
	}

	// Each carry is seeded by a copy edge from its outer source. An invariant
	// carry needs no special case: the seed stays its only source, so unify
	// folds the carry onto it.
	fn mint_repeat_carries(&mut self, policy: &dyn Policy, node: &Node, repeat: &Repeat) {
		// the body is the next region to begin; the contents are those on entry
		let body = self.arena.region_count();
		let snapshot = if self.contents.is_empty() { 0 } else { self.snapshot_contents() };

		for (port, &seed) in (0_u16..).zip(&repeat.arguments) {
			let carry = self.mint(policy.kind(node, port));

			if !policy.keeps_output(node, port) {
				self.binding_stack.push(carry);
				self.phis.push((carry, self.merge_points, Vec::new()));

				continue;
			}

			let source = self.read_port(seed);

			self.copies.push((source, carry));
			self.record_handoff(Handoff::LoopSeed, body, usize::from(port), source, carry, snapshot);
			self.binding_stack.push(carry);
			self.phis.push((carry, self.merge_points, alloc::vec![source]));
		}
	}

	fn bind_repeat_carries(&mut self, node_id: u32, carries_start: usize, carry_count: usize) {
		for index in 0..carry_count {
			let port = u16::try_from(index).unwrap();

			self.bind_port(
				Link(node_id, port),
				self.binding_stack[carries_start + index],
			);
		}
	}

	fn visit_repeat(
		&mut self,
		policy: &dyn Policy,
		nodes: &[Node],
		id: u32,
		arc: &Arc<Mutex<Repeat>>,
	) {
		let guard = arc.lock();
		let node = &nodes[usize::try_from(id).unwrap()];
		let carries_start = self.binding_stack.len();
		let carry_count = guard.arguments.len();

		self.observe_sources(policy, nodes, &guard.arguments);
		self.observe_contents();
		self.clock += 1;
		let phis_start = self.phis.len();

		// one merge point for the repeat's value carries and its carried contents
		self.mint_repeat_carries(policy, node, &guard);

		// each class is carried like a loop value: seeded by the contents on entry,
		// rotated from what the body leaves
		let carried: Vec<u32> = (0..self.contents.len())
			.map(|class| {
				let entry = self.contents[class];
				let carry = self.redefine(policy, class, Some(entry));

				self.phis.push((carry, self.merge_points, alloc::vec![entry]));

				carry
			})
			.collect();

		self.carried_contents.push(carried);
		self.repeat_phis.push((phis_start..self.phis.len()).collect());
		self.kept_carries.push((0..guard.result_count()).map(|port| policy.keeps_output(node, port)).collect());
		self.merge_points += 1;
		self.clock += 1;

		let saved_nodes = self.enter_region(&guard.nodes);

		self.body_regions.push(self.arena.region_count() - 1);
		self.bind_repeat_carries(Repeat::ARGUMENTS_ID, carries_start, carry_count);
		self.walk_unbounded(policy, &guard.nodes);
		self.body_regions.pop();
		self.carried_contents.pop();
		self.repeat_phis.pop();
		self.kept_carries.pop();

		drop(guard);

		self.nodes_start = saved_nodes;

		// `record_repeat_rotation` overwrote each carry slot with its rotation source,
		// so binding the output ports here gives them the values the loop carries out.
		self.bind_repeat_carries(id, carries_start, carry_count);
		self.binding_stack.truncate(carries_start);
	}

	fn record_repeat_rotation(&mut self, sources: &[Link], kept: &[bool]) {
		let carries_base = self.binding_stack.len() - sources.len();
		let body = self.body_regions.last().copied();
		let snapshot = if self.contents.is_empty() { 0 } else { self.snapshot_contents() };

		for (index, (&source, &is_kept)) in sources.iter().zip(kept).enumerate() {
			if !is_kept {
				continue;
			}

			let carry = self.binding_stack[carries_base + index];
			let producer = self.read_port(source);

			self.copies.push((producer, carry));

			if let Some(body) = body {
				self.record_handoff(Handoff::LoopNext, body, index, producer, carry, snapshot);
			}
			self.binding_stack[carries_base + index] = producer;

			if let Some(&phi) = self.repeat_phis.last().and_then(|phis| phis.get(index)) {
				self.phis[phi].2.push(producer);
			}
		}
	}

	// A carry's interval ends at its last read, so by the rotation a later value
	// may hold its register. This is sound because the rotation is one parallel
	// copy, only carries cross iterations, and the emitted break precedes the
	// rotation, so exit paths never see its clobbers.
	fn visit_repeat_results(
		&mut self,
		policy: &dyn Policy,
		nodes: &[Node],
		results: &repeat::Results,
	) {
		self.observe(policy, nodes, results.condition);
		self.observe_sources(policy, nodes, &results.sources);
		let kept = self.kept_carries.last().cloned().expect("a repeat's results are in a repeat");

		self.record_repeat_rotation(&results.sources, &kept);

		// the body's final contents rotate into the carried contents; after the loop
		// the classes hold those final contents
		self.observe_contents();

		if let Some(carried) = self.carried_contents.last() {
			let values = self.repeat_phis.last().map_or(0, |phis| phis.len() - carried.len());

			for (class, &carry) in carried.iter().enumerate() {
				self.copies.push((self.contents[class], carry));

				if let Some(&phi) = self.repeat_phis.last().and_then(|phis| phis.get(values + class)) {
					self.phis[phi].2.push(self.contents[class]);
				}
			}
		}

		self.clock += 2;
	}

	fn walk_unbounded(&mut self, policy: &dyn Policy, nodes: &[Node]) {
		stacker::maybe_grow(0x1_0000, 0x10_0000, || self.walk(policy, nodes));
	}

	fn walk(&mut self, policy: &dyn Policy, nodes: &[Node]) {
		for (id, node) in nodes.iter().enumerate() {
			let id = u32::try_from(id).unwrap();

			self.visit(policy, nodes, id, node);
		}
	}

	fn visit(&mut self, policy: &dyn Policy, nodes: &[Node], id: u32, node: &Node) {
		if self.contents_pending && id == 1 {
			// the function's first values are its argument ports (the sweeper pins them
			// by index), so the classes' entry contents come right after them
			self.contents_pending = false;
			self.contents = policy.memory_registers().iter().map(|_| value::NONE).collect();

			for class in 0..self.contents.len() {
				self.redefine(policy, class, None);
			}
		}

		match node.shape() {
			// A nested function produces its closure as an ordinary value here; its
			// body is a separate allocation scope the emitter walks on its own.
			Shape::Plain | Shape::Function(_) => self.visit_generic(policy, nodes, id, node),
			Shape::Match(arc) => self.visit_match(policy, nodes, id, arc),
			Shape::Repeat(arc) => self.visit_repeat(policy, nodes, id, arc),
			Shape::BranchResults(results) => {
				self.observe_sources(policy, nodes, &results.sources);
				self.clock += 2;
			}
			Shape::RepeatResults(results) => self.visit_repeat_results(policy, nodes, results),
		}
	}

	pub fn values(&self) -> &[Value] {
		&self.values
	}

	/// Each value's footprint as disjoint, start-sorted runs: its interval, less the arms
	/// (or the ends of arms) of a match where it is dead because its last use is inside
	/// that match and the arm no longer reads it.
	pub fn footprints(&self) -> Vec<Vec<(u32, u32)>> {
		let mut seen: Vec<Vec<u32>> = alloc::vec![Vec::new(); self.values.len()];

		for &(value, time) in &self.observations {
			seen[usize::try_from(value).unwrap()].push(time);
		}

		self.values
			.iter()
			.enumerate()
			.map(|(id, value)| {
				let times = &seen[id];
				let mut holes: Vec<(u32, u32)> = Vec::new();

				for (start, end, arms) in &self.matches {
					if !(value.start < *start && value.end <= *end && value.end >= *start) {
						continue;
					}

					for &(arm_start, arm_end) in arms {
						if arm_start > value.end {
							continue;
						}

						match times.iter().filter(|&&t| t >= arm_start && t <= arm_end).max() {
							None => holes.push((arm_start, arm_end)),
							Some(&last) if last < arm_end => holes.push((last + 1, arm_end)),
							Some(_) => {}
						}
					}
				}

				subtract(value.start, value.end, holes)
			})
			.collect()
	}

	pub fn literals(&self) -> &[(u32, i64)] {
		&self.literals
	}

	pub fn phis(&self) -> &[(u32, u32, Vec<u32>)] {
		&self.phis
	}

	pub fn copies(&self) -> &[(u32, u32)] {
		&self.copies
	}

	pub fn handoffs(&self) -> &[HandoffAt] {
		&self.handoffs
	}

	pub fn handoff_contents(&self) -> &[u32] {
		&self.handoff_contents
	}

	// Each emitted function keeps its own arena because a parent reads its arena
	// while a nested function is being emitted.
	pub fn resolve(&mut self, assignments: &[u32]) -> (Arena, u32) {
		let peak = self
			.arena
			.resolve_entries(|raw| assignments[usize::try_from(raw).unwrap()]);

		(mem::take(&mut self.arena), peak)
	}

	fn parameters_pin_to_argument_ports(&self, nodes: &[Node]) -> bool {
		let arguments = &nodes[Function::ARGUMENTS_ID as usize];

		(0..arguments.result_count()).all(|port| {
			self.arena.register(0, Link(Function::ARGUMENTS_ID, port)) == u32::from(port)
		})
	}

	fn reset(&mut self) {
		self.values.clear();
		self.arena.clear();
		self.binding_stack.clear();
		self.branch_values.clear();
		self.copies.clear();
		self.nodes_start = 0;
		self.clock = 0;
		self.contents.clear();
		self.deferred_loads.clear();
		self.handoffs.clear();
		self.handoff_contents.clear();
		self.open_arm_ends.clear();
		self.body_regions.clear();
		self.phis.clear();
		self.repeat_phis.clear();
		self.kept_carries.clear();
		self.merge_points = 0;
		self.match_points.clear();
		self.literals.clear();
		self.observations.clear();
		self.matches.clear();
		self.open_arms.clear();
		self.carried_contents.clear();
		self.branch_contents.clear();
		self.contents_pending = false;
	}

	pub fn run(&mut self, policy: &dyn Policy, nodes: &[Node]) {
		self.reset();
		self.contents_pending = !policy.memory_registers().is_empty();

		self.enter_region(nodes);
		self.walk_unbounded(policy, nodes);

		// memory classes outlive the function: their contents are live to its end
		self.clock += 1;
		self.observe_contents();

		debug_assert!(
			self.parameters_pin_to_argument_ports(nodes),
			"the sweeper pins the first values to registers, so they must be the argument ports"
		);
	}
}
