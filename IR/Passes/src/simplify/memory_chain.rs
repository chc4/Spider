//! Load forwarding (from stores and earlier loads, within a region, into and out of match branches, and
//! out of loops)
//! and dead-store elimination along a memory's fence chain.
//!
//! The WebAssembly lifter emits every access as
//!
//! ```text
//! buffer  = MutableGet(Extract(memory, CONTENT))
//! access  = MemoryLoad(buffer, offset) | MemoryStore(buffer, offset, value)
//! memory' = Fence(memory, buffer.state, access.state)
//! ```
//!
//! so consecutive accesses never consume each other's output and the adjacent-store ISLE
//! rule (`forward-i32-load-from-store`) cannot match them. These passes walk the chain
//! instead: a memory value flows through one port of each fence, and the fence's other
//! sources are the operations ordered at that point.
//!
//! `Fence` here is the lifter's state-token join (`fence_state`): it orders its sources
//! within one thread and publishes nothing. Spider has no shared memories or atomics; if
//! they are added, atomic accesses and `atomic.fence` must lower to their own node kinds
//! (which these walks treat as opaque) rather than to `Node::Fence`.
//!
//! Soundness rests on two checks at every step: each access to the memory value being
//! examined must be ordered by the fence being inspected (otherwise the walk stops), and
//! every fence sibling must be understood — a buffer read, or a load or store of the same
//! memory value at a constant offset. Anything else (a call, a cell write, a region
//! boundary, an access at an unknown offset or of another memory value) stops the walk.
//!
//! A call that takes a memory is a step of its chain too, which the walks pass when the call's effects
//! leave the bytes alone.

use alloc::{
	collections::{BTreeMap, BTreeSet},
	sync::Arc,
};
use core::{iter, mem, ops::Range};

use hashbrown::HashMap;
use parking_lot::Mutex;
use ir_graph::{
	Link, Node, Region,
	region::{Branch, Match, Repeat},
	operation::{
		Extract, Fence, Identity, LoadType, Location, MemoryLoad, MemoryStore, MutableGet, StoreType,
		integer::{BinaryOperation, BinaryOperator, Type},
	},
	tracer::identity_source,
};

use super::known_bits::Simplified;
use crate::normalize::TopologicalCompactor;

const WALK_LIMIT: usize = 4096;

/// A load or store resolved to its memory value, buffer read and constant byte range.
#[derive(Clone, Copy)]
struct Access {
	memory: Link,
	buffer: u32,
	field: u32,
	offset: i64,
	width: i64,
}

impl Access {
	const fn overlaps(&self, other: &Self) -> bool {
		self.offset < other.offset + other.width && other.offset < self.offset + self.width
	}

	const fn bytes(&self) -> Range<i64> {
		self.offset..self.offset + self.width
	}

	const fn same_bytes(&self, other: &Self) -> bool {
		self.offset == other.offset && self.width == other.width
	}
}

fn index(id: u32) -> usize {
	usize::try_from(id).unwrap()
}

fn node_at(nodes: &[Node], link: Link) -> &Node {
	&nodes[index(link.0)]
}

fn constant(nodes: &[Node], link: Link) -> Option<i64> {
	let node = node_at(nodes, identity_source(nodes, link));
	if let &Node::I32(value) = node {
		return Some(i64::from(value.cast_unsigned()));
	}
	if let &Node::I64(value) = node {
		return Some(value);
	}
	None
}

/// The memory value, field and buffer read behind `MutableGet(Extract(memory, field)).0`.
fn buffer_source(nodes: &[Node], reference: Link) -> Option<(Link, u32, u32)> {
	let buffer = identity_source(nodes, reference);
	let Node::MutableGet(get) = node_at(nodes, buffer) else {
		return None;
	};
	if buffer.1 != 0 {
		return None;
	}
	let Node::Extract(extract) = node_at(nodes, identity_source(nodes, get.source)) else {
		return None;
	};
	Some((identity_source(nodes, extract.source), extract.index, buffer.0))
}

fn resolve(nodes: &[Node], reference: Link, offset: Link, width: i64) -> Option<Access> {
	let (memory, field, buffer) = buffer_source(nodes, reference)?;
	Some(Access {
		memory,
		buffer,
		field,
		offset: constant(nodes, offset)?,
		width,
	})
}

/// The bytes a load reads and the mask a forwarded value needs.
const fn load_width(kind: LoadType) -> Option<(i64, Option<i32>)> {
	match kind {
		LoadType::I32_U8 => Some((1, Some(0xff))),
		LoadType::I32_U16 => Some((2, Some(0xffff))),
		LoadType::I32 => Some((4, None)),
		LoadType::I32_S8
		| LoadType::I32_S16
		| LoadType::I64_S8
		| LoadType::I64_U8
		| LoadType::I64_S16
		| LoadType::I64_U16
		| LoadType::I64_S32
		| LoadType::I64_U32
		| LoadType::I64
		| LoadType::F32
		| LoadType::F64 => None,
	}
}

const fn store_width(kind: StoreType) -> Option<i64> {
	match kind {
		StoreType::I32_I8 => Some(1),
		StoreType::I32_I16 => Some(2),
		StoreType::I32 => Some(4),
		StoreType::I64_I8
		| StoreType::I64_I16
		| StoreType::I64_I32
		| StoreType::I64
		| StoreType::F32
		| StoreType::F64 => None,
	}
}

enum Kind {
	Load(Option<i32>),
	Store,
}

fn access_of(nodes: &[Node], id: usize) -> Option<(Access, Kind)> {
	if let Node::MemoryLoad(MemoryLoad { source, kind }) = &nodes[id] {
		let (width, mask) = load_width(*kind)?;
		return Some((resolve(nodes, source.reference, source.offset, width)?, Kind::Load(mask)));
	}
	if let Node::MemoryStore(MemoryStore { destination, kind, .. }) = &nodes[id] {
		let width = store_width(*kind)?;
		return Some((resolve(nodes, destination.reference, destination.offset, width)?, Kind::Store));
	}
	None
}

/// The buffer reference and state port of any load or store node.
const fn access_reference(node: &Node) -> Option<(Link, u16)> {
	if let Node::MemoryLoad(load) = node {
		return Some((load.source.reference, MemoryLoad::STATE_PORT));
	}
	if let Node::MemoryStore(store) = node {
		return Some((store.destination.reference, MemoryStore::STATE_PORT));
	}
	None
}

/// Every live load/store node's state link, grouped by the memory value it accesses. Accesses the
/// passes cannot resolve (non-constant offset, other widths) are recorded too, so they still
/// block the walks.
fn accesses_by_memory(nodes: &[Node]) -> HashMap<Link, Vec<Link>> {
	let mut map: HashMap<Link, Vec<Link>> = HashMap::new();
	for ((id, node), is_live) in nodes.iter().enumerate().zip(live_nodes(nodes)) {
		let Some((reference, state_port)) = access_reference(node).filter(|_| is_live) else {
			continue;
		};
		let Some((memory, _, _)) = buffer_source(nodes, reference) else {
			continue;
		};
		map.entry(memory)
			.or_default()
			.push(Link(u32::try_from(id).unwrap(), state_port));
	}
	map
}

/// The stores among them. A load that nothing orders leaves the bytes as they are.
fn stores_by_memory(nodes: &[Node]) -> HashMap<Link, Vec<Link>> {
	let mut accesses = accesses_by_memory(nodes);
	accesses.retain(|_, states| {
		states.retain(|state| matches!(nodes[index(state.0)], Node::MemoryStore(_)));
		!states.is_empty()
	});
	accesses
}

/// What one fence sibling means for `target` on memory value `memory`.
enum Sibling {
	/// A buffer read, a load, or a store to disjoint bytes of the same memory value.
	Transparent,
	/// A load overlapping the target bytes.
	Reads,
	/// A load of exactly the target bytes (same width, so the same kind).
	Same(u32),
	/// A store to exactly the target bytes.
	Writes(u32),
	/// Anything else.
	Opaque,
}

fn classify(nodes: &[Node], link: Link, memory: Link, target: &Access) -> Sibling {
	let link = identity_source(nodes, link);
	let id = index(link.0);
	if matches!(nodes[id], Node::MutableGet(_)) && link.1 == 1 {
		return Sibling::Transparent;
	}
	let is_state = access_reference(&nodes[id]).is_some_and(|(_, state_port)| link.1 == state_port);
	if !is_state {
		return Sibling::Opaque;
	}
	let Some((other, kind)) = access_of(nodes, id) else {
		return Sibling::Opaque;
	};
	if other.memory != memory || other.field != target.field {
		return Sibling::Opaque;
	}
	match kind {
		Kind::Load(_) if other.same_bytes(target) => Sibling::Same(link.0),
		Kind::Load(_) if other.overlaps(target) => Sibling::Reads,
		Kind::Store if other.same_bytes(target) => Sibling::Writes(link.0),
		Kind::Store if other.overlaps(target) => Sibling::Opaque,
		Kind::Load(_) | Kind::Store => Sibling::Transparent,
	}
}

/// Every access to `memory` must be a source of `fence` (be ordered by it).
fn all_ordered_by(nodes: &[Node], accesses: &HashMap<Link, Vec<Link>>, memory: Link, fence: &[Link]) -> bool {
	// compare raw links too: an access already rewritten by this pass run is an identity now,
	// but the fence still names its original state port
	accesses.get(&memory).is_none_or(|states| {
		states.iter().all(|state| {
			fence
				.iter()
				.any(|source| source == state || identity_source(nodes, *source) == *state)
		})
	})
}

fn fence_sources(nodes: &[Node], link: Link) -> Option<Vec<Link>> {
	let Node::Fence(fence) = node_at(nodes, link) else {
		return None;
	};
	Some((0..fence.sources.len()).map(|slot| fence.sources[slot]).collect())
}

/// Where a load's bytes were last defined on its chain.
enum Source {
	/// A store of exactly those bytes; its value needs the load's mask.
	Store(u32),
	/// A load of exactly those bytes; its value is already the load's result.
	Load(u32),
}

/// The outcome of walking a memory chain back from an access.
enum Walk {
	/// The most recent definition of the bytes.
	Found(Source),
	/// The chain reached this region's argument port with nothing that touched the bytes.
	Boundary(u16),
	/// The chain reached this output of a match or a loop with nothing that touched the bytes.
	Output(Link),
	/// Something the walk does not understand.
	Unknown,
}

fn walk_back(nodes: &[Node], stores: &HashMap<Link, Vec<Link>>, access: &Access) -> Walk {
	// `current` is the memory value the access reads: a fence output port
	let mut current = access.memory;
	for _ in 0..WALK_LIMIT {
		if current.0 == Branch::ARGUMENTS_ID && matches!(node_at(nodes, current), Node::BranchArguments(_) | Node::RepeatArguments(_)) {
			return Walk::Boundary(current.1);
		}
		if matches!(node_at(nodes, current), Node::Match(_) | Node::Repeat(_)) {
			return Walk::Output(current);
		}
		if let Node::Apply(apply) = node_at(nodes, current) {
			let Some((reach, slot, _)) = apply.memories().find(|&(_, _, port)| port == current.1) else {
				return Walk::Unknown;
			};
			let previous = identity_source(nodes, apply.arguments[slot]);
			// a store that the call does not come after may come before what takes its memory
			if stores.contains_key(&previous) || apply.may_reach(&reach.writes, &access.bytes(), |link| constant(nodes, link)) {
				return Walk::Unknown;
			}
			current = previous;
			continue;
		}
		let Some(sources) = fence_sources(nodes, current) else {
			return Walk::Unknown;
		};
		let port = usize::from(current.1);
		let previous = identity_source(nodes, sources[port]);
		if !all_ordered_by(nodes, stores, previous, &sources) {
			return Walk::Unknown;
		}
		let mut found = None;
		for (slot, &sibling) in sources.iter().enumerate() {
			if slot == port {
				continue;
			}
			let source = match classify(nodes, sibling, previous, access) {
				Sibling::Transparent | Sibling::Reads => continue,
				Sibling::Writes(store) => Source::Store(store),
				Sibling::Same(load) => Source::Load(load),
				Sibling::Opaque => return Walk::Unknown,
			};
			// two definitions joined by one fence are unordered
			if found.replace(source).is_some() {
				return Walk::Unknown;
			}
		}
		if let Some(source) = found {
			return Walk::Found(source);
		}
		current = previous;
	}
	Walk::Unknown
}

/// The value a load of the bytes would produce, added to `nodes` if it needs masking.
fn materialize(nodes: &mut Vec<Node>, source: &Source, mask: Option<i32>) -> Option<Link> {
	match *source {
		Source::Load(load) => Some(Link(load, 0)),
		Source::Store(store) => {
			let Node::MemoryStore(store) = &nodes[index(store)] else {
				return None;
			};
			let stored = store.source;
			Some(mask.map_or(stored, |mask| masked_value(nodes, stored, mask)))
		}
	}
}

/// The load's replacement: the forwarded value, and its buffer read's ordering as state.
fn forwarded(value: Link, buffer: u32) -> Node {
	Node::Identity(Identity {
		sources: [value, Link(buffer, 1)].into_iter().collect(),
	})
}

/// Forwards each load from the most recent store or load of the same bytes on its chain.
///
/// # Panics
///
/// Panics if a node index does not fit in `u32`, which the graph never produces.
#[must_use = "propagate whether this pass changed the graph"]
pub fn forward_loads(nodes: &mut Vec<Node>) -> bool {
	let stores = stores_by_memory(nodes);
	let mut changed = false;
	for id in 0..nodes.len() {
		let Some((access, Kind::Load(mask))) = access_of(nodes, id) else {
			continue;
		};
		let Walk::Found(source) = walk_back(nodes, &stores, &access) else {
			continue;
		};
		let Some(value) = materialize(nodes, &source, mask) else {
			continue;
		};
		nodes[id] = forwarded(value, access.buffer);
		changed = true;
	}
	changed
}

/// Where the bytes at the end of a chain were last defined, through the matches and loops on the way.
enum Origin {
	/// In this region.
	Here(Source),
	/// Before it: the bytes are as they came in at this argument.
	Argument(u16),
	/// In the branches of a match, or before it.
	Match {
		id: u32,
		/// The origin in each branch.
		branches: Vec<Origin>,
		/// The origin in this region of each argument that a branch's origin is.
		arguments: BTreeMap<u16, Origin>,
	},
	/// In a loop, or before it.
	Loop {
		id: u32,
		/// The origin in a round. The last round leaves the bytes.
		round: Box<Origin>,
		/// The argument that is the memory and the origin before the loop, when a round may leave the
		/// bytes as they were.
		before: Option<(u16, Box<Origin>)>,
	},
}

impl Origin {
	/// Whether the bytes are defined in this region on every path.
	fn is_of_region(&self) -> bool {
		let mut ports = BTreeSet::new();
		self.add_arguments(&mut ports);
		ports.is_empty()
	}

	/// Adds the arguments of this region that the bytes may come in at.
	fn add_arguments(&self, ports: &mut BTreeSet<u16>) {
		match self {
			Self::Here(_) => {}
			Self::Argument(port) => {
				ports.insert(*port);
			}
			Self::Match { arguments, .. } => arguments.values().for_each(|origin| origin.add_arguments(ports)),
			Self::Loop { before, .. } => before.iter().for_each(|(_, origin)| origin.add_arguments(ports)),
		}
	}
}

/// The origin of the bytes of `access`, when every path to it has one.
fn origin(nodes: &[Node], stores: &HashMap<Link, Vec<Link>>, access: &Access) -> Option<Origin> {
	match walk_back(nodes, stores, access) {
		Walk::Found(source) => Some(Origin::Here(source)),
		Walk::Boundary(port) => Some(Origin::Argument(port)),
		Walk::Output(output) => stacker::maybe_grow(0x1_0000, 0x10_0000, || match node_at(nodes, output) {
			Node::Match(matcher) => origin_in_match(nodes, stores, access, &matcher.lock(), output),
			Node::Repeat(repeat) => origin_in_loop(nodes, stores, access, &repeat.lock(), output),
			_ => None,
		}),
		Walk::Unknown => None,
	}
}

/// The origin of the bytes of `access` in the memory that a region hands on as `memory`.
fn handed_on(nodes: &[Node], stores: &HashMap<Link, Vec<Link>>, access: &Access, memory: Link) -> Option<Origin> {
	let memory = identity_source(nodes, memory);
	// nothing orders a store to the memory value itself before what takes it
	if stores.contains_key(&memory) {
		return None;
	}
	origin(nodes, stores, &Access { memory, ..*access })
}

fn origin_in_match(nodes: &[Node], stores: &HashMap<Link, Vec<Link>>, access: &Access, matcher: &Match, output: Link) -> Option<Origin> {
	let mut ports = BTreeSet::new();
	let branches = matcher
		.branches
		.iter()
		.map(|branch| {
			let branch = branch.lock();
			let memory = branch.results().sources[usize::from(output.1)];
			let origin = handed_on(&branch.nodes, &stores_by_memory(&branch.nodes), access, memory)?;
			origin.add_arguments(&mut ports);
			Some(origin)
		})
		.collect::<Option<Vec<_>>>()?;
	let arguments = ports
		.into_iter()
		.map(|port| Some((port, handed_on(nodes, stores, access, matcher.arguments[usize::from(port)])?)))
		.collect::<Option<BTreeMap<_, _>>>()?;
	// The branches all leave the bytes as they were.
	if let [Origin::Argument(port), others @ ..] = &branches[..]
		&& others.iter().all(|other| matches!(other, Origin::Argument(other) if other == port))
	{
		return arguments.into_values().next();
	}
	Some(Origin::Match { id: output.0, branches, arguments })
}

fn origin_in_loop(nodes: &[Node], stores: &HashMap<Link, Vec<Link>>, access: &Access, repeat: &Repeat, output: Link) -> Option<Origin> {
	let memory = repeat.results().sources[usize::from(output.1)];
	let round = handed_on(&repeat.nodes, &stores_by_memory(&repeat.nodes), access, memory)?;
	let mut ports = BTreeSet::new();
	round.add_arguments(&mut ports);
	let Some(port) = ports.pop_first() else {
		return Some(Origin::Loop { id: output.0, round: Box::new(round), before: None });
	};
	// What another argument holds is not what the round before left in this one.
	if port != output.1 || !ports.is_empty() {
		return None;
	}
	let before = handed_on(nodes, stores, access, repeat.arguments[usize::from(port)])?;
	if matches!(round, Origin::Argument(_)) {
		return Some(before);
	}
	Some(Origin::Loop { id: output.0, round: Box::new(round), before: Some((port, Box::new(before))) })
}

/// A value that holds the bytes, and whether a load of them would clear bits of it.
#[derive(Clone, Copy)]
struct Held {
	value: Link,
	unmasked: bool,
}

/// Makes the bytes of `origin` a value of its region, given those of the region's arguments.
fn hold(nodes: &mut Vec<Node>, origin: &Origin, arguments: &BTreeMap<u16, Held>, mask: Option<i32>) -> Held {
	match origin {
		Origin::Here(Source::Load(load)) => Held { value: Link(*load, 0), unmasked: false },
		Origin::Here(Source::Store(store)) => {
			let Node::MemoryStore(store) = &nodes[index(*store)] else {
				unreachable!("the walk found a store")
			};
			Held { value: store.source, unmasked: mask.is_some() }
		}
		Origin::Argument(port) => arguments[port],
		Origin::Match { id, branches, arguments: outside } => {
			let outside: Vec<(u16, Held)> =
				outside.iter().map(|(port, origin)| (*port, hold(nodes, origin, arguments, mask))).collect();
			let Node::Match(matcher) = &nodes[index(*id)] else {
				unreachable!("the walk found a match")
			};
			let matcher = Arc::clone(matcher);
			let mut matcher = matcher.lock();
			let output = matcher.result_count();
			let mut inside = BTreeMap::new();
			for (port, held) in outside {
				let value = Link(Branch::ARGUMENTS_ID, matcher.argument_count());
				matcher.arguments.push(held.value);
				inside.insert(port, Held { value, ..held });
			}
			let argument_count = matcher.argument_count();
			for (branch, origin) in matcher.branches.iter().zip(branches) {
				let mut branch = branch.lock();
				branch.set_argument_count(argument_count);
				let held = hold(&mut branch.nodes, origin, &inside, mask);
				let value = held.masked(&mut branch.nodes, mask);
				branch.results_mut().sources.push(value);
			}
			Held { value: Link(*id, output), unmasked: false }
		}
		Origin::Loop { id, round, before } => {
			let before = before.as_ref().map(|(port, origin)| (*port, hold(nodes, origin, arguments, mask)));
			let Node::Repeat(repeat) = &nodes[index(*id)] else {
				unreachable!("the walk found a loop")
			};
			let repeat = Arc::clone(repeat);
			let mut repeat = repeat.lock();
			let output = repeat.result_count();
			// Without an origin before the loop, no round reads what it starts with.
			let initial = before.map_or_else(|| add_before_results(nodes, |nodes| Node::add_i32_into(nodes, 0)), |(_, held)| held.value);
			repeat.arguments.push(initial);
			repeat.set_argument_count(output + 1);
			let inside = before.map(|(port, held)| (port, Held { value: Link(Repeat::ARGUMENTS_ID, output), ..held })).into_iter().collect();
			let held = hold(&mut repeat.nodes, round, &inside, mask);
			repeat.results_mut().sources.push(held.value);
			Held { value: Link(*id, output), unmasked: held.unmasked || before.is_some_and(|(_, held)| held.unmasked) }
		}
	}
}

impl Held {
	/// What a load of the bytes gives.
	fn masked(&self, nodes: &mut Vec<Node>, mask: Option<i32>) -> Link {
		match mask {
			Some(mask) if self.unmasked => add_before_results(nodes, |nodes| masked_value(nodes, self.value, mask)),
			_ => self.value,
		}
	}
}

/// Adds nodes to a region, whose results stay its last node.
fn add_before_results(nodes: &mut Vec<Node>, add: impl FnOnce(&mut Vec<Node>) -> Link) -> Link {
	let results = nodes.pop_if(|node| matches!(node, Node::FunctionResults(_) | Node::BranchResults(_) | Node::RepeatResults(_)));
	let added = add(nodes);
	nodes.extend(results);
	added
}

fn masked_value(nodes: &mut Vec<Node>, value: Link, mask: i32) -> Link {
	let mask = Node::add_i32_into(nodes, mask);
	BinaryOperation::add_into(nodes, value, mask, Type::I32, BinaryOperator::And)
}

/// Forwards each load of bytes that every path through the matches and loops before it defines. The value
/// becomes an output of the match or the loop, as if each branch or round had returned what it left in
/// memory.
///
/// # Panics
///
/// Panics if a node index does not fit in `u32`, which the graph never produces.
pub fn forward_loads_out_of_regions(nodes: &mut Vec<Node>) -> Simplified {
	let stores = stores_by_memory(nodes);
	// the loads of one output's bytes share a value
	let mut held: HashMap<(Link, u32, i64, i64), Link> = HashMap::new();
	let mut simplified = Simplified { changed: false, matches: Vec::new(), repeats: Vec::new() };
	for id in 0..nodes.len() {
		let Some((access, Kind::Load(mask))) = access_of(nodes, id) else {
			continue;
		};
		let Walk::Output(output) = walk_back(nodes, &stores, &access) else {
			continue;
		};
		let bytes = (output, access.field, access.offset, access.width);
		let value = if let Some(&value) = held.get(&bytes) {
			value
		} else {
			let Some(origin) = origin(nodes, &stores, &Access { memory: output, ..access }) else {
				continue;
			};
			if !origin.is_of_region() {
				continue;
			}
			let value = hold(nodes, &origin, &BTreeMap::new(), mask).masked(nodes, mask);
			held.insert(bytes, value);
			note_regions(nodes, &origin, &mut simplified);
			value
		};
		nodes[id] = forwarded(value, access.buffer);
		simplified.changed = true;
	}
	simplified
}

/// Adds the matches and loops of this region that `origin` goes through.
fn note_regions(nodes: &[Node], origin: &Origin, simplified: &mut Simplified) {
	let (id, before): (_, Vec<&Origin>) = match origin {
		Origin::Here(_) | Origin::Argument(_) => return,
		Origin::Match { id, arguments, .. } => (id, arguments.values().collect()),
		Origin::Loop { id, before, .. } => (id, before.iter().map(|(_, origin)| &**origin).collect()),
	};
	match &nodes[index(*id)] {
		Node::Match(matcher) if !simplified.matches.iter().any(|noted| Arc::ptr_eq(noted, matcher)) => {
			simplified.matches.push(Arc::clone(matcher));
		}
		Node::Repeat(repeat) if !simplified.repeats.iter().any(|noted| Arc::ptr_eq(noted, repeat)) => {
			simplified.repeats.push(Arc::clone(repeat));
		}
		_ => {}
	}
	for origin in before {
		note_regions(nodes, origin, simplified);
	}
}

/// A branch load that reads its bytes straight from a branch argument.
struct Candidate {
	branch: usize,
	load: u32,
	buffer: u32,
	kind: LoadType,
}

/// Bytes read through one match argument: (argument port, field, offset, width).
type Bytes = (u16, u32, i64, i64);

/// The loads in one branch whose chain reaches the branch arguments untouched.
fn branch_candidates(nodes: &[Node], branch: usize) -> Vec<(Bytes, Candidate)> {
	let stores = stores_by_memory(nodes);
	// a hoisted load stays in its finalized branch, dead, until trimming; never hoist it again
	let mut referenced = alloc::vec![false; nodes.len()];
	for node in nodes {
		node.for_each_outer(|link| referenced[index(link.0)] = true);
	}
	let mut found = Vec::new();
	for load in 0..nodes.len() {
		if !referenced[load] {
			continue;
		}
		let Some((access, Kind::Load(_))) = access_of(nodes, load) else {
			continue;
		};
		let Node::MemoryLoad(MemoryLoad { kind, .. }) = nodes[load] else {
			continue;
		};
		let Some(Origin::Argument(port)) = origin(nodes, &stores, &access) else {
			continue;
		};
		let candidate = Candidate {
			branch,
			load: u32::try_from(load).unwrap(),
			buffer: access.buffer,
			kind,
		};
		found.push(((port, access.field, access.offset, access.width), candidate));
	}
	found
}

/// Every hoistable branch load of the match, grouped by the bytes it reads.
fn hoist_candidates(matcher: &Match) -> Vec<(Bytes, Vec<Candidate>)> {
	let mut grouped: HashMap<Bytes, Vec<Candidate>> = HashMap::new();
	for (index, branch) in matcher.branches.iter().enumerate() {
		let found = branch_candidates(&branch.lock().nodes, index);
		for (bytes, candidate) in found {
			grouped.entry(bytes).or_default().push(candidate);
		}
	}
	let mut grouped: Vec<_> = grouped.into_iter().collect();
	grouped.sort_unstable_by_key(|(bytes, _)| *bytes);
	grouped
}

/// How many live nodes take each value, past the identities that pass it on.
fn use_counts(nodes: &[Node]) -> HashMap<Link, usize> {
	let mut counts: HashMap<Link, usize> = HashMap::new();
	for (node, is_live) in nodes.iter().zip(live_nodes(nodes)) {
		if is_live && !matches!(node, Node::Identity(_)) {
			node.for_each_outer(|link| *counts.entry(identity_source(nodes, link)).or_default() += 1);
		}
	}
	counts
}

/// Emits the load on `memory` in this region; returns its value and the fenced memory value.
fn emit_load(nodes: &mut Vec<Node>, memory: Link, bytes: Bytes, kind: LoadType) -> Option<(Link, Link)> {
	let (_, field, byte_offset, _) = bytes;
	let raw_offset = u32::try_from(byte_offset).ok()?;
	let content = Extract::add_into(nodes, memory, field);
	let (buffer, buffer_state) = MutableGet::add_into(nodes, content);
	let offset_link = Node::add_i32_into(nodes, raw_offset.cast_signed());
	let location = Location {
		reference: buffer,
		offset: offset_link,
	};
	let (value, state) = MemoryLoad::add_into(nodes, location, kind);
	let fenced = Fence::add_into(nodes, [memory, buffer_state, state].into_iter().collect());
	Some((value, Link(fenced, 0)))
}

/// Points a finalized branch's users of `load` at argument `port`; the load is left dead.
fn rewire_load(nodes: &mut [Node], candidate: &Candidate, port: u16) {
	let value = Link(candidate.load, 0);
	let state = Link(candidate.load, MemoryLoad::STATE_PORT);
	let rewire = |link: &mut Link| {
		if *link == value {
			*link = Link(Branch::ARGUMENTS_ID, port);
		} else if *link == state {
			*link = Link(candidate.buffer, 1);
		}
	};
	for node in nodes {
		node.for_each_mut_outer(rewire);
	}
}

/// Hoists one group of branch loads; returns whether it did.
fn hoist(nodes: &mut Vec<Node>, matcher: &mut Match, context: &Context<'_>, bytes: Bytes, loads: &[Candidate]) -> bool {
	let port = bytes.0;
	let memory = matcher.arguments[usize::from(port)];
	if context.uses.get(&identity_source(nodes, memory)).copied() != Some(1) {
		return false;
	}
	let mut covered: Vec<usize> = loads.iter().map(|candidate| candidate.branch).collect();
	covered.dedup();
	let anticipated = covered.len() == matcher.branches.len();
	let accessed = context.is_accessed(nodes, memory, bytes);
	if !anticipated && !accessed {
		return false;
	}
	let Some((value, fenced)) = emit_load(nodes, memory, bytes, loads[0].kind) else {
		return false;
	};
	matcher.arguments[usize::from(port)] = fenced;
	let added = matcher.argument_count();
	matcher.arguments.push(value);
	for branch in &matcher.branches {
		branch.lock().set_argument_count(added + 1);
	}
	for candidate in loads {
		rewire_load(&mut matcher.branches[candidate.branch].lock().nodes, candidate, added);
	}
	true
}

/// Facts about a region computed once per pass run.
struct Context<'a> {
	stores: HashMap<Link, Vec<Link>>,
	uses: HashMap<Link, usize>,
	/// Whether the regions around this one accessed bytes of a memory that they pass to it.
	is_accessed_around: &'a dyn Fn(Bytes) -> bool,
}

impl<'a> Context<'a> {
	fn new(nodes: &[Node], is_accessed_around: &'a dyn Fn(Bytes) -> bool) -> Self {
		Self { stores: stores_by_memory(nodes), uses: use_counts(nodes), is_accessed_around }
	}

	/// Whether bytes of the value `memory` of this region were accessed on every path to it.
	fn is_accessed(&self, nodes: &[Node], memory: Link, (_, field, offset, width): Bytes) -> bool {
		let access = Access { memory: identity_source(nodes, memory), buffer: 0, field, offset, width };
		origin(nodes, &self.stores, &access).is_some_and(|origin| {
			let mut ports = BTreeSet::new();
			origin.add_arguments(&mut ports);
			ports.into_iter().all(|port| (self.is_accessed_around)((port, field, offset, width)))
		})
	}
}

/// Moves the match at `id` to the end (after the hoisted loads it now reads), leaving an
/// identity of its outputs in place.
fn move_last(nodes: &mut Vec<Node>, id: usize, result_count: u16) {
	let moved = u32::try_from(nodes.len()).unwrap();
	let node = mem::take(&mut nodes[id]);
	nodes.push(node);
	nodes[id] = Node::Identity(Identity {
		sources: (0..result_count).map(|port| Link(moved, port)).collect(),
	});
}

/// Hoists the loads in a branch out of the matches in it, where the regions around it make that safe.
fn hoist_in_branch(branch: &Arc<Mutex<Branch>>, is_accessed_around: &dyn Fn(Bytes) -> bool) -> bool {
	let mut region = Region::Branch(branch.lock_arc());
	let nodes = region.nodes_mut();
	if !nodes.iter().any(|node| matches!(node, Node::Match(_))) {
		return false;
	}
	let context = Context::new(nodes, is_accessed_around);
	let results = nodes.pop().expect("a branch ends with its results");
	let changed = hoist_in(nodes, &context).changed;
	nodes.push(results);
	if changed {
		TopologicalCompactor::new().run(&mut region);
	}
	changed
}

fn hoist_in(nodes: &mut Vec<Node>, context: &Context<'_>) -> Simplified {
	let mut simplified = Simplified::default();
	for id in 0..nodes.len() {
		let Node::Match(matcher) = &nodes[id] else {
			continue;
		};
		let matcher = Arc::clone(matcher);
		let mut guard = matcher.lock();
		let is_accessed = |bytes: Bytes| context.is_accessed(nodes, guard.arguments[usize::from(bytes.0)], bytes);
		let is_changed_inside = guard.branches.iter().fold(false, |changed, branch| {
			stacker::maybe_grow(0x1_0000, 0x10_0000, || hoist_in_branch(branch, &is_accessed)) || changed
		});
		let mut hoisted = false;
		for (bytes, loads) in hoist_candidates(&guard) {
			hoisted |= hoist(nodes, &mut guard, context, bytes, &loads);
		}
		let result_count = guard.result_count();
		drop(guard);
		if hoisted {
			move_last(nodes, id, result_count);
		}
		if is_changed_inside {
			simplified.matches.push(matcher);
		}
		simplified.changed |= hoisted || is_changed_inside;
	}
	simplified
}

/// Hoists loads out of a match's branches when that cannot add a trap.
///
/// The loaded value becomes a new match argument and region-local forwarding then
/// deduplicates it. A load is hoisted when its chain reaches the branch arguments untouched,
/// the memory value feeds only the match, and either every branch performs the load or this
/// region or one around it already accessed the same bytes on that chain (memory never shrinks).
///
/// # Panics
///
/// Panics if a node index does not fit in `u32`, which the graph never produces.
pub fn hoist_loads_from_branches(nodes: &mut Vec<Node>) -> Simplified {
	let context = Context::new(nodes, &|_| false);
	hoist_in(nodes, &context)
}

/// Turns each fence that orders at most one source after cell reads whose value nothing uses (the
/// buffer read a forwarded load leaves behind: `Fence(memory, buffer.state, buffer.state)`) into
/// an identity: a read nobody uses orders nothing, and a cell read cannot trap. A fence joining
/// two or more other sources (the lanes around a call) keeps its ordering. Without this the
/// memory value differs between the branches of a match that read and forwarded a var on one
/// path only, and the match keeps a port that is the same memory on every path. The nested
/// regions too: a parent's load forwarding leaves these reads in branches already optimized.
#[must_use = "propagate whether this pass changed the graph"]
pub fn untie_dead_reads(nodes: &mut [Node]) -> bool {
	let mut changed = untie_region(nodes);
	for node in nodes.iter() {
		match node {
			// a nested region is not given its own identity removal before its parent's next
			// round: do it here, so the parent's invariant ports see the arguments
			Node::Match(matcher) => {
				for branch in &matcher.lock().branches {
					let mut branch = branch.lock();
					if untie_dead_reads(&mut branch.nodes) {
						crate::normalize::identity::remove(&mut branch.nodes);
						changed = true;
					}
				}
			}
			Node::Repeat(repeat) => {
				let mut repeat = repeat.lock();
				if untie_dead_reads(&mut repeat.nodes) {
					crate::normalize::identity::remove(&mut repeat.nodes);
					changed = true;
				}
			}
			_ => {}
		}
	}
	changed
}

fn untie_region(nodes: &mut [Node]) -> bool {
	// uses by live nodes only (reachable from the region's results and exports): a forwarded load
	// stays in the region, dead, until trimming, and still names its buffer
	let live = live_nodes(nodes);
	let mut value_used = alloc::vec![false; nodes.len()];
	for (id, node) in nodes.iter().enumerate() {
		if !live[id] {
			continue;
		}
		node.for_each_outer(|link| {
			if link.1 == MutableGet::RESULT_PORT {
				value_used[index(link.0)] = true;
			}
		});
	}
	let dead_read = |link: Link| {
		let source = identity_source(nodes, link);
		matches!(nodes[index(source.0)], Node::MutableGet(_))
			&& source.1 == MutableGet::STATE_PORT
			&& !value_used[index(source.0)]
	};
	let untied: Vec<usize> = (0..nodes.len())
		.filter(|&id| match &nodes[id] {
			Node::Fence(fence) => {
				let sources = &fence.sources;
				sources.len() > 1 && (0..sources.len()).filter(|&slot| !dead_read(sources[slot])).count() <= 1
			}
			_ => false,
		})
		.collect();
	for &id in &untied {
		let Node::Fence(fence) = &nodes[id] else { unreachable!() };
		let sources = fence.sources.clone();
		nodes[id] = Node::Identity(Identity { sources });
	}
	!untied.is_empty()
}

/// A region, with the region that its match is in when it is a branch.
struct Scope<'a> {
	nodes: &'a [Node],
	stores: HashMap<Link, Vec<Link>>,
	outer: Option<(&'a Scope<'a>, &'a [Link])>,
}

/// A value to look for in memory.
#[derive(Clone, Copy)]
enum Wanted {
	Constant(i64),
	Value(Link),
}

impl<'a> Scope<'a> {
	fn new(nodes: &'a [Node], outer: Option<(&'a Scope<'a>, &'a [Link])>) -> Self {
		Self { nodes, stores: stores_by_memory(nodes), outer }
	}

	fn wanted(&self, value: Link) -> Wanted {
		constant(self.nodes, value).map_or_else(|| Wanted::Value(identity_source(self.nodes, value)), Wanted::Constant)
	}

	/// Whether the bytes of `access` hold `value` already, by what last read or wrote them in this region
	/// or in those around it.
	fn holds(&self, access: &Access, value: Wanted) -> bool {
		match walk_back(self.nodes, &self.stores, access) {
			Walk::Found(Source::Store(previous)) => {
				let Node::MemoryStore(earlier) = &self.nodes[index(previous)] else { return false };

				match (self.wanted(earlier.source), value) {
					(Wanted::Constant(a), Wanted::Constant(b)) => masked(a, access.width) == masked(b, access.width),
					(Wanted::Value(a), Wanted::Value(b)) => a == b,
					_ => false,
				}
			}
			Walk::Found(Source::Load(load)) => matches!(value, Wanted::Value(link) if link == Link(load, 0)),
			Walk::Boundary(port) => {
				let Some((outer, arguments)) = self.outer else { return false };
				let outside = |port: u16| arguments[usize::from(port)];
				let value = match value {
					Wanted::Constant(_) => value,
					Wanted::Value(Link(Branch::ARGUMENTS_ID, port)) => outer.wanted(outside(port)),
					Wanted::Value(_) => return false,
				};
				let memory = identity_source(outer.nodes, outside(port));

				outer.holds(&Access { memory, ..*access }, value)
			}
			Walk::Output(_) | Walk::Unknown => false,
		}
	}

	/// The stores of this region that write what their bytes hold, each with its buffer read.
	fn redundant_stores(&self) -> Vec<(usize, u32)> {
		let is_redundant = |id: usize| {
			let (access, Kind::Store) = access_of(self.nodes, id)? else { return None };
			let Node::MemoryStore(store) = &self.nodes[id] else { return None };

			self.holds(&access, self.wanted(store.source)).then_some((id, access.buffer))
		};

		(0..self.nodes.len()).filter_map(is_redundant).collect()
	}

	/// Removes the redundant stores of the branches in this region, and of those in them.
	fn clear_branches(&self) -> bool {
		let mut changed = false;

		for node in self.nodes {
			let Node::Match(matcher) = node else { continue };
			let matcher = matcher.lock();

			for branch in &matcher.branches {
				let mut branch = branch.lock();
				let scope = Scope::new(&branch.nodes, Some((self, &matcher.arguments)));

				changed |= scope.clear_branches();

				let redundant = scope.redundant_stores();

				changed |= remove_stores(&mut branch.nodes, &redundant);
			}
		}

		changed
	}
}

/// Leaves only the buffer read of each store.
fn remove_stores(nodes: &mut [Node], stores: &[(usize, u32)]) -> bool {
	for &(id, buffer) in stores {
		nodes[id] = Node::Identity(Identity {
			sources: iter::once(Link(buffer, MutableGet::STATE_PORT)).collect(),
		});
	}

	!stores.is_empty()
}

/// Removes each store of the value that its bytes already hold, in this region and the branches of its
/// matches. With the forwarding of a var's contents through regions (`forward_loads`,
/// `hoist_loads_from_branches`), this is the store half of promoting the var to values: the other stores
/// stay, since calls, yields and the end of the script can observe the memory.
#[must_use = "propagate whether this pass changed the graph"]
pub fn eliminate_redundant_stores(nodes: &mut [Node]) -> bool {
	let scope = Scope::new(nodes, None);
	let changed = scope.clear_branches();
	let redundant = scope.redundant_stores();

	remove_stores(nodes, &redundant) || changed
}

/// The low `width` bytes of a constant (what a store of it leaves in memory).
fn masked(value: i64, width: i64) -> i64 {
	if width >= 8 { value } else { value & ((1_i64 << (8 * width)) - 1) }
}

/// The nodes of a region reachable from its results node and its exports.
pub(crate) fn live_nodes(nodes: &[Node]) -> Vec<bool> {
	let mut live = alloc::vec![false; nodes.len()];
	let mut work: Vec<usize> = (0..nodes.len())
		.filter(|&id| {
			matches!(
				nodes[id],
				Node::FunctionResults(_) | Node::BranchResults(_) | Node::RepeatResults(_) | Node::Export(_)
			)
		})
		.collect();
	while let Some(id) = work.pop() {
		if mem::replace(&mut live[id], true) {
			continue;
		}
		nodes[id].for_each_outer(|link| {
			if !live[index(link.0)] {
				work.push(index(link.0));
			}
		});
	}
	live
}

/// Removes each store whose bytes are stored again before anything can read them.
///
/// # Panics
///
/// Panics if a node index does not fit in `u32`, which the graph never produces.
#[must_use = "propagate whether this pass changed the graph"]
pub fn eliminate_dead_stores(nodes: &mut [Node]) -> bool {
	let accesses = accesses_by_memory(nodes);
	// for each node, the (live user, link) pairs that read one of its ports
	let mut users: Vec<Vec<(u32, Link)>> = Vec::new();
	users.resize_with(nodes.len(), Vec::new);
	for ((id, node), is_live) in nodes.iter().enumerate().zip(live_nodes(nodes)) {
		if is_live {
			node.for_each_outer(|link| users[index(link.0)].push((u32::try_from(id).unwrap(), link)));
		}
	}
	let dead: Vec<(usize, u32)> = (0..nodes.len())
		.filter_map(|id| match access_of(nodes, id) {
			Some((access, Kind::Store)) if overwritten(nodes, &users, &accesses, &access) => {
				Some((id, access.buffer))
			}
			Some(_) | None => None,
		})
		.collect();
	for &(id, buffer) in &dead {
		nodes[id] = Node::Identity(Identity {
			sources: iter::once(Link(buffer, 1)).collect(),
		});
	}
	!dead.is_empty()
}

/// The single fence that consumes `memory` (forwarding it on some port), that port, and the
/// link it gets the memory value as. The value may reach it through identities (the lifter's
/// state joins around a call pass every lane through one), through branches that only carry
/// it and through calls that do not read `bytes`, which are followed; any other consumer lets it escape.
fn next_fence(
	nodes: &[Node],
	users: &[Vec<(u32, Link)>],
	accesses: &HashMap<Link, Vec<Link>>,
	memory: Link,
	bytes: &Range<i64>,
) -> Option<(u32, usize, Link)> {
	let mut found = None;
	consumers(&Users { nodes, users, accesses, bytes }, memory, &mut found, 0).then_some(())?;
	found
}

/// What [`consumers`] looks through for the readers of some bytes.
struct Users<'a> {
	nodes: &'a [Node],
	users: &'a [Vec<(u32, Link)>],
	accesses: &'a HashMap<Link, Vec<Link>>,
	bytes: &'a Range<i64>,
}

/// The output ports at which every branch of `matcher` returns its argument `slot` unchanged,
/// when that is all any branch does with it; None otherwise. Inside a branch it may pass through
/// identities and through nested matches that only carry it in turn. The same ports in every
/// branch: an output that is the argument in one branch only is something else.
fn carried_through(matcher: &Match, slot: u16) -> Option<Vec<u16>> {
	let mut ports: Option<Vec<u16>> = None;
	for branch in &matcher.branches {
		let branch = branch.lock();
		let mine = carried_in(&branch.nodes, Link(Branch::ARGUMENTS_ID, slot))?;
		match &ports {
			None => ports = Some(mine),
			Some(previous) if *previous == mine => {}
			Some(_) => return None,
		}
	}
	ports
}

/// The result ports of a branch's `nodes` that return `argument` unchanged, when every live use of it
/// (and of whatever only passes it on) just carries it there; None otherwise.
fn carried_in(nodes: &[Node], argument: Link) -> Option<Vec<u16>> {
	// the links that are the argument: it, identity outputs and carrying match outputs of it
	let mut carry = alloc::vec![argument];
	let mut ports = Vec::new();
	for ((id, node), is_live) in nodes.iter().enumerate().zip(live_nodes(nodes)) {
		let id = u32::try_from(id).unwrap();
		let mut uses_it = false;
		if is_live {
			node.for_each_outer(|link| uses_it |= carry.contains(&link));
		}
		if !uses_it {
			continue;
		}
		match node {
			Node::Identity(identity) => {
				for slot in 0..identity.sources.len() {
					if carry.contains(&identity.sources[slot]) {
						carry.push(Link(id, u16::try_from(slot).unwrap()));
					}
				}
			}
			Node::Match(inner) => {
				let inner = inner.lock();
				if carry.contains(&inner.condition) {
					return None;
				}
				for slot in 0..inner.arguments.len() {
					if carry.contains(&inner.arguments[slot]) {
						for port in carried_through(&inner, u16::try_from(slot).unwrap())? {
							carry.push(Link(id, port));
						}
					}
				}
			}
			Node::BranchResults(results) => {
				for port in 0..results.sources.len() {
					if carry.contains(&results.sources[port]) {
						ports.push(u16::try_from(port).unwrap());
					}
				}
			}
			_ => return None,
		}
	}
	Some(ports)
}

/// The fences that consume `value` (the memory value, an identity output passing it on, or a
/// branch output carrying it), into `found`; false when the value escapes or two fences
/// consume it.
fn consumers(of: &Users<'_>, value: Link, found: &mut Option<(u32, usize, Link)>, depth: usize) -> bool {
	let &Users { nodes, users, accesses, bytes } = of;
	if depth > WALK_LIMIT {
		return false;
	}
	for &(user, link) in &users[index(value.0)] {
		if link != value {
			continue;
		}
		match &nodes[index(user)] {
			// the next access's buffer read
			Node::Extract(_) => {}
			// a branch that only carries it through (every branch returns it unchanged, nothing in
			// a branch accesses it): it goes on at those outputs
			Node::Match(matcher) => {
				let matcher = matcher.lock();
				for slot in 0..matcher.arguments.len() {
					if matcher.arguments[slot] != link {
						continue;
					}
					let Some(outputs) = carried_through(&matcher, u16::try_from(slot).unwrap()) else {
						return false;
					};
					for port in outputs {
						if !consumers(of, Link(user, port), found, depth + 1) {
							return false;
						}
					}
				}
			}
			// passed on unchanged: follow each output that carries it
			Node::Identity(identity) => {
				for slot in 0..identity.sources.len() {
					if identity.sources[slot] == link
						&& !consumers(of, Link(user, u16::try_from(slot).unwrap()), found, depth + 1)
					{
						return false;
					}
				}
			}
			Node::Fence(fence) => {
				let carried = identity_source(nodes, value);
				let Some(port) = (0..fence.sources.len()).find(|&slot| identity_source(nodes, fence.sources[slot]) == carried)
				else {
					return false;
				};
				if found.replace((user, port, carried)).is_some_and(|previous| previous != (user, port, carried)) {
					return false;
				}
			}
			// a call that takes it: it goes on at the call's output, unless something else accesses it here
			Node::Apply(apply) => {
				let slot = apply.arguments.iter().position(|argument| *argument == link);
				let Some((reach, _, port)) = apply.memories().find(|&(_, taken, _)| Some(taken) == slot) else {
					return false;
				};
				if accesses.contains_key(&identity_source(nodes, value))
					|| apply.may_reach(&reach.reads, bytes, |link| constant(nodes, link))
					|| !consumers(of, Link(user, port), found, depth + 1)
				{
					return false;
				}
			}
			// anything else lets the memory value escape: region results, aggregates
			_ => return false,
		}
	}
	true
}

fn overwritten(nodes: &[Node], users: &[Vec<(u32, Link)>], accesses: &HashMap<Link, Vec<Link>>, store: &Access) -> bool {
	// the store's own fence must order every access to its memory value
	let Some((mut fence, mut port, _)) = next_fence(nodes, users, accesses, store.memory, &store.bytes()) else {
		return false;
	};
	let Some(own_sources) = fence_sources(nodes, Link(fence, 0)) else {
		return false;
	};
	if !all_ordered_by(nodes, accesses, store.memory, &own_sources) {
		return false;
	}
	for _ in 0..WALK_LIMIT {
		// the memory value the next fence gets (past identities and carrying branches)
		let Some((next, next_port, memory)) = next_fence(nodes, users, accesses, Link(fence, u16::try_from(port).unwrap()), &store.bytes()) else {
			return false;
		};
		let Some(next_sources) = fence_sources(nodes, Link(next, 0)) else {
			return false;
		};
		if !all_ordered_by(nodes, accesses, memory, &next_sources) {
			return false;
		}
		let mut stored_again = false;
		for (slot, &sibling) in next_sources.iter().enumerate() {
			if slot == next_port {
				continue;
			}
			match classify(nodes, sibling, memory, store) {
				Sibling::Transparent => {}
				Sibling::Writes(_) => stored_again = true,
				Sibling::Reads | Sibling::Same(_) | Sibling::Opaque => return false,
			}
		}
		if stored_again {
			return true;
		}
		(fence, port) = (next, next_port);
	}
	false
}

#[cfg(test)]
mod tests {
	use ir_graph::{
		Link, Node,
		operation::{Aggregate, Export, Extract, Fence, Identity, LoadType, Location, MemoryLoad, MemoryStore, MutableGet, StoreType},
		region::{Match, Repeat},
	};

	use super::untie_dead_reads;
	use crate::simplify::known_bits::Simplified;

	/// Exports what nothing uses, as only what a region gives is live.
	fn export_ends(nodes: &mut Vec<Node>) {
		let mut is_used = alloc::vec![false; nodes.len()];
		for node in &*nodes {
			node.for_each_outer(|link| is_used[link.0 as usize] = true);
		}
		for (id, is_used) in (0..).zip(is_used) {
			if !is_used && !matches!(nodes[id as usize], Node::Export(_)) {
				let _ = Export::add_into(nodes, "end".into(), Link(id, 0));
			}
		}
	}

	fn eliminate_dead_stores(nodes: &mut Vec<Node>) -> bool {
		export_ends(nodes);
		super::eliminate_dead_stores(nodes)
	}

	fn eliminate_redundant_stores(nodes: &mut Vec<Node>) -> bool {
		export_ends(nodes);
		super::eliminate_redundant_stores(nodes)
	}

	fn forward_loads(nodes: &mut Vec<Node>) -> bool {
		export_ends(nodes);
		super::forward_loads(nodes)
	}

	fn forward_loads_out_of_regions(nodes: &mut Vec<Node>) -> Simplified {
		export_ends(nodes);
		super::forward_loads_out_of_regions(nodes)
	}

	fn hoist_loads_from_branches(nodes: &mut Vec<Node>) -> bool {
		export_ends(nodes);
		super::hoist_loads_from_branches(nodes).changed
	}

	/// The lifter's access shape: buffer read, access, fence joining the memory value.
	fn store(nodes: &mut Vec<Node>, memory: Link, offset: i32, value: Link, kind: StoreType) -> Link {
		let content = Extract::add_into(nodes, memory, 0);
		let (buffer, buffer_state) = MutableGet::add_into(nodes, content);
		let offset = Node::add_i32_into(nodes, offset);
		let state = MemoryStore::add_into(nodes, Location { reference: buffer, offset }, value, kind);
		Link(Fence::add_into(nodes, [memory, buffer_state, state].into_iter().collect()), 0)
	}

	fn load(nodes: &mut Vec<Node>, memory: Link, offset: i32, kind: LoadType) -> (u32, Link) {
		let content = Extract::add_into(nodes, memory, 0);
		let (buffer, buffer_state) = MutableGet::add_into(nodes, content);
		let offset = Node::add_i32_into(nodes, offset);
		let (value, state) = MemoryLoad::add_into(nodes, Location { reference: buffer, offset }, kind);
		(value.0, Link(Fence::add_into(nodes, [memory, buffer_state, state].into_iter().collect()), 0))
	}

	fn is_load(nodes: &[Node], id: u32) -> bool {
		matches!(nodes[id as usize], Node::MemoryLoad(_))
	}

	fn live_stores(nodes: &[Node]) -> usize {
		nodes.iter().filter(|node| matches!(node, Node::MemoryStore(_))).count()
	}

	fn setup() -> (Vec<Node>, Link) {
		let mut nodes = Vec::new();
		let memory = Node::add_null_into(&mut nodes);
		(nodes, memory)
	}

	#[test]
	fn forwards_narrow_store_with_mask() {
		let (mut nodes, m0) = setup();
		let five = Node::add_i32_into(&mut nodes, 5);
		let m1 = store(&mut nodes, m0, 0x10, five, StoreType::I32_I16);
		let (loaded, _) = load(&mut nodes, m1, 0x10, LoadType::I32_U16);
		assert!(forward_loads(&mut nodes));
		assert!(!is_load(&nodes, loaded));
	}

	#[test]
	fn forwards_past_disjoint_store_and_loads() {
		let (mut nodes, m0) = setup();
		let five = Node::add_i32_into(&mut nodes, 5);
		let seven = Node::add_i32_into(&mut nodes, 7);
		let m1 = store(&mut nodes, m0, 0x10, five, StoreType::I32_I16);
		let m2 = store(&mut nodes, m1, 0x12, seven, StoreType::I32_I16);
		let (_, m3) = load(&mut nodes, m2, 0x10, LoadType::I32_U16);
		let (loaded, _) = load(&mut nodes, m3, 0x10, LoadType::I32_U16);
		assert!(forward_loads(&mut nodes));
		assert!(!is_load(&nodes, loaded));
	}

	#[test]
	fn stops_at_overlapping_store() {
		let (mut nodes, m0) = setup();
		let five = Node::add_i32_into(&mut nodes, 5);
		let m1 = store(&mut nodes, m0, 0x10, five, StoreType::I32_I16);
		let m2 = store(&mut nodes, m1, 0x11, five, StoreType::I32_I16);
		let (loaded, _) = load(&mut nodes, m2, 0x10, LoadType::I32_U16);
		let _ = forward_loads(&mut nodes);
		assert!(is_load(&nodes, loaded));
	}

	#[test]
	fn stops_at_width_mismatch() {
		let (mut nodes, m0) = setup();
		let five = Node::add_i32_into(&mut nodes, 5);
		let m1 = store(&mut nodes, m0, 0x10, five, StoreType::I32);
		let (loaded, _) = load(&mut nodes, m1, 0x10, LoadType::I32_U16);
		let _ = forward_loads(&mut nodes);
		assert!(is_load(&nodes, loaded));
	}

	#[test]
	fn stops_at_opaque_sibling() {
		// a call (or anything unknown) joined into the fence between store and load
		let (mut nodes, m0) = setup();
		let five = Node::add_i32_into(&mut nodes, 5);
		let m1 = store(&mut nodes, m0, 0x10, five, StoreType::I32_I16);
		let opaque = Node::add_null_into(&mut nodes);
		let m2 = Link(Fence::add_into(&mut nodes, [m1, opaque].into_iter().collect()), 0);
		let (loaded, _) = load(&mut nodes, m2, 0x10, LoadType::I32_U16);
		let _ = forward_loads(&mut nodes);
		assert!(is_load(&nodes, loaded));
	}

	#[test]
	fn stops_at_unordered_access() {
		// a second store to the same memory value that the next fence does not order
		let (mut nodes, m0) = setup();
		let five = Node::add_i32_into(&mut nodes, 5);
		let m1 = store(&mut nodes, m0, 0x10, five, StoreType::I32_I16);
		let _stray = store(&mut nodes, m0, 0x10, five, StoreType::I32_I16);
		let (loaded, _) = load(&mut nodes, m1, 0x10, LoadType::I32_U16);
		let _ = forward_loads(&mut nodes);
		assert!(is_load(&nodes, loaded));
	}

	#[test]
	fn forwards_repeated_load() {
		let (mut nodes, m0) = setup();
		let (_, m1) = load(&mut nodes, m0, 0x10, LoadType::I32_U16);
		let (loaded, _) = load(&mut nodes, m1, 0x10, LoadType::I32_U16);
		assert!(forward_loads(&mut nodes));
		assert!(!is_load(&nodes, loaded));
	}

	type Body = fn(&mut Vec<Node>, Link) -> Link;

	/// An if/else on `memory`; each branch runs its body on the branch's memory argument. Returns the
	/// memory after it.
	fn branches(nodes: &mut Vec<Node>, memory: Link, on_false: Body, on_true: Body) -> Link {
		let condition = Node::add_i32_into(nodes, 1);
		let id = Match::add_if_into(
			nodes,
			alloc::vec![memory],
			condition,
			|inner, arguments| alloc::vec![on_false(inner, Link(arguments, 0))],
			|inner, arguments| alloc::vec![on_true(inner, Link(arguments, 0))],
		);
		Link(id, 0)
	}

	fn write(inner: &mut Vec<Node>, memory: Link) -> Link {
		let five = Node::add_i32_into(inner, 5);
		store(inner, memory, 0x10, five, StoreType::I32_I16)
	}

	/// Whether a load after an if/else, whose branches run these on a memory, is forwarded.
	fn forwards_out(nodes: &mut Vec<Node>, memory: Link, on_false: Body, on_true: Body) -> bool {
		let after = branches(nodes, memory, on_false, on_true);
		let (loaded, _) = load(nodes, after, 0x10, LoadType::I32_U16);
		let changed = forward_loads_out_of_regions(nodes).changed;
		assert_eq!(changed, !is_load(nodes, loaded));
		changed
	}

	#[test]
	fn forwards_out_of_branches_that_all_define_the_bytes() {
		let (mut nodes, m0) = setup();
		assert!(forwards_out(&mut nodes, m0, write, write));
		let (mut nodes, m0) = setup();
		assert!(forwards_out(&mut nodes, m0, read, |inner, memory| branches(inner, memory, write, read)));
	}

	#[test]
	fn forwards_out_of_branches_past_a_branch_that_leaves_them() {
		let (mut nodes, m0) = setup();
		let m1 = write(&mut nodes, m0);
		assert!(forwards_out(&mut nodes, m1, nothing, |inner, memory| branches(inner, memory, nothing, write)));
	}

	/// Whether a load after a loop, whose rounds run this on a memory, is forwarded.
	fn forwards_out_of_loop(nodes: &mut Vec<Node>, memory: Link, round: Body) -> bool {
		let after = looped(nodes, memory, round);
		let (loaded, _) = load(nodes, after, 0x10, LoadType::I32_U16);
		let changed = forward_loads_out_of_regions(nodes).changed;
		assert_eq!(changed, !is_load(nodes, loaded));
		changed
	}

	/// The memory after a loop whose rounds run this on it.
	fn looped(nodes: &mut Vec<Node>, memory: Link, round: Body) -> Link {
		let id = Repeat::add_into(nodes, alloc::vec![memory], |inner, arguments| {
			let after = round(inner, Link(arguments, 0));
			(alloc::vec![after], Node::add_i32_into(inner, 0))
		});
		Link(id, 0)
	}

	#[test]
	fn forwards_out_of_a_loop_whose_rounds_define_the_bytes() {
		for round in [write, read, |inner, memory| looped(inner, memory, write), |inner, memory| branches(inner, memory, write, read)] as [Body; 4] {
			let (mut nodes, m0) = setup();
			assert!(forwards_out_of_loop(&mut nodes, m0, round));
		}
	}

	#[test]
	fn forwards_out_of_a_loop_past_rounds_that_leave_them() {
		for round in [nothing, |inner, memory| branches(inner, memory, nothing, write)] as [Body; 2] {
			let (mut nodes, m0) = setup();
			assert!(!forwards_out_of_loop(&mut nodes, m0, round));
			let (mut nodes, m0) = setup();
			let m1 = write(&mut nodes, m0);
			assert!(forwards_out_of_loop(&mut nodes, m1, round));
		}
	}

	#[test]
	fn hoists_a_load_past_regions_that_leave_the_bytes() {
		let past = |after: Body| {
			let (mut nodes, m0) = setup();
			let m1 = write(&mut nodes, m0);
			branches(&mut nodes, m1, nothing, after);
			hoist_loads_from_branches(&mut nodes)
		};
		assert!(past(|inner, memory| {
			let after = branches(inner, memory, nothing, nothing);
			read(inner, after)
		}));
		assert!(past(|inner, memory| {
			let after = looped(inner, memory, nothing);
			read(inner, after)
		}));
		assert!(!past(|inner, memory| {
			let after = branches(inner, memory, nothing, write);
			read(inner, after)
		}));
	}

	#[test]
	fn keeps_a_load_of_bytes_a_path_does_not_define() {
		let (mut nodes, m0) = setup();
		assert!(!forwards_out(&mut nodes, m0, nothing, write));
	}

	fn nothing(_: &mut Vec<Node>, memory: Link) -> Link {
		memory
	}

	fn read(inner: &mut Vec<Node>, memory: Link) -> Link {
		load(inner, memory, 0x10, LoadType::I32_U16).1
	}

	/// Branch loads still referenced on any port (hoisted ones are left dead for trimming).
	fn used_branch_loads(nodes: &[Node]) -> usize {
		let Some(Node::Match(matcher)) = nodes.iter().find(|node| matches!(node, Node::Match(_))) else {
			unreachable!("the test builds one match")
		};
		let matcher = matcher.lock();
		matcher
			.branches
			.iter()
			.map(|branch| {
				let branch = branch.lock();
				(0..branch.nodes.len())
					.filter(|&id| {
						let load = u32::try_from(id).unwrap();
						matches!(branch.nodes[id], Node::MemoryLoad(_))
							&& branch.nodes.iter().any(|node| {
								let mut used = false;
								node.for_each_outer(|link| used |= link.0 == load);
								used
							})
					})
					.count()
			})
			.sum()
	}

	#[test]
	fn hoists_load_known_in_parent() {
		let (mut nodes, m0) = setup();
		let (_, m1) = load(&mut nodes, m0, 0x10, LoadType::I32_U16);
		branches(&mut nodes, m1, nothing, read);
		assert!(hoist_loads_from_branches(&mut nodes));
		assert_eq!(used_branch_loads(&nodes), 0);
	}

	#[test]
	fn hoists_load_in_nested_branches_known_in_parent() {
		let nested: Body = |inner, memory| branches(inner, memory, nothing, |inner, memory| branches(inner, memory, read, nothing));
		let (mut nodes, m0) = setup();
		let m1 = write(&mut nodes, m0);
		branches(&mut nodes, m1, nested, nothing);
		assert!(hoist_loads_from_branches(&mut nodes));
		assert!(!hoist_loads_from_branches(&mut nodes));
		let (mut nodes, m0) = setup();
		branches(&mut nodes, m0, nested, nothing);
		assert!(!hoist_loads_from_branches(&mut nodes));
	}

	#[test]
	fn hoists_load_every_branch_performs() {
		let (mut nodes, m0) = setup();
		branches(&mut nodes, m0, read, read);
		assert!(hoist_loads_from_branches(&mut nodes));
		assert_eq!(used_branch_loads(&nodes), 0);
	}

	#[test]
	fn hoisting_reaches_a_fixpoint() {
		// the hoisted load is left dead in its branch; it must not be hoisted again
		let (mut nodes, m0) = setup();
		branches(&mut nodes, m0, read, read);
		assert!(hoist_loads_from_branches(&mut nodes));
		assert!(!hoist_loads_from_branches(&mut nodes));
	}

	#[test]
	fn keeps_speculative_load() {
		// only one branch loads and nothing proves the bytes are in bounds
		let (mut nodes, m0) = setup();
		branches(&mut nodes, m0, nothing, read);
		assert!(!hoist_loads_from_branches(&mut nodes));
		assert_eq!(used_branch_loads(&nodes), 1);
	}

	#[test]
	fn keeps_branch_load_after_branch_store() {
		let (mut nodes, m0) = setup();
		let (_, m1) = load(&mut nodes, m0, 0x10, LoadType::I32_U16);
		branches(&mut nodes, m1, nothing, |inner, memory| {
			let five = Node::add_i32_into(inner, 5);
			let stored = store(inner, memory, 0x10, five, StoreType::I32_I16);
			load(inner, stored, 0x10, LoadType::I32_U16).1
		});
		assert!(!hoist_loads_from_branches(&mut nodes));
		assert_eq!(used_branch_loads(&nodes), 1);
	}

	#[test]
	fn removes_overwritten_store() {
		let (mut nodes, m0) = setup();
		let zero = Node::add_i32_into(&mut nodes, 0);
		let one = Node::add_i32_into(&mut nodes, 1);
		let m1 = store(&mut nodes, m0, 0x10, zero, StoreType::I32_I16);
		let _ = store(&mut nodes, m1, 0x10, one, StoreType::I32_I16);
		assert!(eliminate_dead_stores(&mut nodes));
		assert_eq!(live_stores(&nodes), 1);
	}

	#[test]
	fn removes_store_overwritten_through_identities() {
		// the lifter's state join around a call: the memory lane passes through identities
		// between the two stores' fences
		let (mut nodes, m0) = setup();
		let zero = Node::add_i32_into(&mut nodes, 0);
		let one = Node::add_i32_into(&mut nodes, 1);
		let m1 = store(&mut nodes, m0, 0x10, zero, StoreType::I32_I16);
		let other = Node::add_null_into(&mut nodes);
		let join = Identity::add_into(&mut nodes, [other, m1].into_iter().collect());
		let again = Identity::add_into(&mut nodes, [Link(join, 1)].into_iter().collect());
		let _ = store(&mut nodes, Link(again, 0), 0x10, one, StoreType::I32_I16);
		assert!(eliminate_dead_stores(&mut nodes));
		assert_eq!(live_stores(&nodes), 1);
	}

	#[test]
	fn keeps_store_whose_memory_escapes_through_an_identity() {
		let (mut nodes, m0) = setup();
		let zero = Node::add_i32_into(&mut nodes, 0);
		let one = Node::add_i32_into(&mut nodes, 1);
		let m1 = store(&mut nodes, m0, 0x10, zero, StoreType::I32_I16);
		let join = Identity::add_into(&mut nodes, [m1].into_iter().collect());
		let _escape = Aggregate::add_into(&mut nodes, alloc::vec![Link(join, 0)]);
		let _ = store(&mut nodes, Link(join, 0), 0x10, one, StoreType::I32_I16);
		assert!(!eliminate_dead_stores(&mut nodes));
	}

	/// A store, an if/else that hands the memory to its branches, and a store of the same bytes
	/// on the if's memory output.
	fn store_branch_store(on_false: Body, on_true: Body) -> Vec<Node> {
		let (mut nodes, m0) = setup();
		let zero = Node::add_i32_into(&mut nodes, 0);
		let one = Node::add_i32_into(&mut nodes, 1);
		let m1 = store(&mut nodes, m0, 0x10, zero, StoreType::I32_I16);
		let condition = Node::add_i32_into(&mut nodes, 1);
		let matcher = Match::add_if_into(
			&mut nodes,
			alloc::vec![m1],
			condition,
			|inner, arguments| alloc::vec![on_false(inner, Link(arguments, 0))],
			|inner, arguments| alloc::vec![on_true(inner, Link(arguments, 0))],
		);
		let _ = store(&mut nodes, Link(matcher, 0), 0x10, one, StoreType::I32_I16);
		nodes
	}

	#[test]
	fn removes_store_overwritten_past_a_branch_that_carries_the_memory() {
		let mut nodes = store_branch_store(nothing, nothing);
		assert!(eliminate_dead_stores(&mut nodes));
		assert_eq!(live_stores(&nodes), 1);
	}

	/// A branch that hands the memory to an if/else of its own, which only carries it.
	fn nested_carry(inner: &mut Vec<Node>, memory: Link) -> Link {
		let condition = Node::add_i32_into(inner, 1);
		let nested = Match::add_if_into(
			inner,
			alloc::vec![memory],
			condition,
			|_, arguments| alloc::vec![Link(arguments, 0)],
			|_, arguments| alloc::vec![Link(arguments, 0)],
		);
		Link(nested, 0)
	}

	/// The same, with a read in one of the nested branches.
	fn nested_read(inner: &mut Vec<Node>, memory: Link) -> Link {
		let condition = Node::add_i32_into(inner, 1);
		let nested = Match::add_if_into(
			inner,
			alloc::vec![memory],
			condition,
			|_, arguments| alloc::vec![Link(arguments, 0)],
			|deeper, arguments| alloc::vec![read(deeper, Link(arguments, 0))],
		);
		Link(nested, 0)
	}

	#[test]
	fn removes_store_overwritten_past_nested_carrying_branches() {
		let mut nodes = store_branch_store(nested_carry, nothing);
		assert!(eliminate_dead_stores(&mut nodes));
		assert_eq!(live_stores(&nodes), 1);
	}

	#[test]
	fn keeps_store_a_nested_branch_reads() {
		let mut nodes = store_branch_store(nested_read, nothing);
		assert!(!eliminate_dead_stores(&mut nodes));
		assert_eq!(live_stores(&nodes), 2);
	}

	#[test]
	fn keeps_store_a_branch_reads() {
		let mut nodes = store_branch_store(nothing, read);
		assert!(!eliminate_dead_stores(&mut nodes));
		assert_eq!(live_stores(&nodes), 2);
	}

	#[test]
	fn unties_fence_after_dead_read() {
		// a buffer read left by a forwarded load: Fence(memory, buffer.state, buffer.state)
		let (mut nodes, m0) = setup();
		let content = Extract::add_into(&mut nodes, m0, 0);
		let (_, state) = MutableGet::add_into(&mut nodes, content);
		let fence = Fence::add_into(&mut nodes, [m0, state, state].into_iter().collect());
		assert!(untie_dead_reads(&mut nodes));
		assert!(matches!(nodes[fence as usize], Node::Identity(_)));
	}

	#[test]
	fn keeps_fence_after_used_read() {
		let (mut nodes, m0) = setup();
		let content = Extract::add_into(&mut nodes, m0, 0);
		let (buffer, state) = MutableGet::add_into(&mut nodes, content);
		let fence = Fence::add_into(&mut nodes, [m0, state].into_iter().collect());
		// a live use: reachable from an export (a root of the region)
		let user = Aggregate::add_into(&mut nodes, alloc::vec![buffer]);
		let _ = Export::add_into(&mut nodes, "used".into(), user);
		assert!(!untie_dead_reads(&mut nodes));
		assert!(matches!(nodes[fence as usize], Node::Fence(_)));
	}

	#[test]
	fn unties_fence_after_read_used_only_by_a_dead_node() {
		// the forwarded load stays in the region, dead, still naming its buffer
		let (mut nodes, m0) = setup();
		let content = Extract::add_into(&mut nodes, m0, 0);
		let (buffer, state) = MutableGet::add_into(&mut nodes, content);
		let _dead = Aggregate::add_into(&mut nodes, alloc::vec![buffer]);
		let fence = Fence::add_into(&mut nodes, [m0, state, state].into_iter().collect());
		let _ = Export::add_into(&mut nodes, "memory".into(), Link(fence, 0));
		assert!(untie_dead_reads(&mut nodes));
		assert!(matches!(nodes[fence as usize], Node::Identity(_)));
	}

	#[test]
	fn keeps_fence_joining_two_lanes() {
		// the lanes around a call: the ordering of the two is the point
		let (mut nodes, m0) = setup();
		let flags = Node::add_null_into(&mut nodes);
		let content = Extract::add_into(&mut nodes, m0, 0);
		let (_, state) = MutableGet::add_into(&mut nodes, content);
		let fence = Fence::add_into(&mut nodes, [m0, flags, state].into_iter().collect());
		assert!(!untie_dead_reads(&mut nodes));
		assert!(matches!(nodes[fence as usize], Node::Fence(_)));
	}

	#[test]
	fn removes_store_of_the_stored_value() {
		let (mut nodes, m0) = setup();
		let one = Node::add_i32_into(&mut nodes, 1);
		let again = Node::add_i32_into(&mut nodes, 1);
		let m1 = store(&mut nodes, m0, 0x10, one, StoreType::I32_I16);
		let _ = store(&mut nodes, m1, 0x10, again, StoreType::I32_I16);
		assert!(eliminate_redundant_stores(&mut nodes));
		assert_eq!(live_stores(&nodes), 1);
	}

	#[test]
	fn removes_store_of_the_loaded_value() {
		let (mut nodes, m0) = setup();
		let (loaded, m1) = load(&mut nodes, m0, 0x10, LoadType::I32_U16);
		let _ = store(&mut nodes, m1, 0x10, Link(loaded, 0), StoreType::I32_I16);
		assert!(eliminate_redundant_stores(&mut nodes));
		assert_eq!(live_stores(&nodes), 0);
	}

	#[test]
	fn keeps_store_of_another_value() {
		let (mut nodes, m0) = setup();
		let one = Node::add_i32_into(&mut nodes, 1);
		let two = Node::add_i32_into(&mut nodes, 2);
		let m1 = store(&mut nodes, m0, 0x10, one, StoreType::I32_I16);
		let _ = store(&mut nodes, m1, 0x10, two, StoreType::I32_I16);
		assert!(!eliminate_redundant_stores(&mut nodes));
		assert_eq!(live_stores(&nodes), 2);
	}

	#[test]
	fn keeps_store_after_a_call_like_sibling() {
		// an unknown sibling on the chain (a call's state) between the two stores
		let (mut nodes, m0) = setup();
		let one = Node::add_i32_into(&mut nodes, 1);
		let m1 = store(&mut nodes, m0, 0x10, one, StoreType::I32_I16);
		let call = Node::add_null_into(&mut nodes);
		let joined = Link(Fence::add_into(&mut nodes, [m1, call].into_iter().collect()), 0);
		let _ = store(&mut nodes, joined, 0x10, one, StoreType::I32_I16);
		assert!(!eliminate_redundant_stores(&mut nodes));
		assert_eq!(live_stores(&nodes), 2);
	}

	#[test]
	fn removes_branch_store_of_the_value_stored_before() {
		// var = 1; if (c) { var = 0; } else { var = 1; }: the else store rewrites the 1
		let (mut nodes, m0) = setup();
		let one = Node::add_i32_into(&mut nodes, 1);
		let m1 = store(&mut nodes, m0, 0x10, one, StoreType::I32_I16);
		let condition = Node::add_i32_into(&mut nodes, 1);
		let _ = Match::add_if_into(
			&mut nodes,
			alloc::vec![m1],
			condition,
			|inner, arguments| {
				let zero = Node::add_i32_into(inner, 0);
				alloc::vec![store(inner, Link(arguments, 0), 0x10, zero, StoreType::I32_I16)]
			},
			|inner, arguments| {
				let one = Node::add_i32_into(inner, 1);
				alloc::vec![store(inner, Link(arguments, 0), 0x10, one, StoreType::I32_I16)]
			},
		);
		assert!(eliminate_redundant_stores(&mut nodes));
		let Some(Node::Match(matcher)) = nodes.iter().find(|node| matches!(node, Node::Match(_))) else { unreachable!() };
		let stores: Vec<usize> = matcher.lock().branches.iter().map(|b| live_stores(&b.lock().nodes)).collect();
		assert_eq!(stores, alloc::vec![1, 0]);
	}

	#[test]
	fn keeps_store_read_before_overwrite() {
		let (mut nodes, m0) = setup();
		let zero = Node::add_i32_into(&mut nodes, 0);
		let one = Node::add_i32_into(&mut nodes, 1);
		let m1 = store(&mut nodes, m0, 0x10, zero, StoreType::I32_I16);
		let (_, m2) = load(&mut nodes, m1, 0x10, LoadType::I32_U16);
		let _ = store(&mut nodes, m2, 0x10, one, StoreType::I32_I16);
		assert!(!eliminate_dead_stores(&mut nodes));
		assert_eq!(live_stores(&nodes), 2);
	}

	#[test]
	fn keeps_store_whose_memory_escapes() {
		// the memory value after the store also feeds something other than the chain
		let (mut nodes, m0) = setup();
		let zero = Node::add_i32_into(&mut nodes, 0);
		let one = Node::add_i32_into(&mut nodes, 1);
		let m1 = store(&mut nodes, m0, 0x10, zero, StoreType::I32_I16);
		let _escape = Aggregate::add_into(&mut nodes, alloc::vec![m1]);
		let _ = store(&mut nodes, m1, 0x10, one, StoreType::I32_I16);
		assert!(!eliminate_dead_stores(&mut nodes));
	}
}
