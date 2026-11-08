//! Store-to-load forwarding and dead-store elimination along a memory's fence chain.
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

use core::iter;

use hashbrown::HashMap;
use ir_graph::{
	Link, Node,
	operation::{
		Identity, LoadType, MemoryLoad, MemoryStore, StoreType,
		integer::{BinaryOperation, BinaryOperator, Type},
	},
	tracer::identity_source,
};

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

/// Every load/store node's state link, grouped by the memory value it accesses. Accesses the
/// passes cannot resolve (non-constant offset, other widths) are recorded too, so they still
/// block the walks.
fn accesses_by_memory(nodes: &[Node]) -> HashMap<Link, Vec<Link>> {
	let mut map: HashMap<Link, Vec<Link>> = HashMap::new();
	for (id, node) in nodes.iter().enumerate() {
		let Some((reference, state_port)) = access_reference(node) else {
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

/// What one fence sibling means for `target` on memory value `memory`.
enum Sibling {
	/// A buffer read, a load, or a store to disjoint bytes of the same memory value.
	Transparent,
	/// A load overlapping the target bytes.
	Reads,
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

/// Forwards each load from the most recent store to the same bytes on its memory's chain.
///
/// # Panics
///
/// Panics if a node index does not fit in `u32`, which the graph never produces.
#[must_use = "propagate whether this pass changed the graph"]
pub fn forward_loads(nodes: &mut Vec<Node>) -> bool {
	let accesses = accesses_by_memory(nodes);
	let mut changed = false;
	for id in 0..nodes.len() {
		let Some((access, Kind::Load(mask))) = access_of(nodes, id) else {
			continue;
		};
		let Some(stored) = store_before(nodes, &accesses, &access) else {
			continue;
		};
		let value = mask.map_or(stored, |mask| {
			let mask = Node::add_i32_into(nodes, mask);
			BinaryOperation::add_into(nodes, stored, mask, Type::I32, BinaryOperator::And)
		});
		// the load's state carried only the ordering of its buffer read
		let sources = [value, Link(access.buffer, 1)].into_iter().collect();
		nodes[id] = Node::Identity(Identity { sources });
		changed = true;
	}
	changed
}

fn store_before(nodes: &[Node], accesses: &HashMap<Link, Vec<Link>>, access: &Access) -> Option<Link> {
	// `current` is the memory value the load reads: a fence output port
	let mut current = access.memory;
	for _ in 0..WALK_LIMIT {
		let sources = fence_sources(nodes, current)?;
		let port = usize::from(current.1);
		let previous = identity_source(nodes, sources[port]);
		if !all_ordered_by(nodes, accesses, previous, &sources) {
			return None;
		}
		let mut writer = None;
		for (slot, &sibling) in sources.iter().enumerate() {
			if slot == port {
				continue;
			}
			match classify(nodes, sibling, previous, access) {
				Sibling::Transparent | Sibling::Reads => {}
				Sibling::Writes(store) if writer.is_none() => writer = Some(store),
				Sibling::Writes(_) | Sibling::Opaque => return None,
			}
		}
		if let Some(store) = writer {
			let Node::MemoryStore(store) = &nodes[index(store)] else {
				return None;
			};
			return Some(store.source);
		}
		current = previous;
	}
	None
}

/// Removes each store whose bytes are stored again before anything can read them.
///
/// # Panics
///
/// Panics if a node index does not fit in `u32`, which the graph never produces.
#[must_use = "propagate whether this pass changed the graph"]
pub fn eliminate_dead_stores(nodes: &mut [Node]) -> bool {
	let accesses = accesses_by_memory(nodes);
	// for each node, the (user, link) pairs that read one of its ports
	let mut users: Vec<Vec<(u32, Link)>> = Vec::new();
	users.resize_with(nodes.len(), Vec::new);
	for (id, node) in nodes.iter().enumerate() {
		node.for_each_outer(|link| {
			users[index(link.0)].push((u32::try_from(id).unwrap(), link));
		});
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

/// The single fence that consumes `memory` (forwarding it on some port), and that port.
fn next_fence(nodes: &[Node], users: &[Vec<(u32, Link)>], memory: Link) -> Option<(u32, usize)> {
	let mut found = None;
	for &(user, link) in &users[index(memory.0)] {
		if identity_source(nodes, link) != memory {
			continue;
		}
		let consumer = &nodes[index(user)];
		// the next access's buffer read
		if matches!(consumer, Node::Extract(_)) {
			continue;
		}
		// anything but a fence lets the memory value escape: region results, calls, aggregates
		let Node::Fence(fence) = consumer else {
			return None;
		};
		let port = (0..fence.sources.len()).find(|&slot| identity_source(nodes, fence.sources[slot]) == memory)?;
		if found.replace((user, port)).is_some_and(|previous| previous != (user, port)) {
			return None;
		}
	}
	found
}

fn overwritten(nodes: &[Node], users: &[Vec<(u32, Link)>], accesses: &HashMap<Link, Vec<Link>>, store: &Access) -> bool {
	// the store's own fence must order every access to its memory value
	let Some((mut fence, mut port)) = next_fence(nodes, users, store.memory) else {
		return false;
	};
	let Some(own_sources) = fence_sources(nodes, Link(fence, 0)) else {
		return false;
	};
	if !all_ordered_by(nodes, accesses, store.memory, &own_sources) {
		return false;
	}
	for _ in 0..WALK_LIMIT {
		let memory = Link(fence, u16::try_from(port).unwrap());
		let Some((next, next_port)) = next_fence(nodes, users, memory) else {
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
				Sibling::Reads | Sibling::Opaque => return false,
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
		operation::{Aggregate, Extract, Fence, LoadType, Location, MemoryLoad, MemoryStore, MutableGet, StoreType},
	};

	use super::{eliminate_dead_stores, forward_loads};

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
