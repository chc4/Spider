//! Abstract interpretation of a region tree over a pluggable domain.
//!
//! One walk gives an abstract value to every output port of every node of a region and of the
//! regions nested in it. A [`Domain`] gives the values of ordinary operations and of calls, and
//! the walker handles the structure. A region's arguments, identities and fences pass their
//! values through. Each branch of a match sees the match's arguments, and the match's outputs are
//! the join of what its branches return. A match whose condition the domain tells takes only the
//! branch it selects. A loop's body is interpreted once per round, and each round widens the
//! carried values with what the body returns on the paths that may repeat until they reach a
//! fixpoint. The loop's outputs are what the body returns at the fixpoint on the paths that may
//! leave it. [`Domain::selected`] of the body's continuation condition tells which paths repeat:
//! branch 0 leaves the loop and any other repeats it. A domain may also thread an effect state
//! through the nodes of each region. The state enters every branch of a match and the states
//! the branches leave are joined. Around a loop the state iterates with the carried values.
//!
//! A path ends at a trap, at a call that does not return, and in a loop it never leaves. The walk
//! still gives values to the nodes past the end, but the values and state of paths that end join
//! only with those of other paths that end.
//!
//! An output of a match or a loop may decide which branch a later match of the same region takes,
//! as when structuring merges the exits of a loop into one and dispatches on which exit was taken.
//! Joining the paths that give such a selector different values would send every path through
//! every branch of the later match. The walk instead keeps those paths apart until the last node
//! that uses the selector: each partition of the paths carries its own values and state, and each
//! takes only the branch its selector values select. A selector is a match's condition, a value a
//! selector is computed from, or an argument of a branch or loop body that is a selector there. A
//! branch or loop body whose results become selectors keeps its paths apart by those results in
//! the same way. The rounds of a loop join the paths that repeat it, so the values it carries
//! around are not kept apart. Past a bound on the partitions of a region the walk joins them.
//!
//! Nodes are visited in a topological order the walker computes. Index order is not one: the
//! rewrites of an optimization round append the nodes they create, so a node may use a node with
//! a higher index.
//!
//! Every function nested in the interpreted region is interpreted for the arguments that its
//! [`Summary::arguments`] gives. They are unknown unless the domain names them. The domain makes a
//! [`Summary`] of what the function returns and the state it leaves, and each call of the function
//! applies that summary to what the caller knows at the call. The summary tells whether the call
//! returns. A function has no summary until it is interpreted, and from then on its summary only
//! grows, because each new summary is widened with the previous one. A function is interpreted
//! again whenever the summary of a function it calls changes, until no summary changes.
//! A call of a function that waits to be interpreted interprets it first, so a callee is summarized
//! before the calls to it whatever order the functions come in. Functions that call each other
//! are the exception: a call of a function being interpreted applies the summary it has so far, and
//! does not return while it has none.
//! [`interpret_local`] skips all of this: it leaves the nested functions uninterpreted and sends
//! every call to [`Domain::apply`].

use alloc::{
	collections::{BTreeMap, BTreeSet},
	sync::{Arc, Weak},
};
use core::any::Any;

use hashbrown::HashMap;
use ir_graph::{
	Link, Node, Region,
	Shape,
	operation::{Apply, Fence, Identity},
	region::{Branch, Function, Match, Repeat, function},
	region_driver,
};
use parking_lot::{ArcMutexGuard, Mutex};
use set::Set;

/// Abstract values ordered by what they may stand for.
pub trait Lattice: Clone + PartialEq {
	/// What either may be.
	#[must_use]
	fn join(&self, other: &Self) -> Self;

	/// The value a fixpoint iteration moves to from `self` when round number `round` gives `next`,
	/// counting rounds from 0. It is at least the join of both. A lattice of infinite height
	/// overrides it so that every iteration ends.
	#[must_use]
	fn widen(&self, next: &Self, round: u32) -> Self {
		let _ = round;
		self.join(next)
	}
}

impl Lattice for () {
	fn join(&self, (): &Self) -> Self {}
}

/// Element by element. Both sides have the same length.
impl<T: Lattice> Lattice for Vec<T> {
	fn join(&self, other: &Self) -> Self {
		assert_eq!(self.len(), other.len(), "joined values have the same ports");
		self.iter().zip(other).map(|(value, other)| value.join(other)).collect()
	}

	fn widen(&self, next: &Self, round: u32) -> Self {
		assert_eq!(self.len(), next.len(), "widened values have the same ports");
		self.iter().zip(next).map(|(value, next)| value.widen(next, round)).collect()
	}
}

/// Nothing joins as the least value.
impl<T: Lattice> Lattice for Option<T> {
	fn join(&self, other: &Self) -> Self {
		match (self, other) {
			(Some(one), Some(other)) => Some(one.join(other)),
			(one, other) => one.clone().or_else(|| other.clone()),
		}
	}

	fn widen(&self, next: &Self, round: u32) -> Self {
		match (self, next) {
			(Some(one), Some(next)) => Some(one.widen(next, round)),
			(one, next) => one.clone().or_else(|| next.clone()),
		}
	}
}

impl<A: Lattice, B: Lattice> Lattice for (A, B) {
	fn join(&self, other: &Self) -> Self {
		(self.0.join(&other.0), self.1.join(&other.1))
	}

	fn widen(&self, next: &Self, round: u32) -> Self {
		(self.0.widen(&next.0, round), self.1.widen(&next.1, round))
	}
}

/// An abstract domain: the values and effects of the nodes the walker does not interpret itself.
pub trait Domain: Sized {
	/// The abstract value of one output port.
	type Value: Lattice;
	/// The effect state threaded through the nodes of each region. A domain without one uses `()`.
	type State: Lattice;
	/// What interpreting a function tells the calls to it. A domain that does not follow calls uses
	/// [`Opaque`].
	type Summary: Summary<Self>;

	/// The value that stands for anything.
	fn top(&self) -> Self::Value;

	/// The state that stands for anything.
	fn top_state(&self) -> Self::State;

	/// The values of the output ports of an ordinary operation. `operands` has the values of every
	/// node the operation uses. `state` is the state before the operation, and the transfer updates
	/// it to the state after.
	fn transfer(&self, node: &Node, operands: &RegionFacts<Self>, state: &mut Self::State) -> Vec<Self::Value>;

	/// The branch a match takes when its condition has this value, if the value tells. Only that
	/// branch is then interpreted. By default every branch may be taken.
	fn selected(&self, condition: &Self::Value) -> Option<usize> {
		let _ = condition;
		None
	}

	/// The function a call calls, when the values of its operands tell. A call of a function
	/// interpreted in the same tree applies that function's summary, and any other call goes to
	/// [`Domain::apply`]. By default no call is resolved.
	fn callee(&self, apply: &Apply, operands: &RegionFacts<Self>) -> Option<Arc<Mutex<Function>>> {
		let _ = (apply, operands);
		None
	}

	/// The values of the results of a call of a function that is not interpreted, such as an
	/// import, with `state` updated from before the call to after it. By default nothing is known
	/// of the results or of the state after the call.
	fn apply(&self, apply: &Apply, operands: &RegionFacts<Self>, state: &mut Self::State) -> Vec<Self::Value> {
		let _ = operands;
		*state = self.top_state();
		vec![self.top(); usize::from(apply.result_count)]
	}
}

/// What interpreting a function tells the calls to it. A function is interpreted for
/// [`Summary::arguments`] from [`Summary::entry_state`]. Its summary is made from what its paths
/// that return give and leave, and from the states its other paths end in. Each call applies the
/// summary to what its caller knows at the call.
pub trait Summary<D: Domain>: Lattice {
	/// The values a function is interpreted for. A summary that relates what a function returns to
	/// its arguments names them here, so that a call can put the caller's values in their place. By
	/// default every argument is unknown.
	fn arguments(domain: &D, function: &Arc<Mutex<Function>>, count: usize) -> Vec<D::Value> {
		let _ = function;
		vec![domain.top(); count]
	}

	/// The state a function is interpreted from to make its summary.
	fn entry_state(domain: &D) -> D::State;

	/// The summary of a function. `returned` has the values of its results and the state its paths
	/// that return leave, if any path returns. `ended` is the join of the states its other paths
	/// end in, if any path ends.
	fn of(domain: &D, returned: Option<(Vec<D::Value>, D::State)>, ended: Option<D::State>) -> Self;

	/// The values of a call's results, with `state` updated from before the call to after it, or
	/// nothing when the call does not return. `operands` has the caller's values at the call.
	fn apply(&self, domain: &D, apply: &Apply, operands: &RegionFacts<D>, state: &mut D::State) -> Option<Vec<D::Value>>;
}

/// The summary of a domain that does not follow calls: a call's results and the state after it are
/// unknown.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Opaque;

impl Lattice for Opaque {
	fn join(&self, _: &Self) -> Self {
		Self
	}
}

impl<D: Domain> Summary<D> for Opaque {
	fn entry_state(domain: &D) -> D::State {
		domain.top_state()
	}

	fn of(_: &D, _: Option<(Vec<D::Value>, D::State)>, _: Option<D::State>) -> Self {
		Self
	}

	fn apply(&self, domain: &D, apply: &Apply, _: &RegionFacts<D>, state: &mut D::State) -> Option<Vec<D::Value>> {
		*state = domain.top_state();
		Some(vec![domain.top(); usize::from(apply.result_count)])
	}
}

/// The abstract values of a region's output ports.
pub struct RegionFacts<D: Domain> {
	/// Each node's values, one per output port.
	values: Vec<Vec<D::Value>>,
}

impl<D: Domain> Clone for RegionFacts<D> {
	fn clone(&self) -> Self {
		Self { values: self.values.clone() }
	}
}

impl<D: Domain> PartialEq for RegionFacts<D> {
	fn eq(&self, other: &Self) -> bool {
		self.values == other.values
	}
}

impl<D: Domain> Lattice for RegionFacts<D> {
	fn join(&self, other: &Self) -> Self {
		Self { values: self.values.join(&other.values) }
	}
}

impl<D: Domain> RegionFacts<D> {
	/// The value at `link`.
	///
	/// # Panics
	///
	/// Panics if `link` is not an output port of a node whose values are computed: during a walk,
	/// only the nodes before the current one in the walk's order are.
	#[must_use]
	pub fn value(&self, link: Link) -> &D::Value {
		self.values
			.get(usize::try_from(link.0).unwrap())
			.and_then(|values| values.get(usize::from(link.1)))
			.unwrap_or_else(|| panic!("the value at {link:?} is not computed"))
	}

	/// Computes the values of the nodes appended to the region after these facts were made, in
	/// index order. `nodes` is the whole region. The facts stay valid for it only if every node
	/// they already cover still has the values they give it, as when a rewrite replaces a node
	/// with an identity of an equal value. Each appended node may use only the nodes before it.
	/// The state before an appended operation is not known, so it is transferred from the
	/// domain's top state.
	///
	/// # Panics
	///
	/// Panics if an appended node is a region, a region boundary or a call, since those are not
	/// pure operations, if it uses a node after it, or if `nodes` has fewer nodes than the facts.
	pub fn extend(&mut self, domain: &D, nodes: &[Node]) {
		for node in &nodes[self.values.len()..] {
			let not_pure = || panic!("node {} appended to an interpreted region is not a pure operation", self.values.len());
			let values = match node {
				Node::Identity(Identity { sources }) | Node::Fence(Fence { sources }) => self.values_of(sources),
				Node::FunctionArguments(_)
				| Node::BranchArguments(_)
				| Node::RepeatArguments(_)
				| Node::FunctionResults(_)
				| Node::Apply(_) => not_pure(),
				_ if !matches!(node.shape(), Shape::Plain) => not_pure(),
				_ => {
					let values = domain.transfer(node, self, &mut domain.top_state());
					assert_eq!(values.len(), usize::from(node.result_count()), "a node has a value per output port");
					values
				}
			};
			self.values.push(values);
		}
	}

	fn values_of(&self, links: &[Link]) -> Vec<D::Value> {
		links.iter().map(|&link| self.value(link).clone()).collect()
	}
}

/// The facts of every region of an interpreted tree, and the summaries of its functions.
pub struct Interpretation<D: Domain> {
	regions: HashMap<usize, Interpreted<D>>,
	summaries: HashMap<usize, D::Summary>,
}

struct Interpreted<D: Domain> {
	/// The region's address is its key, and this keeps the allocation from being reused.
	_allocation: Weak<dyn Any>,
	facts: RegionFacts<D>,
}

impl<D: Domain> Interpretation<D> {
	/// The facts of a function's body.
	#[must_use]
	pub fn function(&self, function: &Arc<Mutex<Function>>) -> Option<&RegionFacts<D>> {
		self.facts(function)
	}

	/// The facts of a branch of a match, under the match's arguments.
	#[must_use]
	pub fn branch(&self, branch: &Arc<Mutex<Branch>>) -> Option<&RegionFacts<D>> {
		self.facts(branch)
	}

	/// The facts of a loop's body, under the loop's carried values at the fixpoint.
	#[must_use]
	pub fn repeat(&self, repeat: &Arc<Mutex<Repeat>>) -> Option<&RegionFacts<D>> {
		self.facts(repeat)
	}

	/// The facts of a region of any kind.
	#[must_use]
	pub fn region(&self, region: &Region) -> Option<&RegionFacts<D>> {
		self.regions.get(&region_address(region)).map(|interpreted| &interpreted.facts)
	}

	/// The facts of a region of any kind, to [`RegionFacts::extend`] as nodes are appended to it.
	#[must_use]
	pub fn region_mut(&mut self, region: &Region) -> Option<&mut RegionFacts<D>> {
		self.regions.get_mut(&region_address(region)).map(|interpreted| &mut interpreted.facts)
	}

	/// The summary of a function.
	#[must_use]
	pub fn summary(&self, function: &Arc<Mutex<Function>>) -> Option<&D::Summary> {
		self.summaries.get(&address(function))
	}

	fn facts<T>(&self, region: &Arc<Mutex<T>>) -> Option<&RegionFacts<D>> {
		self.regions.get(&address(region)).map(|interpreted| &interpreted.facts)
	}
}

/// Interprets a function and every region in it for its summary's arguments, starting from the
/// domain's summary entry state. The function gets a summary, as the functions nested in it do.
#[must_use]
pub fn interpret<D: Domain>(domain: &D, function: &Arc<Mutex<Function>>) -> Interpretation<D> {
	let region = Region::Function(Mutex::lock_arc(function));
	let arguments = D::Summary::arguments(domain, function, argument_count(region.nodes()));

	let functions = nested_functions(&region);
	run(domain, &region, &arguments, &D::Summary::entry_state(domain), functions, Some(function))
}

/// Interprets a region for the given values of its arguments and the state at its start, and
/// every region in it.
///
/// # Panics
///
/// Panics if `arguments` does not have one value per argument of the region.
#[must_use]
pub fn interpret_region<D: Domain>(
	domain: &D,
	region: &Region,
	arguments: &[D::Value],
	state: &D::State,
) -> Interpretation<D> {
	run(domain, region, arguments, state, nested_functions(region), None)
}

/// Interprets a region for the given values of its arguments and the state at its start, and
/// the matches and loops in it. A function nested in the region is a value only: its body is not
/// interpreted, and every call goes to [`Domain::apply`].
///
/// # Panics
///
/// Panics if `arguments` does not have one value per argument of the region.
#[must_use]
pub fn interpret_local<D: Domain>(
	domain: &D,
	region: &Region,
	arguments: &[D::Value],
	state: &D::State,
) -> Interpretation<D> {
	run(domain, region, arguments, state, Vec::new(), None)
}

/// The functions nested in a region at any depth, each after the functions nested in it.
fn nested_functions(region: &Region) -> Vec<Arc<Mutex<Function>>> {
	let mut functions = Vec::new();
	for node in region.nodes() {
		region_driver::run_node(node, &mut |nested| {
			if let Region::Function(guard) = &nested {
				functions.push(Arc::clone(ArcMutexGuard::mutex(guard)));
			}
		});
	}
	functions
}

fn address<T>(region: &Arc<Mutex<T>>) -> usize {
	Arc::as_ptr(region).addr()
}

fn region_address(region: &Region) -> usize {
	match region {
		Region::Function(guard) => address(ArcMutexGuard::mutex(guard)),
		Region::Branch(guard) => address(ArcMutexGuard::mutex(guard)),
		Region::Repeat(guard) => address(ArcMutexGuard::mutex(guard)),
	}
}

/// The number of arguments of the region with these nodes.
#[must_use]
pub fn argument_count(nodes: &[Node]) -> usize {
	usize::from(nodes[usize::try_from(Function::ARGUMENTS_ID).unwrap()].result_count())
}

/// Interprets `functions` and then `root`, each again whenever a summary it asked for changes.
/// `functions` are functions nested in `root`, each after the functions nested in it, and a call
/// of any other function goes to the domain. When `root` is the body of a function interpreted for
/// its summary's arguments from the entry state, `summarized` is that function and the results of
/// `root` are its summary.
fn run<D: Domain>(
	domain: &D,
	root: &Region,
	arguments: &[D::Value],
	state: &D::State,
	functions: Vec<Arc<Mutex<Function>>>,
	summarized: Option<&Arc<Mutex<Function>>>,
) -> Interpretation<D> {
	let root_unit = functions.len();
	let mut units: HashMap<usize, usize> = functions.iter().enumerate().map(|(unit, function)| (address(function), unit)).collect();
	if let Some(function) = summarized {
		units.insert(address(function), root_unit);
	}

	let summarized_functions: Vec<&Arc<Mutex<Function>>> = functions.iter().chain(summarized).collect();
	let mut walker = Walker {
		domain,
		regions: (0..=root_unit).map(|_| HashMap::new()).collect(),
		walk: Walk::new(root_unit),
		units,
		summaries: vec![None; root_unit + 1],
		functions: functions.clone(),
		dependents: vec![BTreeSet::new(); root_unit + 1],
		updates: vec![0; root_unit + 1],
		queue: (0..=root_unit).collect(),
		active: vec![false; root_unit],
		plans: HashMap::new(),
	};
	while let Some(unit) = walker.queue.pop_first() {
		if unit != root_unit {
			walker.summarize(unit);
			continue;
		}
		walker.walk = Walk::new(unit);
		let returned = walker.root(root, arguments, state.clone());
		let walk = core::mem::replace(&mut walker.walk, Walk::new(unit));
		walker.regions[unit] = walk.regions;
		if summarized.is_some() {
			walker.update(unit, D::Summary::of(domain, returned, walk.ended));
		}
	}

	let summaries = summarized_functions
		.iter()
		.zip(walker.summaries)
		.filter_map(|(function, summary)| Some((address(function), summary?)))
		.collect();
	Interpretation { regions: walker.regions.into_iter().flatten().collect(), summaries }
}

struct Walker<'domain, D: Domain> {
	domain: &'domain D,
	/// The facts of each unit's regions from its last walk.
	regions: Vec<HashMap<usize, Interpreted<D>>>,
	/// The walk of the unit being interpreted.
	walk: Walk<D>,
	/// The unit of each summarized function, by address.
	units: HashMap<usize, usize>,
	/// Each unit's summary, once it has been interpreted.
	summaries: Vec<Option<D::Summary>>,
	/// The nested functions by unit. The root is not among them: it stays locked for the whole run,
	/// so a call of it is never interpreted first.
	functions: Vec<Arc<Mutex<Function>>>,
	/// The units that applied each unit's summary.
	dependents: Vec<BTreeSet<usize>>,
	/// How many times each unit's summary has been widened.
	updates: Vec<u32>,
	/// The units that wait to be interpreted.
	queue: BTreeSet<usize>,
	/// Whether each nested function is being interpreted.
	active: Vec<bool>,
	/// The plan of each region walked so far, by its address and the result ports kept apart.
	plans: HashMap<(usize, Vec<u16>), Arc<Plan>>,
}

/// One walk of a unit.
struct Walk<D: Domain> {
	unit: usize,
	/// The facts of the regions walked so far, each the join of every visit to it in the walk.
	regions: HashMap<usize, Interpreted<D>>,
	/// The join of the states the paths that ended so far end in.
	ended: Option<D::State>,
}

impl<D: Domain> Walk<D> {
	fn new(unit: usize) -> Self {
		Self { unit, regions: HashMap::new(), ended: None }
	}
}

/// A partition of the paths through a region: what they give, the state they leave, and whether
/// any of them goes on. See the module docs.
#[derive(Clone, PartialEq)]
struct Paths<T, S> {
	values: T,
	state: S,
	live: bool,
}

impl<T: Lattice, S: Lattice> Lattice for Paths<T, S> {
	fn join(&self, other: &Self) -> Self {
		Self { values: self.values.join(&other.values), state: self.state.join(&other.state), live: self.live || other.live }
	}
}

/// The paths of a partition partway through a region, with the values of the nodes walked so far.
type Partition<D> = Paths<RegionFacts<D>, <D as Domain>::State>;

/// The paths of a partition at the end of a region, with the values of its results.
type Exit<D> = Paths<Vec<<D as Domain>::Value>, <D as Domain>::State>;

/// The most partitions a region's walk keeps apart. Past it the live partitions are joined, so that
/// a region with many selectors is walked a bounded number of times.
const MAX_PARTITIONS: usize = 16;

/// How the walk visits a region's nodes, and which of their outputs keep its paths apart.
struct Plan {
	/// The ids of the region's nodes, each after every node it uses.
	order: Vec<usize>,
	/// The position of each node in `order`.
	positions: Vec<usize>,
	/// The links the region returns, ending with a loop body's continuation condition.
	results: Vec<Link>,
	/// Each selector with the position in `order` of the last node that uses it. A selector among
	/// the results is live to the end. See the module docs.
	selectors: BTreeMap<Link, usize>,
	/// The ports of the region's arguments that are selectors.
	arguments: Vec<u16>,
}

impl Plan {
	/// The output ports of node `id` that are selectors.
	fn ports(&self, id: usize) -> Vec<u16> {
		let id = u32::try_from(id).unwrap();
		self.selectors.range(Link(id, 0)..=Link(id, u16::MAX)).map(|(link, _)| link.1).collect()
	}

	/// The values of the selectors live after the node at `position`, or nothing for paths that do
	/// not go on. A live selector is computed by then and is still used after.
	fn key<D: Domain>(&self, position: usize, partition: &Partition<D>) -> Option<Vec<D::Value>> {
		partition.live.then(|| {
			self.selectors
				.iter()
				.filter(|&(link, &last)| self.positions[usize::try_from(link.0).unwrap()] <= position && last > position)
				.map(|(&link, _)| partition.values.value(link).clone())
				.collect()
		})
	}
}

/// Joins the items that `key` gives equal keys.
fn merge<T: Lattice, K: PartialEq>(items: Vec<T>, key: impl Fn(&T) -> K) -> Vec<T> {
	let mut merged: Vec<(K, T)> = Vec::new();
	for item in items {
		let key = key(&item);
		match merged.iter_mut().find(|(other, _)| *other == key) {
			Some((_, joined)) => *joined = joined.join(&item),
			None => merged.push((key, item)),
		}
	}
	merged.into_iter().map(|(_, item)| item).collect()
}

/// Joins the live partitions when there are more than [`MAX_PARTITIONS`].
fn bounded<D: Domain>(partitions: Vec<Partition<D>>) -> Vec<Partition<D>> {
	if partitions.iter().filter(|partition| partition.live).count() <= MAX_PARTITIONS {
		return partitions;
	}
	merge(partitions, |partition| partition.live)
}

/// A loop body's exit without the continuation condition at its end, and the condition.
fn continuation<D: Domain>(mut exit: Exit<D>) -> (Exit<D>, D::Value) {
	let condition = exit.values.pop().expect("a loop body's results end with its continuation condition");
	(exit, condition)
}

/// What the paths that go on past a region give and the state they leave, if any path does.
fn returned<D: Domain>(exits: Vec<Exit<D>>) -> Option<(Vec<D::Value>, D::State)> {
	let exit = exits.into_iter().filter(|exit| exit.live).reduce(|joined, exit| joined.join(&exit))?;
	Some((exit.values, exit.state))
}

/// The links the results boundary of the region with these nodes returns, and the continuation
/// condition of a loop body.
fn results_of(nodes: &[Node]) -> (&[Link], Option<Link>) {
	nodes
		.iter()
		.find_map(|node| match node.shape() {
			Shape::BranchResults(boundary) => Some((boundary.sources.as_slice(), None)),
			Shape::RepeatResults(boundary) => Some((boundary.sources.as_slice(), Some(boundary.condition))),
			Shape::Plain => match node {
				Node::FunctionResults(function::Results { sources, .. }) => Some((sources.as_slice(), None)),
				_ => None,
			},
			_ => None,
		})
		.expect("a region has a results boundary")
}

impl<D: Domain> Walker<'_, D> {
	/// Interprets a nested function for its summary.
	fn summarize(&mut self, unit: usize) {
		self.queue.remove(&unit);
		self.active[unit] = true;
		let caller = core::mem::replace(&mut self.walk, Walk::new(unit));
		let function = Arc::clone(&self.functions[unit]);
		let guard = function.lock();
		let arguments = D::Summary::arguments(self.domain, &function, argument_count(&guard.nodes));
		let exits = self.region(&function, &guard.nodes, &arguments, D::Summary::entry_state(self.domain), true, &[]);
		drop(guard);
		self.active[unit] = false;
		let walk = core::mem::replace(&mut self.walk, caller);
		self.regions[unit] = walk.regions;
		self.update(unit, D::Summary::of(self.domain, returned::<D>(exits), walk.ended));
	}

	/// Widens a unit's summary with a new one. The units that applied the summary wait to be
	/// interpreted again if it changes.
	/// Ends the paths of a partition in the state they are in, unless they ended before.
	fn end(&mut self, partition: &mut Partition<D>) {
		if partition.live {
			partition.live = false;
			self.ended(&partition.state);
		}
	}

	/// Records that paths ended in `state`.
	fn ended(&mut self, state: &D::State) {
		let ended = self.walk.ended.take();
		self.walk.ended = Some(ended.map_or_else(|| state.clone(), |ended| ended.join(state)));
	}

	fn update(&mut self, unit: usize, summary: D::Summary) {
		let next = match &self.summaries[unit] {
			Some(known) => known.widen(&summary, self.updates[unit]),
			None => summary,
		};
		self.updates[unit] += 1;
		if self.summaries[unit].as_ref() != Some(&next) {
			self.summaries[unit] = Some(next);
			self.queue.extend(self.dependents[unit].iter().copied());
		}
	}

	fn root(&mut self, region: &Region, arguments: &[D::Value], state: D::State) -> Option<(Vec<D::Value>, D::State)> {
		returned::<D>(match region {
			Region::Function(guard) => self.region(ArcMutexGuard::mutex(guard), &guard.nodes, arguments, state, true, &[]),
			Region::Branch(guard) => self.region(ArcMutexGuard::mutex(guard), &guard.nodes, arguments, state, true, &[]),
			Region::Repeat(guard) => self
				.region(ArcMutexGuard::mutex(guard), &guard.nodes, arguments, state, true, &[])
				.into_iter()
				.map(|exit| continuation::<D>(exit).0)
				.collect(),
		})
	}

	/// The plan of the region at `region` with these nodes, keeping its paths apart by the results
	/// at the `exits` ports.
	fn plan(&mut self, region: usize, nodes: &[Node], exits: &[u16]) -> Arc<Plan> {
		let key = (region, exits.to_vec());
		if let Some(plan) = self.plans.get(&key) {
			return Arc::clone(plan);
		}
		let plan = stacker::maybe_grow(0x1_0000, 0x10_0000, || {
			let order = order(nodes);
			let mut positions = vec![0; nodes.len()];
			for (position, &id) in order.iter().enumerate() {
				positions[id] = position;
			}
			let (sources, condition) = results_of(nodes);
			let results: Vec<Link> = sources.iter().copied().chain(condition).collect();
			let mut selectors: BTreeMap<Link, usize> = exits.iter().map(|&port| (results[usize::from(port)], usize::MAX)).collect();
			selectors.extend(condition.map(|condition| (condition, usize::MAX)));
			let mut plan = Plan { order, positions, results, selectors, arguments: Vec::new() };
			for position in (0..plan.order.len()).rev() {
				let id = plan.order[position];
				let used = self.selecting(&nodes[id], &plan.ports(id));
				for link in used {
					plan.selectors.entry(link).or_insert(position);
				}
			}
			plan.arguments = plan.ports(usize::try_from(Function::ARGUMENTS_ID).unwrap());
			Arc::new(plan)
		});
		self.plans.insert(key, Arc::clone(&plan));
		plan
	}

	/// The links that `node` uses whose values decide which branch a match takes in it or after it,
	/// given that the outputs of `node` at the `selectors` ports do.
	fn selecting(&mut self, node: &Node, selectors: &[u16]) -> Vec<Link> {
		match node.shape() {
			Shape::Match(matcher) => {
				let matcher = matcher.lock();
				let mut used = vec![matcher.condition];
				for branch in &matcher.branches {
					let guard = branch.lock();
					let inner = self.plan(address(branch), &guard.nodes, selectors);
					used.extend(inner.arguments.iter().map(|&port| matcher.arguments[usize::from(port)]));
				}
				used
			}
			Shape::Repeat(repeat) => {
				let guard = repeat.lock();
				let inner = self.plan(address(repeat), &guard.nodes, selectors);
				inner.arguments.iter().map(|&port| guard.arguments[usize::from(port)]).collect()
			}
			_ if selectors.is_empty() => Vec::new(),
			_ => {
				let mut used = Vec::new();
				node.for_each_outer(|link| used.push(link));
				used
			}
		}
	}

	/// Interprets the nodes of `region` and records their facts. Returns its exits, one for each
	/// partition of its paths by the results at the `exits` ports, and one for the paths that do not
	/// go on. `live` is whether the paths into the region go on. A loop body's results end with its
	/// continuation condition, and its paths are partitioned by it too.
	fn region<T: 'static>(
		&mut self,
		region: &Arc<Mutex<T>>,
		nodes: &[Node],
		arguments: &[D::Value],
		state: D::State,
		live: bool,
		exits: &[u16],
	) -> Vec<Exit<D>> {
		stacker::maybe_grow(0x1_0000, 0x10_0000, || {
			let plan = self.plan(address(region), nodes, exits);
			let mut partitions = vec![Partition::<D> { values: RegionFacts { values: vec![Vec::new(); nodes.len()] }, state, live }];
			for (position, &id) in plan.order.iter().enumerate() {
				let node = &nodes[id];
				if matches!(node.shape(), Shape::Match(_) | Shape::Repeat(_)) {
					partitions = self.nested(node, id, position, &plan, partitions);
					continue;
				}
				for partition in &mut partitions {
					partition.values.values[id] = self.plain(node, arguments, partition);
				}
			}
			let last = plan.order.len() - 1;
			let partitions = merge(partitions, |partition| plan.key::<D>(last, partition));
			let exits = partitions
				.iter()
				.map(|partition| Exit::<D> { values: partition.values.values_of(&plan.results), state: partition.state.clone(), live: partition.live })
				.collect();
			let facts = partitions.into_iter().map(|partition| partition.values).reduce(|joined, facts| joined.join(&facts)).expect("a walk has a partition");
			let facts = match self.walk.regions.remove(&address(region)) {
				Some(walked) => walked.facts.join(&facts),
				None => facts,
			};
			let allocation: Weak<Mutex<T>> = Arc::downgrade(region);
			self.walk.regions.insert(address(region), Interpreted { _allocation: allocation, facts });
			exits
		})
	}

	/// The values of a node that is not a match or a loop. The paths of the partition end at a trap
	/// and at a call that does not return.
	fn plain(&mut self, node: &Node, arguments: &[D::Value], partition: &mut Partition<D>) -> Vec<D::Value> {
		match node.shape() {
			Shape::BranchResults(_) | Shape::RepeatResults(_) => Vec::new(),
			// A nested function's node is a value like any other. Its body is interpreted as a unit of
			// its own.
			Shape::Function(_) => self.transfer(node, &partition.values, &mut partition.state),
			_ => match node {
				Node::FunctionArguments(_) | Node::BranchArguments(_) | Node::RepeatArguments(_) => {
					assert_eq!(usize::from(node.result_count()), arguments.len(), "a region gets one value per argument");
					arguments.to_vec()
				}
				Node::FunctionResults(_) => Vec::new(),
				Node::Identity(Identity { sources }) | Node::Fence(Fence { sources }) => partition.values.values_of(sources),
				Node::Apply(apply) => match self.call(apply, &partition.values, &mut partition.state) {
					Some(values) => values,
					None => {
						self.end(partition);
						vec![self.domain.top(); usize::from(apply.result_count)]
					}
				},
				Node::Trap => {
					self.end(partition);
					self.transfer(node, &partition.values, &mut partition.state)
				}
				_ => self.transfer(node, &partition.values, &mut partition.state),
			},
		}
	}

	/// Interprets the match or loop `node` at `position` in every partition, and partitions the
	/// paths through it by the selectors live after it.
	fn nested(&mut self, node: &Node, id: usize, position: usize, plan: &Plan, partitions: Vec<Partition<D>>) -> Vec<Partition<D>> {
		let ports = plan.ports(id);
		let mut next = Vec::new();
		for partition in partitions {
			let exits = match node.shape() {
				Shape::Match(matcher) => self.matcher(&matcher.lock(), &partition, &ports),
				Shape::Repeat(repeat) => self.repeat(repeat, &partition, &ports),
				_ => unreachable!("only matches and loops are nested in a walk"),
			};
			for exit in exits {
				let mut facts = partition.values.clone();
				facts.values[id] = exit.values;
				next.push(Partition::<D> { values: facts, state: exit.state, live: exit.live });
			}
		}
		bounded::<D>(merge(next, |partition| plan.key::<D>(position, partition)))
	}

	fn transfer(&self, node: &Node, facts: &RegionFacts<D>, state: &mut D::State) -> Vec<D::Value> {
		let values = self.domain.transfer(node, facts, state);
		assert_eq!(values.len(), usize::from(node.result_count()), "a node has a value per output port");
		values
	}

	/// A call of a function interpreted in the tree applies the function's summary, and does not
	/// return while the function has no summary yet. The domain handles any other call.
	fn call(&mut self, apply: &Apply, facts: &RegionFacts<D>, state: &mut D::State) -> Option<Vec<D::Value>> {
		let unit = self.domain.callee(apply, facts).and_then(|function| self.units.get(&address(&function)).copied());
		let values = match unit {
			Some(unit) => {
				if self.queue.contains(&unit) && self.active.get(unit) == Some(&false) {
					stacker::maybe_grow(0x1_0000, 0x10_0000, || self.summarize(unit));
				}
				self.dependents[unit].insert(self.walk.unit);
				self.summaries[unit].as_ref()?.apply(self.domain, apply, facts, state)?
			}
			None => self.domain.apply(apply, facts, state),
		};
		assert_eq!(values.len(), usize::from(apply.result_count), "a call has a value per result");
		Some(values)
	}

	fn matcher(&mut self, matcher: &Match, partition: &Partition<D>, exits: &[u16]) -> Vec<Exit<D>> {
		let arguments = partition.values.values_of(&matcher.arguments);
		let selected = self.domain.selected(partition.values.value(matcher.condition)).and_then(|index| matcher.branches.get(index));
		let mut walked = Vec::new();
		for branch in selected.map_or(matcher.branches.as_slice(), core::slice::from_ref) {
			let guard = branch.lock();
			walked.extend(self.region(branch, &guard.nodes, &arguments, partition.state.clone(), partition.live, exits));
		}
		walked
	}

	/// The paths that leave the loop in the round of its body at the fixpoint, and those that end in
	/// it. When no path leaves, it gives the join of every path through the body as paths that end.
	fn repeat(&mut self, repeat: &Arc<Mutex<Repeat>>, partition: &Partition<D>, exits: &[u16]) -> Vec<Exit<D>> {
		let guard = repeat.lock();
		let mut entry = (partition.values.values_of(&guard.arguments), partition.state.clone());
		let mut round = 0;
		loop {
			let walked: Vec<(Exit<D>, Option<usize>)> = self
				.region(repeat, &guard.nodes, &entry.0, entry.1.clone(), partition.live, exits)
				.into_iter()
				.map(|exit| {
					let (exit, condition) = continuation::<D>(exit);
					(exit, self.domain.selected(&condition))
				})
				.collect();
			let repeating = walked
				.iter()
				.filter(|(exit, selected)| exit.live && *selected != Some(0))
				.map(|(exit, _)| (exit.values.clone(), exit.state.clone()))
				.reduce(|joined, repeating| joined.join(&repeating));
			let next = repeating.map_or_else(|| entry.clone(), |repeating| entry.widen(&repeating, round));
			if next == entry {
				let leaving: Vec<Exit<D>> = walked
					.iter()
					.filter(|(exit, selected)| !exit.live || selected.is_none_or(|index| index == 0))
					.map(|(exit, _)| exit.clone())
					.collect();
				if leaving.iter().any(|exit| exit.live) {
					return leaving;
				}
				let every = walked.into_iter().map(|(exit, _)| exit).reduce(|joined, exit| joined.join(&exit)).expect("a walk has a partition");
				if partition.live {
					self.ended(&every.state);
				}
				return vec![Exit::<D> { live: false, ..every }];
			}
			entry = next;
			round += 1;
		}
	}
}

/// The ids of a region's nodes, each after every node it uses.
pub(crate) fn order(nodes: &[Node]) -> Vec<usize> {
	fn visit(nodes: &[Node], id: usize, visited: &mut Set, order: &mut Vec<usize>) {
		if visited.grow_insert(id) {
			return;
		}
		stacker::maybe_grow(0x1_0000, 0x10_0000, || {
			nodes[id].for_each_outer(|link| visit(nodes, usize::try_from(link.0).unwrap(), visited, order));
		});
		order.push(id);
	}

	let mut visited = Set::new();
	let mut order = Vec::with_capacity(nodes.len());
	for id in 0..nodes.len() {
		visit(nodes, id, &mut visited, &mut order);
	}
	order
}

#[cfg(test)]
mod tests {
	use alloc::sync::Arc;

	use ir_graph::{
		Link, Node, Region,
		operation::{
			Apply, Fence, Identity, Import, MutableNew, MutableSet,
			integer::{BinaryOperation, BinaryOperator, CompareOperation, CompareOperator, Type},
		},
		region::{Function, Match, Repeat},
	};
	use core::sync::atomic::{AtomicU32, Ordering};

	use parking_lot::Mutex;

	use super::{Domain, Interpretation, Lattice, RegionFacts, Summary, interpret, interpret_local, interpret_region};
	use crate::{analysis::known_bits::KnownBits, simplify::known_bits::Bits};

	fn function_at(nodes: &[Node], link: Link) -> Arc<Mutex<Function>> {
		let Node::Function(function) = &nodes[link.0 as usize] else { panic!("{link:?} is not a function") };
		Arc::clone(function)
	}

	/// The bits a function returns.
	fn returns(interpretation: &Interpretation<KnownBits>, function: &Arc<Mutex<Function>>) -> Vec<Bits> {
		let facts = interpretation.function(function).unwrap();
		function.lock().results().sources.iter().map(|&link| *facts.value(link)).collect()
	}

	#[test]
	fn nodes_are_visited_after_what_they_use() {
		let function = Function::create(0, |nodes, _| {
			let five = Node::add_i32_into(nodes, 5);
			let sum = BinaryOperation::add_into(nodes, five, five, Type::I32, BinaryOperator::Add);
			// a rewrite appends the node it creates, so the sum uses a node after it
			let seven = Node::add_i32_into(nodes, 7);
			let Node::IntegerBinaryOperation(operation) = &mut nodes[sum.0 as usize] else { unreachable!() };
			operation.rhs = seven;
			vec![sum]
		});
		let interpretation = interpret(&KnownBits, &function);
		assert_eq!(returns(&interpretation, &function), [Bits::constant(12)]);
	}

	#[test]
	fn identities_and_fences_pass_their_values_through() {
		let function = Function::create(0, |nodes, _| {
			let three = Node::add_i32_into(nodes, 3);
			let four = Node::add_i32_into(nodes, 4);
			let identity = Identity::add_into(nodes, [three, four].into_iter().collect());
			let fence = Fence::add_into(nodes, [Link(identity, 1), Link(identity, 0)].into_iter().collect());
			vec![Link(fence, 0), Link(fence, 1)]
		});
		let interpretation = interpret(&KnownBits, &function);
		assert_eq!(returns(&interpretation, &function), [Bits::constant(4), Bits::constant(3)]);
	}

	#[test]
	fn branches_see_the_arguments_and_outputs_join() {
		let mut matcher = None;
		let function = Function::create(1, |nodes, arguments| {
			let three = Node::add_i32_into(nodes, 3);
			let zero = Node::add_i32_into(nodes, 0);
			let condition = CompareOperation::add_into(nodes, Link(arguments, 0), zero, Type::I32, CompareOperator::Equal);
			let id = Match::add_if_into(
				nodes,
				vec![three],
				condition,
				|nodes, inside| vec![Link(inside, 0), Node::add_i32_into(nodes, 4)],
				|nodes, inside| vec![Link(inside, 0), Node::add_i32_into(nodes, 6)],
			);
			matcher = Some(id);
			vec![Link(id, 0), Link(id, 1)]
		});
		let interpretation = interpret(&KnownBits, &function);
		assert_eq!(returns(&interpretation, &function), [Bits::constant(3), Bits { must0: 6, must1: 4 }]);
		let guard = function.lock();
		let Node::Match(matcher) = &guard.nodes[matcher.unwrap() as usize] else { unreachable!() };
		for branch in &matcher.lock().branches {
			assert_eq!(*interpretation.branch(branch).unwrap().value(Link(0, 0)), Bits::constant(3));
		}
	}

	#[test]
	fn carried_values_reach_a_fixpoint() {
		let mut repeat = None;
		let function = Function::create(0, |nodes, _| {
			let zero = Node::add_i32_into(nodes, 0);
			let id = Repeat::add_into(nodes, vec![zero], |nodes, arguments| {
				let two = Node::add_i32_into(nodes, 2);
				let next = BinaryOperation::add_into(nodes, Link(arguments, 0), two, Type::I32, BinaryOperator::Or);
				let condition = CompareOperation::add_into(nodes, next, two, Type::I32, CompareOperator::NotEqual);
				(vec![next], condition)
			});
			repeat = Some(id);
			vec![Link(id, 0)]
		});
		let interpretation = interpret(&KnownBits, &function);
		assert_eq!(returns(&interpretation, &function), [Bits::constant(2)]);
		let guard = function.lock();
		let Node::Repeat(repeat) = &guard.nodes[repeat.unwrap() as usize] else { unreachable!() };
		assert_eq!(*interpretation.repeat(repeat).unwrap().value(Link(0, 0)), Bits { must0: 2, must1: 0 });
	}

	#[test]
	fn a_region_is_interpreted_for_the_arguments_given() {
		let function = Function::create(2, |nodes, arguments| {
			let sum = BinaryOperation::add_into(nodes, Link(arguments, 0), Link(arguments, 1), Type::I32, BinaryOperator::Add);
			vec![sum]
		});
		let region = Region::Function(Mutex::lock_arc(&function));
		let interpretation = interpret_region(&KnownBits, &region, &[Bits::constant(1), Bits::constant(2)], &());
		let Node::FunctionResults(results) = &region.nodes()[region.roots().1 as usize] else { unreachable!() };
		assert_eq!(*interpretation.function(&function).unwrap().value(results.sources[0]), Bits::constant(3));
	}

	#[test]
	fn appended_operations_get_values() {
		let function = Function::create(1, |nodes, arguments| {
			let three = Node::add_i32_into(nodes, 3);
			vec![BinaryOperation::add_into(nodes, Link(arguments, 0), three, Type::I32, BinaryOperator::And)]
		});
		let mut region = Region::Function(Mutex::lock_arc(&function));
		let mut interpretation = interpret_local(&KnownBits, &region, &[Bits::TOP], &());
		// a rewrite appends an equal mask and an identity of it
		let nodes = region.nodes_mut();
		let one = Node::add_i32_into(nodes, 1);
		let two = BinaryOperation::add_into(nodes, one, one, Type::I32, BinaryOperator::Add);
		let three = BinaryOperation::add_into(nodes, two, one, Type::I32, BinaryOperator::Or);
		let masked = BinaryOperation::add_into(nodes, Link(0, 0), three, Type::I32, BinaryOperator::And);
		let identity = Identity::add_into(nodes, [masked].into_iter().collect());
		let facts = interpretation.region_mut(&region).unwrap();
		facts.extend(&KnownBits, region.nodes());
		assert_eq!(*facts.value(three), Bits::constant(3));
		assert_eq!(*facts.value(Link(identity, 0)), Bits { must0: 3, must1: 0 });
	}

	#[test]
	#[should_panic(expected = "not a pure operation")]
	fn an_appended_call_has_no_values() {
		let function = Function::create(0, |nodes, _| vec![Node::add_i32_into(nodes, 1)]);
		let mut region = Region::Function(Mutex::lock_arc(&function));
		let mut interpretation = interpret_local(&KnownBits, &region, &[], &());
		let _ = call(region.nodes_mut(), "f", Vec::new());
		interpretation.region_mut(&region).unwrap().extend(&KnownBits, region.nodes());
	}

	/// A constant, a function named by an import, or neither. A function is its position in
	/// `Effects::functions`.
	#[derive(Clone, PartialEq, Eq, Debug)]
	enum Flat {
		Constant(i32),
		Function(usize),
		Top,
	}

	impl Lattice for Flat {
		fn join(&self, other: &Self) -> Self {
			match (self, other) {
				(value, other) if value == other => value.clone(),
				_ => Self::Top,
			}
		}
	}

	/// At most this many cell writes since the start of the function.
	#[derive(Clone, Copy, PartialEq, Eq, Debug)]
	struct Writes(u32);

	impl Lattice for Writes {
		fn join(&self, other: &Self) -> Self {
			Self(self.0.max(other.0))
		}

		fn widen(&self, next: &Self, round: u32) -> Self {
			if round >= 2 && next.0 > self.0 { Self(u32::MAX) } else { self.join(next) }
		}
	}

	/// What a function returns and the writes it does.
	#[derive(Clone, PartialEq, Debug)]
	struct Effect {
		results: Vec<Flat>,
		writes: Writes,
	}

	impl Lattice for Effect {
		fn join(&self, other: &Self) -> Self {
			Self { results: self.results.join(&other.results), writes: self.writes.join(&other.writes) }
		}

		fn widen(&self, next: &Self, round: u32) -> Self {
			Self { results: self.results.widen(&next.results, round), writes: self.writes.widen(&next.writes, round) }
		}
	}

	/// What the paths through a function that return give, and the writes of the paths that end.
	#[derive(Clone, PartialEq, Debug)]
	struct Summarized {
		returned: Option<Effect>,
		ended: Option<Writes>,
	}

	impl Lattice for Summarized {
		fn join(&self, other: &Self) -> Self {
			Self { returned: self.returned.join(&other.returned), ended: self.ended.join(&other.ended) }
		}

		fn widen(&self, next: &Self, round: u32) -> Self {
			Self { returned: self.returned.widen(&next.returned, round), ended: self.ended.widen(&next.ended, round) }
		}
	}

	/// A call adds its callee's writes to the caller's, and does not return when no path through its
	/// callee does.
	impl Summary<Effects> for Summarized {
		fn entry_state(_: &Effects) -> Writes {
			Writes(0)
		}

		fn of(_: &Effects, returned: Option<(Vec<Flat>, Writes)>, ended: Option<Writes>) -> Self {
			Self { returned: returned.map(|(results, writes)| Effect { results, writes }), ended }
		}

		fn apply(&self, _: &Effects, _: &Apply, _: &RegionFacts<Effects>, state: &mut Writes) -> Option<Vec<Flat>> {
			let effect = self.returned.as_ref()?;
			state.0 = state.0.saturating_add(effect.writes.0);
			Some(effect.results.clone())
		}
	}

	/// What the paths through `function` that return give.
	fn returned<'a>(interpretation: &'a Interpretation<Effects>, function: &Arc<Mutex<Function>>) -> Option<&'a Effect> {
		interpretation.summary(function).unwrap().returned.as_ref()
	}

	/// A domain that knows constants, the functions that imports name, and how many writes were done.
	struct Effects {
		functions: Vec<(Arc<str>, Arc<Mutex<Function>>)>,
		/// The writes interpreted in every function and every round.
		transferred_writes: AtomicU32,
	}

	impl Effects {
		/// The domain whose functions are the root's results, with these names in order.
		fn new(root: &Arc<Mutex<Function>>, names: &[&str]) -> Self {
			let guard = root.lock();
			let results = &guard.results().sources;
			let functions = names.iter().zip(results).map(|(&name, &link)| (name.into(), function_at(&guard.nodes, link))).collect();
			Self { functions, transferred_writes: AtomicU32::new(0) }
		}

		fn function(&self, name: &str) -> &Arc<Mutex<Function>> {
			&self.functions.iter().find(|(known, _)| **known == *name).unwrap().1
		}
	}

	impl Domain for Effects {
		type Value = Flat;
		type State = Writes;
		type Summary = Summarized;

		fn top(&self) -> Flat {
			Flat::Top
		}

		fn top_state(&self) -> Writes {
			Writes(u32::MAX)
		}

		fn selected(&self, condition: &Flat) -> Option<usize> {
			let &Flat::Constant(value) = condition else { return None };
			usize::try_from(value).ok()
		}

		fn transfer(&self, node: &Node, _: &RegionFacts<Self>, state: &mut Writes) -> Vec<Flat> {
			match node {
				&Node::I32(value) => vec![Flat::Constant(value)],
				Node::Import(import) => {
					vec![self.functions.iter().position(|(name, _)| *name == import.identifier).map_or(Flat::Top, Flat::Function)]
				}
				Node::MutableSet(_) => {
					self.transferred_writes.fetch_add(1, Ordering::Relaxed);
					state.0 = state.0.saturating_add(1);
					vec![Flat::Top]
				}
				_ => vec![Flat::Top; usize::from(node.result_count())],
			}
		}

		fn callee(&self, apply: &Apply, operands: &RegionFacts<Self>) -> Option<Arc<Mutex<Function>>> {
			let &Flat::Function(callee) = operands.value(apply.function) else { return None };
			Some(Arc::clone(&self.functions[callee].1))
		}
	}

	fn write(nodes: &mut Vec<Node>) {
		let zero = Node::add_i32_into(nodes, 0);
		let cell = MutableNew::add_into(nodes, zero);
		let _ = MutableSet::add_into(nodes, cell, zero);
	}

	fn call(nodes: &mut Vec<Node>, name: &str, arguments: Vec<Link>) -> Link {
		let function = Import::add_into(nodes, "test".into(), name.into());
		Link(Apply::add_into(nodes, function, arguments, 1), 0)
	}

	#[test]
	fn summaries_give_calls_their_results_and_effects() {
		let root = Function::create(0, |nodes, _| {
			let leaf = Function::add_into(nodes, 0, |nodes, _| {
				write(nodes);
				vec![Node::add_i32_into(nodes, 7)]
			});
			let caller = Function::add_into(nodes, 0, |nodes, _| {
				write(nodes);
				vec![call(nodes, "leaf", Vec::new())]
			});
			vec![leaf, caller]
		});
		let domain = Effects::new(&root, &["leaf", "caller"]);
		let interpretation = interpret(&domain, &root);
		let caller = returned(&interpretation, domain.function("caller")).unwrap();
		assert_eq!(caller.results, [Flat::Constant(7)]);
		assert_eq!(caller.writes, Writes(2));
	}

	#[test]
	fn a_function_is_interpreted_after_the_functions_it_calls() {
		let root = Function::create(0, |nodes, _| {
			let caller = Function::add_into(nodes, 0, |nodes, _| {
				write(nodes);
				vec![call(nodes, "middle", Vec::new())]
			});
			let middle = Function::add_into(nodes, 0, |nodes, _| {
				write(nodes);
				vec![call(nodes, "leaf", Vec::new())]
			});
			let leaf = Function::add_into(nodes, 0, |nodes, _| {
				write(nodes);
				vec![Node::add_i32_into(nodes, 7)]
			});
			vec![caller, middle, leaf]
		});
		let domain = Effects::new(&root, &["caller", "middle", "leaf"]);
		let interpretation = interpret(&domain, &root);
		let caller = returned(&interpretation, domain.function("caller")).unwrap();
		assert_eq!((caller.results.as_slice(), caller.writes), ([Flat::Constant(7)].as_slice(), Writes(3)));
		assert_eq!(domain.transferred_writes.load(Ordering::Relaxed), 3, "each function is interpreted once");
	}

	#[test]
	fn a_match_on_a_known_condition_takes_only_its_branch() {
		let root = Function::create(0, |nodes, _| {
			let chosen = Function::add_into(nodes, 0, |nodes, _| {
				let one = Node::add_i32_into(nodes, 1);
				let _ = Match::add_if_into(
					nodes,
					Vec::new(),
					one,
					|nodes, _| {
						write(nodes);
						write(nodes);
						Vec::new()
					},
					|nodes, _| {
						write(nodes);
						Vec::new()
					},
				);
				Vec::new()
			});
			vec![chosen]
		});
		let domain = Effects::new(&root, &["chosen"]);
		let interpretation = interpret(&domain, &root);
		assert_eq!(returned(&interpretation, domain.function("chosen")).unwrap().writes, Writes(1));
	}

	/// Adds a match on `condition` whose branch `i` writes `writes[i]` times and returns `i`.
	fn select(nodes: &mut Vec<Node>, condition: Link, writes: [u32; 2]) -> Link {
		let branch = |selector: i32, writes: u32| {
			move |nodes: &mut Vec<Node>, _| {
				for _ in 0..writes {
					write(nodes);
				}
				vec![Node::add_i32_into(nodes, selector)]
			}
		};
		Link(Match::add_if_into(nodes, Vec::new(), condition, branch(0, writes[0]), branch(1, writes[1])), 0)
	}

	#[test]
	fn a_selector_keeps_apart_the_paths_that_give_it_different_values() {
		let root = Function::create(0, |nodes, _| {
			let along = Function::add_into(nodes, 1, |nodes, arguments| {
				let selector = select(nodes, Link(arguments, 0), [2, 0]);
				let _ = select(nodes, selector, [0, 2]);
				Vec::new()
			});
			let through = Function::add_into(nodes, 1, |nodes, arguments| {
				let outer = Match::add_if_into(
					nodes,
					vec![Link(arguments, 0)],
					Link(arguments, 0),
					|nodes, inside| vec![select(nodes, Link(inside, 0), [2, 0])],
					|nodes, _| {
						write(nodes);
						write(nodes);
						vec![Node::add_i32_into(nodes, 0)]
					},
				);
				let _ = select(nodes, Link(outer, 0), [0, 2]);
				Vec::new()
			});
			vec![along, through]
		});
		let domain = Effects::new(&root, &["along", "through"]);
		let interpretation = interpret(&domain, &root);
		assert_eq!(returned(&interpretation, domain.function("along")).unwrap().writes, Writes(2));
		assert_eq!(returned(&interpretation, domain.function("through")).unwrap().writes, Writes(2));
	}

	#[test]
	fn a_selector_is_kept_apart_through_what_it_computes_and_where_it_is_passed() {
		let root = Function::create(0, |nodes, _| {
			let computed = Function::add_into(nodes, 1, |nodes, arguments| {
				let selector = select(nodes, Link(arguments, 0), [2, 0]);
				let identity = Identity::add_into(nodes, [selector].into_iter().collect());
				let _ = select(nodes, Link(identity, 0), [0, 2]);
				Vec::new()
			});
			let passed = Function::add_into(nodes, 2, |nodes, arguments| {
				let selector = select(nodes, Link(arguments, 0), [2, 0]);
				let _ = Match::add_if_into(
					nodes,
					vec![selector],
					Link(arguments, 1),
					|nodes, inside| vec![select(nodes, Link(inside, 0), [0, 2])],
					|nodes, inside| vec![select(nodes, Link(inside, 0), [0, 2])],
				);
				Vec::new()
			});
			vec![computed, passed]
		});
		let domain = Effects::new(&root, &["computed", "passed"]);
		let interpretation = interpret(&domain, &root);
		assert_eq!(returned(&interpretation, domain.function("computed")).unwrap().writes, Writes(2));
		assert_eq!(returned(&interpretation, domain.function("passed")).unwrap().writes, Writes(2));
	}

	#[test]
	fn a_walk_keeps_a_bounded_number_of_partitions() {
		const SELECTORS: u16 = 12;
		let root = Function::create(0, |nodes, _| {
			let many = Function::add_into(nodes, SELECTORS.into(), |nodes, arguments| {
				let selectors: Vec<Link> = (0..SELECTORS).map(|port| select(nodes, Link(arguments, port), [0, 0])).collect();
				for selector in selectors {
					let _ = select(nodes, selector, [1, 1]);
				}
				Vec::new()
			});
			vec![many]
		});
		let domain = Effects::new(&root, &["many"]);
		let interpretation = interpret(&domain, &root);
		assert_eq!(returned(&interpretation, domain.function("many")).unwrap().writes, Writes(SELECTORS.into()));
		let bound = 2 * u32::from(SELECTORS) * u32::try_from(super::MAX_PARTITIONS).unwrap();
		assert!(domain.transferred_writes.load(Ordering::Relaxed) <= bound);
	}

	#[test]
	fn a_path_ends_at_a_trap() {
		let root = Function::create(0, |nodes, _| {
			let guarded = Function::add_into(nodes, 1, |nodes, arguments| {
				let matcher = Match::add_if_into(
					nodes,
					Vec::new(),
					Link(arguments, 0),
					|nodes, _| vec![Node::add_i32_into(nodes, 7)],
					|nodes, _| {
						write(nodes);
						vec![Node::add_trap_into(nodes)]
					},
				);
				vec![Link(matcher, 0)]
			});
			let trapping = Function::add_into(nodes, 0, |nodes, _| {
				write(nodes);
				let trap = Node::add_trap_into(nodes);
				write(nodes);
				vec![trap]
			});
			vec![guarded, trapping]
		});
		let domain = Effects::new(&root, &["guarded", "trapping"]);
		let interpretation = interpret(&domain, &root);
		let guarded = returned(&interpretation, domain.function("guarded")).unwrap();
		assert_eq!((guarded.results.as_slice(), guarded.writes), ([Flat::Constant(7)].as_slice(), Writes(0)));
		let trapping = interpretation.summary(domain.function("trapping")).unwrap();
		assert_eq!((trapping.returned.as_ref(), trapping.ended), (None, Some(Writes(1))));
	}

	#[test]
	fn a_function_is_interpreted_again_when_a_summary_it_applied_changes_during_its_walk() {
		let root = Function::create(0, |nodes, _| {
			// `first` applies the summary of `outer` before its call of `inner` changes it.
			let first = Function::add_into(nodes, 1, |nodes, arguments| {
				let early = call(nodes, "outer", vec![Link(arguments, 0)]);
				let _ = call(nodes, "inner", vec![Link(arguments, 0)]);
				let _ = call(nodes, "outer", vec![Link(arguments, 0)]);
				vec![early]
			});
			let outer = Function::add_into(nodes, 1, |nodes, arguments| {
				let matcher = Match::add_if_into(
					nodes,
					vec![Link(arguments, 0)],
					Link(arguments, 0),
					|nodes, _| vec![Node::add_i32_into(nodes, 5)],
					|nodes, inside| vec![call(nodes, "inner", vec![Link(inside, 0)])],
				);
				vec![Link(matcher, 0)]
			});
			let inner = Function::add_into(nodes, 1, |nodes, arguments| {
				let matcher = Match::add_if_into(
					nodes,
					vec![Link(arguments, 0)],
					Link(arguments, 0),
					|nodes, _| vec![Node::add_i32_into(nodes, 5)],
					|nodes, inside| {
						let _ = call(nodes, "outer", vec![Link(inside, 0)]);
						vec![Node::add_i32_into(nodes, 6)]
					},
				);
				vec![Link(matcher, 0)]
			});
			vec![first, outer, inner]
		});
		let domain = Effects::new(&root, &["first", "outer", "inner"]);
		let interpretation = interpret(&domain, &root);
		assert_eq!(returned(&interpretation, domain.function("first")).unwrap().results, [Flat::Top]);
	}

	#[test]
	fn a_loop_gives_what_the_paths_that_leave_it_return() {
		let root = Function::create(0, |nodes, _| {
			let leaving = Function::add_into(nodes, 1, |nodes, arguments| {
				let zero = Node::add_i32_into(nodes, 0);
				let repeat = Repeat::add_into(nodes, vec![Link(arguments, 0), zero], |nodes, arguments| {
					let matcher = Match::add_if_into(
						nodes,
						Vec::new(),
						Link(arguments, 0),
						|nodes, _| vec![Node::add_i32_into(nodes, 7), Node::add_i32_into(nodes, 0)],
						|nodes, _| vec![Node::add_i32_into(nodes, 5), Node::add_i32_into(nodes, 1)],
					);
					(vec![Link(arguments, 0), Link(matcher, 0)], Link(matcher, 1))
				});
				vec![Link(repeat, 1)]
			});
			vec![leaving]
		});
		let domain = Effects::new(&root, &["leaving"]);
		let interpretation = interpret(&domain, &root);
		assert_eq!(returned(&interpretation, domain.function("leaving")).unwrap().results, [Flat::Constant(7)]);
	}

	#[test]
	fn paths_into_a_loop_none_leaves_give_nothing() {
		let root = Function::create(0, |nodes, _| {
			let stuck = Function::add_into(nodes, 1, |nodes, arguments| {
				let matcher = Match::add_if_into(
					nodes,
					Vec::new(),
					Link(arguments, 0),
					|nodes, _| {
						let _ = Repeat::add_into(nodes, Vec::new(), |nodes, _| {
							write(nodes);
							(Vec::new(), Node::add_i32_into(nodes, 1))
						});
						vec![Node::add_i32_into(nodes, 5)]
					},
					|nodes, _| vec![Node::add_i32_into(nodes, 7)],
				);
				vec![Link(matcher, 0)]
			});
			vec![stuck]
		});
		let domain = Effects::new(&root, &["stuck"]);
		let interpretation = interpret(&domain, &root);
		let summary = returned(&interpretation, domain.function("stuck")).unwrap();
		assert_eq!((summary.results.as_slice(), summary.writes), ([Flat::Constant(7)].as_slice(), Writes(0)));
	}

	#[test]
	fn branches_and_loops_thread_the_state() {
		let root = Function::create(0, |nodes, _| {
			let branchy = Function::add_into(nodes, 1, |nodes, arguments| {
				write(nodes);
				let _ = Match::add_if_into(
					nodes,
					Vec::new(),
					Link(arguments, 0),
					|nodes, _| {
						write(nodes);
						write(nodes);
						Vec::new()
					},
					|nodes, _| {
						write(nodes);
						Vec::new()
					},
				);
				Vec::new()
			});
			let looping = Function::add_into(nodes, 0, |nodes, _| {
				let _ = Repeat::add_into(nodes, Vec::new(), |nodes, _| {
					write(nodes);
					(Vec::new(), Node::add_i32_into(nodes, 1))
				});
				Vec::new()
			});
			vec![branchy, looping]
		});
		let domain = Effects::new(&root, &["branchy", "looping"]);
		let interpretation = interpret(&domain, &root);
		assert_eq!(returned(&interpretation, domain.function("branchy")).unwrap().writes, Writes(3));
		assert!(returned(&interpretation, domain.function("looping")).is_none());
	}

	#[test]
	fn a_recursive_call_ends_its_path_until_the_function_returns() {
		let root = Function::create(0, |nodes, _| {
			let recursive = Function::add_into(nodes, 1, |nodes, arguments| {
				let matcher = Match::add_if_into(
					nodes,
					vec![Link(arguments, 0)],
					Link(arguments, 0),
					|nodes, _| vec![Node::add_i32_into(nodes, 1)],
					|nodes, arguments| {
						write(nodes);
						vec![call(nodes, "recursive", vec![Link(arguments, 0)])]
					},
				);
				vec![Link(matcher, 0)]
			});
			vec![recursive]
		});
		let domain = Effects::new(&root, &["recursive"]);
		let interpretation = interpret(&domain, &root);
		let summary = returned(&interpretation, domain.function("recursive")).unwrap();
		assert_eq!(summary.results, [Flat::Constant(1)]);
		assert_eq!(summary.writes, Writes(u32::MAX));
	}

	/// A constant, an argument of the function being summarized, a function named by an import, or
	/// none of them. A function is its position in `Relations::functions`.
	#[derive(Clone, PartialEq, Eq, Debug)]
	enum Symbolic {
		Constant(i32),
		Argument(usize),
		Function(usize),
		Top,
	}

	impl Lattice for Symbolic {
		fn join(&self, other: &Self) -> Self {
			match (self, other) {
				(value, other) if value == other => value.clone(),
				_ => Self::Top,
			}
		}
	}

	/// What a function returns in terms of its arguments.
	#[derive(Clone, PartialEq, Debug)]
	struct Returns(Vec<Symbolic>);

	impl Lattice for Returns {
		fn join(&self, other: &Self) -> Self {
			Self(self.0.join(&other.0))
		}
	}

	/// A call puts the caller's values in place of the arguments its callee returns.
	impl Summary<Relations> for Option<Returns> {
		fn arguments(_: &Relations, _: &Arc<Mutex<Function>>, count: usize) -> Vec<Symbolic> {
			(0..count).map(Symbolic::Argument).collect()
		}

		fn entry_state(_: &Relations) {}

		fn of(_: &Relations, returned: Option<(Vec<Symbolic>, ())>, _: Option<()>) -> Self {
			returned.map(|(results, ())| Returns(results))
		}

		fn apply(&self, _: &Relations, apply: &Apply, operands: &RegionFacts<Relations>, (): &mut ()) -> Option<Vec<Symbolic>> {
			let substitute = |value: &Symbolic| match *value {
				Symbolic::Argument(index) => operands.value(apply.arguments[index]).clone(),
				_ => value.clone(),
			};
			Some(self.as_ref()?.0.iter().map(substitute).collect())
		}
	}

	/// A domain that knows constants, arguments and the functions that imports name.
	struct Relations {
		functions: Vec<(Arc<str>, Arc<Mutex<Function>>)>,
	}

	impl Domain for Relations {
		type Value = Symbolic;
		type State = ();
		type Summary = Option<Returns>;

		fn top(&self) -> Symbolic {
			Symbolic::Top
		}

		fn top_state(&self) {}

		fn transfer(&self, node: &Node, _: &RegionFacts<Self>, (): &mut ()) -> Vec<Symbolic> {
			match node {
				&Node::I32(value) => vec![Symbolic::Constant(value)],
				Node::Import(import) => {
					vec![self.functions.iter().position(|(name, _)| *name == import.identifier).map_or(Symbolic::Top, Symbolic::Function)]
				}
				_ => vec![Symbolic::Top; usize::from(node.result_count())],
			}
		}

		fn callee(&self, apply: &Apply, operands: &RegionFacts<Self>) -> Option<Arc<Mutex<Function>>> {
			let &Symbolic::Function(callee) = operands.value(apply.function) else { return None };
			Some(Arc::clone(&self.functions[callee].1))
		}
	}

	#[test]
	fn a_summary_of_named_arguments_gives_a_call_the_caller_values() {
		let root = Function::create(0, |nodes, _| {
			let second = Function::add_into(nodes, 2, |_, arguments| vec![Link(arguments, 1)]);
			let caller = Function::add_into(nodes, 0, |nodes, _| {
				let three = Node::add_i32_into(nodes, 3);
				let four = Node::add_i32_into(nodes, 4);
				vec![call(nodes, "second", vec![three, four])]
			});
			vec![second, caller]
		});
		let guard = root.lock();
		let names = ["second", "caller"].iter().zip(&guard.results().sources);
		let functions = names.map(|(&name, &link)| (name.into(), function_at(&guard.nodes, link))).collect();
		drop(guard);
		let domain = Relations { functions };
		let interpretation = interpret(&domain, &root);
		let returns = |function: &Arc<Mutex<Function>>| &interpretation.summary(function).unwrap().as_ref().unwrap().0;
		assert_eq!(*returns(&domain.functions[0].1), [Symbolic::Argument(1)]);
		assert_eq!(*returns(&domain.functions[1].1), [Symbolic::Constant(4)]);
	}

	#[test]
	fn a_local_interpretation_sends_every_call_to_the_domain() {
		let root = Function::create(0, |nodes, _| {
			let leaf = Function::add_into(nodes, 0, |nodes, _| vec![Node::add_i32_into(nodes, 7)]);
			let called = call(nodes, "leaf", Vec::new());
			let matcher = Match::add_if_into(nodes, vec![called], called, |_, inside| vec![Link(inside, 0)], |_, inside| vec![Link(inside, 0)]);
			vec![leaf, called, Link(matcher, 0)]
		});
		let domain = Effects::new(&root, &["leaf"]);
		let followed = interpret(&domain, &root);
		assert_eq!(followed.function(&root).unwrap().value(root.lock().results().sources[1]), &Flat::Constant(7));

		let region = Region::Function(Mutex::lock_arc(&root));
		let local = interpret_local(&domain, &region, &[], &Writes(0));
		assert!(local.function(domain.function("leaf")).is_none());
		let Node::FunctionResults(results) = &region.nodes()[region.roots().1 as usize] else { unreachable!() };
		let facts = local.region(&region).unwrap();
		assert_eq!(facts.value(results.sources[1]), &Flat::Top);
		assert_eq!(facts.value(results.sources[2]), &Flat::Top);
		let Node::Match(matcher) = &region.nodes()[results.sources[2].0 as usize] else { unreachable!() };
		assert!(matcher.lock().branches.iter().all(|branch| local.branch(branch).is_some()));
	}
}
