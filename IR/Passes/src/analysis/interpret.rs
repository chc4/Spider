//! Abstract interpretation of a region tree over a pluggable domain.
//!
//! One walk gives an abstract value to every output port of every node of a region and of the
//! regions nested in it. A [`Domain`] gives the values of ordinary operations and of calls, and
//! the walker handles the structure. A region's arguments, identities and fences pass their
//! values through. Each branch of a match sees the match's arguments, and the match's outputs are
//! the join of what its branches return. A loop's body is interpreted once per round, and each
//! round widens the carried values with what the body returns until they reach a fixpoint. The
//! loop's outputs are what the body returns at the fixpoint. A domain may also thread an effect
//! state through the nodes of each region. The state enters every branch of a match and the states
//! the branches leave are joined. Around a loop the state iterates with the carried values.
//!
//! Nodes are visited in a topological order the walker computes. Index order is not one: the
//! rewrites of an optimization round append the nodes they create, so a node may use a node with
//! a higher index.
//!
//! Every function nested in the interpreted region is interpreted for the arguments that its
//! [`Summary::arguments`] gives. They are unknown unless the domain names them. The domain makes a
//! [`Summary`] of what the function returns and the state it leaves, and each call of the function
//! applies that summary to what the caller knows at the call. Summaries start out pending
//! and only grow, because each new summary is widened with the previous one. A function is
//! interpreted again whenever the summary of a function it calls changes, until no summary changes.
//! A call of a function that waits to be interpreted interprets it first, so a callee is summarized
//! before the calls to it whatever order the functions come in. Functions that call each other
//! are the exception: a call of a function being interpreted applies the summary it has so far.
//! [`interpret_local`] skips all of this: it leaves the nested functions uninterpreted and sends
//! every call to [`Domain::apply`].

use alloc::{
	collections::BTreeSet,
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
/// [`Summary::arguments`] from [`Summary::entry_state`], and the values it returns and the state it
/// leaves make its summary. Each call applies the summary to what its caller knows at the call.
pub trait Summary<D: Domain>: Lattice {
	/// The values a function is interpreted for. A summary that relates what a function returns to
	/// its arguments names them here, so that a call can put the caller's values in their place. By
	/// default every argument is unknown.
	fn arguments(domain: &D, function: &Arc<Mutex<Function>>, count: usize) -> Vec<D::Value> {
		let _ = function;
		vec![domain.top(); count]
	}

	/// The summary of a function that has not returned yet, as a recursive call sees in the first
	/// rounds. Such a call is unreachable so far, so the least summary the domain has gives the most
	/// precise fixpoint, and any sound summary is allowed. `results` is the function's number of
	/// results.
	fn pending(domain: &D, results: usize) -> Self;

	/// The state a function is interpreted from to make its summary.
	fn entry_state(domain: &D) -> D::State;

	/// The summary of a function that returns `results` and leaves `state`.
	fn of(domain: &D, results: Vec<D::Value>, state: D::State) -> Self;

	/// The values of a call's results, with `state` updated from before the call to after it.
	/// `operands` has the caller's values at the call.
	fn apply(&self, domain: &D, apply: &Apply, operands: &RegionFacts<D>, state: &mut D::State) -> Vec<D::Value>;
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
	fn pending(_: &D, _: usize) -> Self {
		Self
	}

	fn entry_state(domain: &D) -> D::State {
		domain.top_state()
	}

	fn of(_: &D, _: Vec<D::Value>, _: D::State) -> Self {
		Self
	}

	fn apply(&self, domain: &D, apply: &Apply, _: &RegionFacts<D>, state: &mut D::State) -> Vec<D::Value> {
		*state = domain.top_state();
		vec![domain.top(); usize::from(apply.result_count)]
	}
}

/// The abstract values of a region's output ports.
pub struct RegionFacts<D: Domain> {
	/// Each node's values, one per output port.
	values: Vec<Vec<D::Value>>,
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

fn result_count(region: &Region) -> usize {
	match region {
		Region::Function(guard) => guard.results().sources.len(),
		Region::Branch(guard) => guard.results().sources.len(),
		Region::Repeat(guard) => guard.results().sources.len(),
	}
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
	// The root stays locked for the whole run, so its result count comes from the locked region.
	let pending = functions
		.iter()
		.map(|function| function.lock().results().sources.len())
		.chain(summarized.map(|_| result_count(root)))
		.map(|results| D::Summary::pending(domain, results))
		.collect();
	let mut walker = Walker {
		domain,
		regions: HashMap::new(),
		units,
		summaries: pending,
		reads: BTreeSet::new(),
		functions: functions.clone(),
		dependents: vec![BTreeSet::new(); root_unit + 1],
		updates: vec![0; root_unit + 1],
		queue: (0..=root_unit).collect(),
		active: vec![false; root_unit],
	};
	while let Some(unit) = walker.queue.pop_first() {
		if unit != root_unit {
			walker.summarize(unit);
			continue;
		}
		let mut after = state.clone();
		let results = walker.root(root, arguments, &mut after);
		let reads = std::mem::take(&mut walker.reads);
		let summary = summarized.map(|_| D::Summary::of(domain, results, after));
		walker.update(unit, &reads, summary);
	}

	let summaries = summarized_functions.iter().map(|function| address(function)).zip(walker.summaries).collect();
	Interpretation { regions: walker.regions, summaries }
}

struct Walker<'domain, D: Domain> {
	domain: &'domain D,
	regions: HashMap<usize, Interpreted<D>>,
	/// The unit of each summarized function, by address.
	units: HashMap<usize, usize>,
	/// Each unit's summary.
	summaries: Vec<D::Summary>,
	/// The units whose summaries the unit being interpreted applied.
	reads: BTreeSet<usize>,
	/// The nested functions by unit. The root is not among them: it stays locked for the whole run,
	/// so a call of it is never interpreted first.
	functions: Vec<Arc<Mutex<Function>>>,
	/// The units that applied each unit's summary when they were last interpreted.
	dependents: Vec<BTreeSet<usize>>,
	/// How many times each unit's summary has been widened.
	updates: Vec<u32>,
	/// The units that wait to be interpreted.
	queue: BTreeSet<usize>,
	/// Whether each nested function is being interpreted.
	active: Vec<bool>,
}

impl<D: Domain> Walker<'_, D> {
	/// Interprets a nested function for its summary.
	fn summarize(&mut self, unit: usize) {
		self.queue.remove(&unit);
		self.active[unit] = true;
		let caller_reads = std::mem::take(&mut self.reads);
		let function = Arc::clone(&self.functions[unit]);
		let guard = function.lock();
		let arguments = D::Summary::arguments(self.domain, &function, argument_count(&guard.nodes));
		let mut after = D::Summary::entry_state(self.domain);
		let results = self.region(&function, &guard.nodes, &arguments, &mut after);
		drop(guard);
		self.active[unit] = false;
		let reads = std::mem::replace(&mut self.reads, caller_reads);
		let summary = D::Summary::of(self.domain, results, after);
		self.update(unit, &reads, Some(summary));
	}

	/// Records the summaries a unit applied, and widens its summary with a new one. The units that
	/// applied the summary wait to be interpreted again if it changes.
	fn update(&mut self, unit: usize, reads: &BTreeSet<usize>, summary: Option<D::Summary>) {
		for &callee in reads {
			self.dependents[callee].insert(unit);
		}
		let Some(summary) = summary else {
			return;
		};
		let next = self.summaries[unit].widen(&summary, self.updates[unit]);
		self.updates[unit] += 1;
		if self.summaries[unit] != next {
			self.summaries[unit] = next;
			self.queue.extend(self.dependents[unit].iter().copied());
		}
	}

	fn root(&mut self, region: &Region, arguments: &[D::Value], state: &mut D::State) -> Vec<D::Value> {
		match region {
			Region::Function(guard) => self.region(ArcMutexGuard::mutex(guard), &guard.nodes, arguments, state),
			Region::Branch(guard) => self.region(ArcMutexGuard::mutex(guard), &guard.nodes, arguments, state),
			Region::Repeat(guard) => self.region(ArcMutexGuard::mutex(guard), &guard.nodes, arguments, state),
		}
	}

	/// Interprets the nodes of `region`, records their facts and returns the values of its results.
	fn region<T: 'static>(
		&mut self,
		region: &Arc<Mutex<T>>,
		nodes: &[Node],
		arguments: &[D::Value],
		state: &mut D::State,
	) -> Vec<D::Value> {
		stacker::maybe_grow(0x1_0000, 0x10_0000, || {
			let mut facts = RegionFacts { values: vec![Vec::new(); nodes.len()] };
			let mut results = None;
			for id in order(nodes) {
				let node = &nodes[id];
				facts.values[id] = match node.shape() {
					Shape::Match(matcher) => self.matcher(&matcher.lock(), &facts, state),
					Shape::Repeat(repeat) => self.repeat(repeat, &facts, state),
					Shape::BranchResults(boundary) => {
						results = Some(facts.values_of(&boundary.sources));
						Vec::new()
					}
					Shape::RepeatResults(boundary) => {
						results = Some(facts.values_of(&boundary.sources));
						Vec::new()
					}
					// A nested function's node is a value like any other. Its body is interpreted as a
					// unit of its own.
					Shape::Function(_) => self.transfer(node, &facts, state),
					Shape::Plain => match node {
						Node::FunctionArguments(_) | Node::BranchArguments(_) | Node::RepeatArguments(_) => {
							assert_eq!(usize::from(node.result_count()), arguments.len(), "a region gets one value per argument");
							arguments.to_vec()
						}
						Node::FunctionResults(function::Results { sources, .. }) => {
							results = Some(facts.values_of(sources));
							Vec::new()
						}
						Node::Identity(Identity { sources }) | Node::Fence(Fence { sources }) => facts.values_of(sources),
						Node::Apply(apply) => self.call(apply, &facts, state),
						_ => self.transfer(node, &facts, state),
					},
				};
			}
			let allocation: Weak<Mutex<T>> = Arc::downgrade(region);
			self.regions.insert(address(region), Interpreted { _allocation: allocation, facts });
			results.expect("a region has a results boundary")
		})
	}

	fn transfer(&self, node: &Node, facts: &RegionFacts<D>, state: &mut D::State) -> Vec<D::Value> {
		let values = self.domain.transfer(node, facts, state);
		assert_eq!(values.len(), usize::from(node.result_count()), "a node has a value per output port");
		values
	}

	/// A call of a function interpreted in the tree applies the function's summary. The domain
	/// handles any other call.
	fn call(&mut self, apply: &Apply, facts: &RegionFacts<D>, state: &mut D::State) -> Vec<D::Value> {
		let unit = self.domain.callee(apply, facts).and_then(|function| self.units.get(&address(&function)).copied());
		let values = match unit {
			Some(unit) => {
				if self.queue.contains(&unit) && self.active.get(unit) == Some(&false) {
					stacker::maybe_grow(0x1_0000, 0x10_0000, || self.summarize(unit));
				}
				self.reads.insert(unit);
				self.summaries[unit].apply(self.domain, apply, facts, state)
			}
			None => self.domain.apply(apply, facts, state),
		};
		assert_eq!(values.len(), usize::from(apply.result_count), "a call has a value per result");
		values
	}

	fn matcher(&mut self, matcher: &Match, facts: &RegionFacts<D>, state: &mut D::State) -> Vec<D::Value> {
		let arguments = facts.values_of(&matcher.arguments);
		let (outputs, after) = matcher
			.branches
			.iter()
			.map(|branch| {
				let mut after = state.clone();
				let guard = branch.lock();
				(self.region(branch, &guard.nodes, &arguments, &mut after), after)
			})
			.reduce(|joined, branch| joined.join(&branch))
			.expect("a match has branches");
		*state = after;
		outputs
	}

	fn repeat(&mut self, repeat: &Arc<Mutex<Repeat>>, facts: &RegionFacts<D>, state: &mut D::State) -> Vec<D::Value> {
		let guard = repeat.lock();
		let mut entry = (facts.values_of(&guard.arguments), state.clone());
		let mut round = 0;
		loop {
			let mut after = entry.1.clone();
			let exit = (self.region(repeat, &guard.nodes, &entry.0, &mut after), after);
			let next = entry.widen(&exit, round);
			if next == entry {
				let (outputs, exit_state) = exit;
				*state = exit_state;
				return outputs;
			}
			entry = next;
			round += 1;
		}
	}
}

/// The ids of a region's nodes, each after every node it uses.
fn order(nodes: &[Node]) -> Vec<usize> {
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
		Bottom,
		Constant(i32),
		Function(usize),
		Top,
	}

	impl Lattice for Flat {
		fn join(&self, other: &Self) -> Self {
			match (self, other) {
				(Self::Bottom, value) | (value, Self::Bottom) => value.clone(),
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

	/// A call adds its callee's writes to the caller's.
	impl Summary<Effects> for Effect {
		fn pending(_: &Effects, results: usize) -> Self {
			Self { results: vec![Flat::Bottom; results], writes: Writes(0) }
		}

		fn entry_state(_: &Effects) -> Writes {
			Writes(0)
		}

		fn of(_: &Effects, results: Vec<Flat>, writes: Writes) -> Self {
			Self { results, writes }
		}

		fn apply(&self, _: &Effects, _: &Apply, _: &RegionFacts<Effects>, state: &mut Writes) -> Vec<Flat> {
			state.0 = state.0.saturating_add(self.writes.0);
			self.results.clone()
		}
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
		type Summary = Effect;

		fn top(&self) -> Flat {
			Flat::Top
		}

		fn top_state(&self) -> Writes {
			Writes(u32::MAX)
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
		let caller = interpretation.summary(domain.function("caller")).unwrap();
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
		let caller = interpretation.summary(domain.function("caller")).unwrap();
		assert_eq!((caller.results.as_slice(), caller.writes), ([Flat::Constant(7)].as_slice(), Writes(3)));
		assert_eq!(domain.transferred_writes.load(Ordering::Relaxed), 3, "each function is interpreted once");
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
		assert_eq!(interpretation.summary(domain.function("branchy")).unwrap().writes, Writes(3));
		assert_eq!(interpretation.summary(domain.function("looping")).unwrap().writes, Writes(u32::MAX));
	}

	#[test]
	fn a_recursive_call_starts_pending() {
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
		let summary = interpretation.summary(domain.function("recursive")).unwrap();
		assert_eq!(summary.results, [Flat::Constant(1)]);
		assert_eq!(summary.writes, Writes(u32::MAX));
	}

	/// A constant, an argument of the function being summarized, a function named by an import, or
	/// none of them. A function is its position in `Relations::functions`.
	#[derive(Clone, PartialEq, Eq, Debug)]
	enum Symbolic {
		Bottom,
		Constant(i32),
		Argument(usize),
		Function(usize),
		Top,
	}

	impl Lattice for Symbolic {
		fn join(&self, other: &Self) -> Self {
			match (self, other) {
				(Self::Bottom, value) | (value, Self::Bottom) => value.clone(),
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
	impl Summary<Relations> for Returns {
		fn arguments(_: &Relations, _: &Arc<Mutex<Function>>, count: usize) -> Vec<Symbolic> {
			(0..count).map(Symbolic::Argument).collect()
		}

		fn pending(_: &Relations, results: usize) -> Self {
			Self(vec![Symbolic::Bottom; results])
		}

		fn entry_state(_: &Relations) {}

		fn of(_: &Relations, results: Vec<Symbolic>, (): ()) -> Self {
			Self(results)
		}

		fn apply(&self, _: &Relations, apply: &Apply, operands: &RegionFacts<Relations>, (): &mut ()) -> Vec<Symbolic> {
			let substitute = |value: &Symbolic| match *value {
				Symbolic::Argument(index) => operands.value(apply.arguments[index]).clone(),
				_ => value.clone(),
			};
			self.0.iter().map(substitute).collect()
		}
	}

	/// A domain that knows constants, arguments and the functions that imports name.
	struct Relations {
		functions: Vec<(Arc<str>, Arc<Mutex<Function>>)>,
	}

	impl Domain for Relations {
		type Value = Symbolic;
		type State = ();
		type Summary = Returns;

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
		assert_eq!(interpretation.summary(&domain.functions[0].1).unwrap().0, [Symbolic::Argument(1)]);
		assert_eq!(interpretation.summary(&domain.functions[1].1).unwrap().0, [Symbolic::Constant(4)]);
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
