//! What the optimizer does to conditions and paths, over generated programs: it keeps what a program returns,
//! and programs that write one condition in different ways become one graph.

use std::sync::Arc;

use ir_graph::{
	Link, Node, Region,
	operation::{
		Identity,
		integer::{BinaryOperation, BinaryOperator, CompareOperation, CompareOperator, Type},
	},
	region::{Branch, Function, Match, Repeat},
	region_driver,
};
use ir_passes::{
	catalog::Optimizations,
	motion::InvariantPortMover,
	normalize::{DeadPortEliminator, TopologicalCompactor, identity},
	simplify::{conditions, known_bits::Simplified},
};
use ir_pipeline::{OptimizationConfiguration, Optimizer};
use parking_lot::Mutex;
use proptest::prelude::*;

/// The arguments of a generated program.
const ARGUMENTS: u16 = 2;

/// What a path that nothing reads evaluates to. It is the number of no arm.
const UNREAD: i32 = -1;

/// What an operand of a comparison is, in a program or in a graph.
#[derive(Clone, Debug, PartialEq)]
enum Term {
	Argument(u16),
	Constant(i32),
	/// `None` where nothing reads it.
	Path(Option<u16>),
	Compare(CompareOperator, Box<Term>, Box<Term>),
	Binary(BinaryOperator, Box<Term>, Box<Term>),
	/// The arm that the condition, an integer or a path, is the number of.
	Select(Box<Term>, Vec<Term>),
	/// Result `port` of a loop. The results and the condition to go on are of the body's arguments,
	/// which are `initial` and then the results of the round before.
	Loop { initial: Vec<Term>, results: Vec<Term>, condition: Box<Term>, port: u16 },
}

impl Term {
	fn eval(&self, arguments: &[i32]) -> i32 {
		match self {
			&Self::Argument(port) => arguments[usize::from(port)],
			&Self::Constant(value) => value,
			&Self::Path(path) => path.map_or(UNREAD, i32::from),
			Self::Compare(operator, lhs, rhs) => {
				let (lhs, rhs) = (lhs.eval(arguments), rhs.eval(arguments));
				let unsigned = (lhs.cast_unsigned(), rhs.cast_unsigned());
				i32::from(match operator {
					CompareOperator::Equal => lhs == rhs,
					CompareOperator::NotEqual => lhs != rhs,
					CompareOperator::LessThan { is_signed: true } => lhs < rhs,
					CompareOperator::LessThan { is_signed: false } => unsigned.0 < unsigned.1,
					CompareOperator::LessThanEqual { is_signed: true } => lhs <= rhs,
					CompareOperator::LessThanEqual { is_signed: false } => unsigned.0 <= unsigned.1,
				})
			}
			Self::Binary(operator, lhs, rhs) => {
				let (lhs, rhs) = (lhs.eval(arguments), rhs.eval(arguments));
				match operator {
					BinaryOperator::And => lhs & rhs,
					BinaryOperator::Or => lhs | rhs,
					BinaryOperator::ExclusiveOr => lhs ^ rhs,
					BinaryOperator::Add => lhs.wrapping_add(rhs),
					BinaryOperator::Subtract => lhs.wrapping_sub(rhs),
					BinaryOperator::Divide { is_signed: false } => (lhs.cast_unsigned() / rhs.cast_unsigned()).cast_signed(),
					other => panic!("no program has {other:?}"),
				}
			}
			Self::Select(condition, arms) => {
				arms[usize::try_from(condition.eval(arguments)).expect("a condition selects an arm")].eval(arguments)
			}
			Self::Loop { initial, results, condition, port } => {
				let mut current: Vec<i32> = initial.iter().map(|initial| initial.eval(arguments)).collect();
				for _ in 0..=ROUNDS_OF_LOOP {
					let next = results.iter().map(|result| result.eval(&current)).collect();
					let goes_on = condition.eval(&current) != 0;
					current = next;
					if !goes_on {
						return current[usize::from(*port)];
					}
				}
				panic!("the loops of programs end");
			}
		}
	}

	/// It with each argument read from one of two places that are `count` apart.
	fn reading_either(&self, count: u16, choices: &mut impl Iterator<Item = bool>) -> Self {
		let mut either = |term: &Self| Box::new(term.reading_either(count, choices));
		match self {
			&Self::Argument(port) => Self::Argument(if choices.next().expect("there are choices enough") { port + count } else { port }),
			Self::Constant(_) | Self::Path(_) => self.clone(),
			Self::Compare(operator, lhs, rhs) => Self::Compare(*operator, either(lhs), either(rhs)),
			Self::Binary(operator, lhs, rhs) => Self::Binary(*operator, either(lhs), either(rhs)),
			Self::Select(condition, arms) => Self::Select(either(condition), arms.iter().map(|arm| *either(arm)).collect()),
			// Only what a loop starts with is of the arguments around it.
			Self::Loop { initial, results, condition, port } => {
				let initial = initial.iter().map(|initial| *either(initial)).collect();
				Self::Loop { initial, results: results.clone(), condition: condition.clone(), port: *port }
			}
		}
	}

	/// Whether it gives a path, which only a condition reads.
	fn is_path(&self) -> bool {
		match self {
			Self::Path(_) => true,
			Self::Select(_, arms) => arms.iter().any(Self::is_path),
			Self::Loop { results, port, .. } => results[usize::from(*port)].is_path(),
			_ => false,
		}
	}

	/// Adds the nodes that compute it to a region whose node `arguments` is its `count` arguments.
	fn add(&self, nodes: &mut Vec<Node>, arguments: u32, count: u16) -> Link {
		match self {
			&Self::Argument(port) => Link(arguments, port),
			&Self::Constant(value) => Node::add_i32_into(nodes, value),
			&Self::Path(path) => Node::add_path_into(nodes, path),
			Self::Compare(operator, lhs, rhs) => {
				let (lhs, rhs) = (lhs.add(nodes, arguments, count), rhs.add(nodes, arguments, count));
				CompareOperation::add_into(nodes, lhs, rhs, Type::I32, *operator)
			}
			Self::Binary(operator, lhs, rhs) => {
				let (lhs, rhs) = (lhs.add(nodes, arguments, count), rhs.add(nodes, arguments, count));
				BinaryOperation::add_into(nodes, lhs, rhs, Type::I32, *operator)
			}
			Self::Select(condition, arms) => {
				let is_on_path = condition.is_path();
				let condition = condition.add(nodes, arguments, count);
				let passed = (0..count).map(|port| Link(arguments, port)).collect();
				let matcher = Match::create(passed, condition, |parent, count| {
					let branch = |arm: &Self| Branch::create(parent.clone(), count, |nodes, arguments| vec![arm.add(nodes, arguments, count)]);
					arms.iter().map(branch).collect()
				});
				matcher.lock().is_on_path = is_on_path;
				let id = u32::try_from(nodes.len()).unwrap();
				nodes.push(Node::Match(matcher));
				Link(id, 0)
			}
			Self::Loop { initial, results, condition, port } => {
				let initial: Vec<Link> = initial.iter().map(|initial| initial.add(nodes, arguments, count)).collect();
				let inner = u16::try_from(initial.len()).unwrap();
				let id = Repeat::add_into(nodes, initial, |nodes, arguments| {
					let results = results.iter().map(|result| result.add(nodes, arguments, inner)).collect();
					(results, condition.add(nodes, arguments, inner))
				});
				Link(id, *port)
			}
		}
	}

	/// What a value of a region computes, given what the region's arguments are.
	fn of(nodes: &[Node], link: Link, arguments: &[Self]) -> Self {
		let of = |link| Box::new(Self::of(nodes, link, arguments));
		let integer = |link| {
			let operand = of(link);
			assert!(!operand.is_path(), "an operation is of a path");
			operand
		};
		match &nodes[usize::try_from(link.0).unwrap()] {
			Node::FunctionArguments(_) | Node::BranchArguments(_) | Node::RepeatArguments(_) => arguments[usize::from(link.1)].clone(),
			Node::Identity(identity) => Self::of(nodes, identity.sources[usize::from(link.1)], arguments),
			&Node::I32(value) => Self::Constant(value),
			&Node::Path(path) => Self::Path(path),
			Node::IntegerCompareOperation(compare) => Self::Compare(compare.operator, integer(compare.lhs), integer(compare.rhs)),
			Node::IntegerBinaryOperation(binary) => Self::Binary(binary.operator, integer(binary.lhs), integer(binary.rhs)),
			Node::Match(matcher) => {
				let matcher = matcher.lock();
				let passed: Vec<Self> = matcher.arguments.iter().map(|&argument| *of(argument)).collect();
				let arm = |branch: &Arc<Mutex<_>>| {
					let branch: parking_lot::MutexGuard<'_, ir_graph::region::Branch> = branch.lock();
					Self::of(&branch.nodes, branch.results().sources[usize::from(link.1)], &passed)
				};
				let condition = of(matcher.condition);
				assert_eq!(condition.is_path(), matcher.is_on_path, "a match knows what its condition is");
				Self::Select(condition, matcher.branches.iter().map(arm).collect())
			}
			Node::Repeat(repeat) => {
				let repeat = repeat.lock();
				let initial = repeat.arguments.iter().map(|&argument| *of(argument)).collect();
				let passed: Vec<Self> = (0..repeat.argument_count()).map(Self::Argument).collect();
				let inner = |link| Self::of(&repeat.nodes, link, &passed);
				let results = repeat.results();
				Self::Loop {
					initial,
					results: results.sources.iter().map(|&source| inner(source)).collect(),
					condition: Box::new(inner(results.condition)),
					port: link.1,
				}
			}
			_ => panic!("a graph of a program has only what programs have"),
		}
	}
}

/// The most rounds of a generated loop.
const ROUNDS_OF_LOOP: i32 = 3;

/// Rounds enough for the passes to settle on any generated program. The limit keeps passes that undo
/// each other from running forever, and `the_passes_settle` finds them.
const ROUNDS: u32 = 12;

fn after_passes(program: &Term) -> Arc<Mutex<Function>> {
	after_rewrites(program, usize::MAX).0
}

fn built(program: &Term) -> Arc<Mutex<Function>> {
	Function::create(ARGUMENTS, |nodes, arguments| vec![program.add(nodes, arguments, ARGUMENTS)])
}

/// A program after no more than `rewrite_limit` rewrites, and how many there were.
fn after_rewrites(program: &Term, rewrite_limit: usize) -> (Arc<Mutex<Function>>, usize) {
	let function = built(program);
	let count = run(&function, rewrite_limit);
	(function, count)
}

/// Runs the passes for no more than `rewrite_limit` rewrites, and gives how many there were.
fn run(function: &Arc<Mutex<Function>>, rewrite_limit: usize) -> usize {
	run_within(function, ROUNDS, rewrite_limit)
}

fn run_within(function: &Arc<Mutex<Function>>, round_limit: u32, rewrite_limit: usize) -> usize {
	let configuration = OptimizationConfiguration { optimizations: Optimizations::all(), round_limit, rewrite_limit };
	let mut optimizer = Optimizer::new();
	optimizer.run(function, &configuration, &mut |_, _| Simplified::default());
	optimizer.rewrites().len()
}

/// Whether the passes come to an end on a function by themselves.
fn settles(function: &Arc<Mutex<Function>>) -> bool {
	run_within(function, u32::MAX, MOST_REWRITES) < MOST_REWRITES
}

fn term(function: &Mutex<Function>) -> Term {
	let function = function.lock();
	let arguments: Vec<Term> = (0..ARGUMENTS).map(Term::Argument).collect();
	Term::of(&function.nodes, function.results().sources[0], &arguments)
}

/// What a program is after every pass.
fn optimized(program: &Term) -> Term {
	term(&after_passes(program))
}

/// More rewrites than any program here takes.
const MOST_REWRITES: usize = 2000;

/// Values around those that the generated constants compare with.
const VALUES: [i32; 10] = [0, 1, 2, 3, 4, 5, i32::MAX, i32::MIN, -2, -1];

fn constant() -> impl Strategy<Value = Term> {
	prop::sample::select(&VALUES[..]).prop_map(Term::Constant)
}

fn comparison(arguments: u16) -> impl Strategy<Value = Term> {
	comparison_with(arguments, prop_oneof![5 => constant(), 1 => (0..arguments).prop_map(Term::Argument)].boxed())
}

fn comparison_with(arguments: u16, other: BoxedStrategy<Term>) -> impl Strategy<Value = Term> {
	let operator = prop_oneof![
		4 => Just(CompareOperator::Equal),
		2 => Just(CompareOperator::NotEqual),
		1 => any::<bool>().prop_map(|is_signed| CompareOperator::LessThan { is_signed }),
		1 => any::<bool>().prop_map(|is_signed| CompareOperator::LessThanEqual { is_signed }),
	];
	(operator, 0..arguments, other, any::<bool>()).prop_map(|(operator, port, other, is_swapped)| {
		let (lhs, rhs) = (Box::new(Term::Argument(port)), Box::new(other));
		if is_swapped { Term::Compare(operator, rhs, lhs) } else { Term::Compare(operator, lhs, rhs) }
	})
}

fn condition(arguments: u16) -> impl Strategy<Value = Term> {
	comparison(arguments).prop_recursive(3, 6, 2, |inner| {
		let operator = prop_oneof![Just(BinaryOperator::And), Just(BinaryOperator::Or), Just(BinaryOperator::ExclusiveOr)];
		(operator, inner.clone(), inner).prop_map(|(operator, lhs, rhs)| Term::Binary(operator, Box::new(lhs), Box::new(rhs)))
	})
}

/// A division, which can trap and so is work that no pass copies or does where it was not done.
fn work(arguments: u16) -> impl Strategy<Value = Term> {
	(0..arguments, 2..9).prop_map(|(port, divisor)| {
		let operator = BinaryOperator::Divide { is_signed: false };
		Term::Binary(operator, Box::new(Term::Argument(port)), Box::new(Term::Constant(divisor)))
	})
}

/// What a loop does or gives on its way out.
fn leaving(arguments: u16) -> impl Strategy<Value = Term> {
	prop_oneof![2 => work(arguments), 1 => constant(), 1 => (0..arguments).prop_map(Term::Argument)]
}

/// The most paths that a generated choice is between.
const PATHS: u16 = 4;

/// Nested selects of paths below `count`.
fn path(arguments: u16, count: u16) -> BoxedStrategy<Term> {
	let leaf = (0..count).prop_map(|path| Term::Path(Some(path)));
	leaf.prop_recursive(3, 8, 2, move |inner| {
		(condition(arguments), inner.clone(), inner)
			.prop_map(|(condition, on_false, on_true)| Term::Select(Box::new(condition), vec![on_false, on_true]))
	})
	.boxed()
}

/// A path that a loop, whose rounds are counted, chooses again in each round or leaves with. Before
/// the first round there is none.
fn path_of_loop(count: u16) -> BoxedStrategy<Term> {
	let (round, chosen) = (ARGUMENTS, ARGUMENTS + 1);
	(path(ARGUMENTS + 1, count), 1..=ROUNDS_OF_LOOP)
		.prop_map(move |(path, rounds)| {
			let arguments = (0..ARGUMENTS).map(Term::Argument);
			let next = Term::Binary(BinaryOperator::Add, Box::new(Term::Argument(round)), Box::new(Term::Constant(1)));
			let is_signed = true;
			Term::Loop {
				initial: arguments.clone().chain([Term::Constant(0), Term::Path(None)]).collect(),
				results: arguments.chain([next.clone(), path]).collect(),
				condition: Box::new(Term::Compare(CompareOperator::LessThan { is_signed }, Box::new(next), Box::new(Term::Constant(rounds)))),
				port: chosen,
			}
		})
		.boxed()
}

/// A match on a path that `path` makes, of arms that `arm` makes.
fn dispatch(path: impl Fn(u16) -> BoxedStrategy<Term> + 'static, arm: BoxedStrategy<Term>) -> BoxedStrategy<Term> {
	(2..=PATHS)
		.prop_flat_map(move |count| (path(count), prop::collection::vec(arm.clone(), usize::from(count))))
		.prop_map(|(path, arms)| Term::Select(Box::new(path), arms))
		.boxed()
}

/// A path that is chosen only where a match on another one reads it.
fn path_read_on_one_way(arguments: u16, arm: BoxedStrategy<Term>) -> BoxedStrategy<Term> {
	let ways = (2..=PATHS).prop_flat_map(move |count| (path(arguments, count), prop::collection::vec(arm.clone(), usize::from(count) + 1)));
	(condition(arguments), ways)
		.prop_map(|(condition, (path, mut arms))| {
			let unread = arms.pop().expect("an arm beside those of the path");
			let choose = |on_false, on_true| Box::new(Term::Select(Box::new(condition.clone()), vec![on_false, on_true]));
			let read = Term::Select(choose(Term::Path(None), path), arms);
			Term::Select(choose(Term::Path(Some(0)), Term::Path(Some(1))), vec![unread, read])
		})
		.boxed()
}

/// Nested selects of constants, arguments, conditions and what `leaf` makes.
fn selects(arguments: u16, leaf: BoxedStrategy<Term>) -> BoxedStrategy<Term> {
	let value = prop_oneof![constant(), (0..arguments).prop_map(Term::Argument), condition(arguments), work(arguments)].boxed();
	let on_path = dispatch(move |count| path(arguments, count), value.clone());
	let leaf = prop_oneof![3 => value.clone(), 1 => leaf, 1 => on_path, 1 => path_read_on_one_way(arguments, value)];
	leaf.prop_recursive(3, 8, 2, move |inner| {
		(condition(arguments), inner.clone(), inner)
			.prop_map(|(condition, on_false, on_true)| Term::Select(Box::new(condition), vec![on_false, on_true]))
	})
	.boxed()
}

/// A loop of up to `ROUNDS_OF_LOOP` rounds over the arguments, the number of the round and a value that
/// each round computes. It returns one of the last two.
fn repeat() -> BoxedStrategy<Term> {
	let (round, value) = (ARGUMENTS, ARGUMENTS + 1);
	let body = selects(ARGUMENTS + 2, constant().boxed());
	(constant(), body, 1..=ROUNDS_OF_LOOP, round..=value)
		.prop_map(move |(first, body, rounds, port)| {
			let arguments = (0..ARGUMENTS).map(Term::Argument);
			let next = Term::Binary(BinaryOperator::Add, Box::new(Term::Argument(round)), Box::new(Term::Constant(1)));
			let is_signed = true;
			Term::Loop {
				initial: arguments.clone().chain([Term::Constant(0), first]).collect(),
				results: arguments.chain([next.clone(), body]).collect(),
				condition: Box::new(Term::Compare(CompareOperator::LessThan { is_signed }, Box::new(next), Box::new(Term::Constant(rounds)))),
				port,
			}
		})
		.boxed()
}

/// A loop whose carries are each there twice, with `choices` of which one is read. Both are handed on as one
/// value. It returns what the loop returns.
fn carried_twice(repeat: &Term, choices: &mut impl Iterator<Item = bool>) -> Term {
	let Term::Loop { initial, results, condition, port } = repeat else { panic!("only a loop has carries") };
	let count = u16::try_from(initial.len()).unwrap();
	let twice = |terms: &[Term]| terms.iter().chain(terms).cloned().collect();
	let results: Vec<Term> = results.iter().map(|result| result.reading_either(count, choices)).collect();
	let condition = Box::new(condition.reading_either(count, choices));
	Term::Loop { initial: twice(initial), results: twice(&results), condition, port: *port }
}

/// What a loop over the arguments, the number of the round and a value starts with.
fn first_round(value: Term) -> impl Iterator<Item = Term> {
	(0..ARGUMENTS).map(Term::Argument).chain([Term::Constant(0), value])
}

/// What a round of that loop gives, where `value` is of what the round before gave.
fn round(value: Term) -> impl Iterator<Item = Term> {
	let next = Term::Binary(BinaryOperator::Add, Box::new(Term::Argument(ARGUMENTS)), Box::new(Term::Constant(1)));
	(0..ARGUMENTS).map(Term::Argument).chain([next, value])
}

/// Whether `test` holds and the round is before round `last`.
fn before_round(last: i32, test: Term) -> Term {
	let is_before = Term::Compare(CompareOperator::LessThan { is_signed: true }, Box::new(Term::Argument(ARGUMENTS)), Box::new(Term::Constant(last)));
	Term::Binary(BinaryOperator::And, Box::new(is_before), Box::new(test))
}

/// How many values the loops of a function carry.
fn carry_count(function: &Arc<Mutex<Function>>) -> u16 {
	let mut count = 0;
	region_driver::run_function(function, &mut |region| {
		if let Region::Repeat(repeat) = region {
			count += repeat.argument_count();
		}
	});
	count
}

fn program() -> impl Strategy<Value = Term> {
	let after_loop = dispatch(path_of_loop, prop_oneof![constant(), condition(ARGUMENTS)].boxed());
	selects(ARGUMENTS, prop_oneof![repeat(), after_loop].boxed())
}

/// The opposite of a condition, by the opposites of its tests.
fn opposite(term: &Term) -> Term {
	match term {
		Term::Compare(operator, lhs, rhs) => {
			let (operator, is_swapped) = match *operator {
				CompareOperator::Equal => (CompareOperator::NotEqual, false),
				CompareOperator::NotEqual => (CompareOperator::Equal, false),
				CompareOperator::LessThan { is_signed } => (CompareOperator::LessThanEqual { is_signed }, true),
				CompareOperator::LessThanEqual { is_signed } => (CompareOperator::LessThan { is_signed }, true),
			};
			let (lhs, rhs) = if is_swapped { (rhs, lhs) } else { (lhs, rhs) };
			Term::Compare(operator, lhs.clone(), rhs.clone())
		}
		Term::Binary(operator, lhs, rhs) => {
			let (operator, lhs) = match operator {
				BinaryOperator::And => (BinaryOperator::Or, opposite(lhs)),
				BinaryOperator::Or => (BinaryOperator::And, opposite(lhs)),
				_ => (*operator, lhs.as_ref().clone()),
			};
			Term::Binary(operator, Box::new(lhs), Box::new(opposite(rhs)))
		}
		other => panic!("a condition is no {other:?}"),
	}
}

/// The same condition written another way, as the choices say at each place.
fn respelled(term: &Term, choices: &mut impl Iterator<Item = u8>) -> Term {
	let not = |term: Term| Term::Compare(CompareOperator::Equal, Box::new(term), Box::new(Term::Constant(0)));
	let (written, complement) = match term {
		Term::Compare(..) => (term.clone(), opposite(term)),
		Term::Binary(operator, lhs, rhs) => {
			let (lhs, rhs) = (Box::new(respelled(lhs, choices)), Box::new(respelled(rhs, choices)));
			let is_swapped = choices.next() == Some(0);
			let (lhs, rhs) = if is_swapped { (rhs, lhs) } else { (lhs, rhs) };
			let written = Term::Binary(*operator, lhs.clone(), rhs.clone());
			let complement = match operator {
				BinaryOperator::And => Term::Binary(BinaryOperator::Or, Box::new(not(*lhs)), Box::new(not(*rhs))),
				BinaryOperator::Or => Term::Binary(BinaryOperator::And, Box::new(not(*lhs)), Box::new(not(*rhs))),
				_ => not(written.clone()),
			};
			(written, complement)
		}
		other => panic!("a condition is no {other:?}"),
	};
	match choices.next() {
		Some(0) => not(complement),
		Some(1) => Term::Binary(BinaryOperator::And, Box::new(written.clone()), Box::new(written)),
		Some(2) => Term::Select(Box::new(complement), vec![Term::Constant(1), Term::Constant(0)]),
		_ => written,
	}
}

/// Adds a match that gives path 1 as soon as a test holds, and otherwise path 0 and a value.
fn add_tests_in_a_row(nodes: &mut Vec<Node>, arguments: u32, tests: &[Term], value: &Term) -> u32 {
	let [test, rest @ ..] = tests else { panic!("there is a test") };
	let condition = test.add(nodes, arguments, ARGUMENTS);
	let passed = (0..ARGUMENTS).map(|port| Link(arguments, port)).collect();
	Match::add_if_into(
		nodes,
		passed,
		condition,
		|nodes, arguments| {
			if rest.is_empty() {
				vec![value.add(nodes, arguments, ARGUMENTS), Node::add_path_into(nodes, Some(0))]
			} else {
				let id = add_tests_in_a_row(nodes, arguments, rest, value);
				vec![Link(id, 0), Link(id, 1)]
			}
		},
		|nodes, _| vec![Node::add_i32_into(nodes, 0), Node::add_path_into(nodes, Some(1))],
	)
}

/// What a round does after a test of what it has so far: where the test does not hold it leaves the loop with a
/// value, and otherwise it computes one more and goes to the next.
#[derive(Clone, Debug)]
struct Way {
	test: Term,
	leaves_with: Term,
	next: Term,
}

/// The ways out of a round. Each is of the arguments and the values computed before it.
fn ways() -> impl Strategy<Value = Vec<Way>> {
	let way = |count| (condition(count), leaving(count), work(count)).prop_map(|(test, leaves_with, next)| Way { test, leaves_with, next });
	(way(ARGUMENTS + 2), way(ARGUMENTS + 3), way(ARGUMENTS + 4), 1..=3_usize).prop_map(|(first, second, third, count)| {
		let mut ways = vec![first, second, third];
		ways.truncate(count);
		ways
	})
}

/// Adds the matches of a round that takes these ways, of `count` values. They give what the round does and
/// whether the loop goes on, as a path or as an integer. One that takes no way out does while `again` holds.
fn add_ways(nodes: &mut Vec<Node>, arguments: u32, count: u16, ways: &[Way], again: &Term, is_on_path: bool) -> Vec<Link> {
	let choice = |choice: u16| if is_on_path { Term::Path(Some(choice)) } else { Term::Constant(choice.into()) };
	let [way, rest @ ..] = ways else {
		let goes_on = if is_on_path { Term::Select(Box::new(again.clone()), vec![choice(0), choice(1)]) } else { again.clone() };
		return vec![Link(arguments, count - 1), goes_on.add(nodes, arguments, count)];
	};
	let test = way.test.add(nodes, arguments, count);
	let passed = (0..count).map(|port| Link(arguments, port)).collect();
	let id = Match::add_if_into(
		nodes,
		passed,
		test,
		|nodes, arguments| vec![way.leaves_with.add(nodes, arguments, count), choice(0).add(nodes, arguments, count)],
		|nodes, arguments| {
			let mut passed: Vec<Link> = (0..count).map(|port| Link(arguments, port)).collect();
			passed.push(way.next.add(nodes, arguments, count));
			let after = add_passed(nodes, &passed);
			add_ways(nodes, after, count + 1, rest, again, is_on_path)
		},
	);
	vec![Link(id, 0), Link(id, 1)]
}

/// A loop whose rounds take these ways, and go on after them while `again` holds.
#[derive(Clone, Debug)]
struct SeveralWaysOut {
	start: Term,
	ways: Vec<Way>,
	again: Term,
	is_on_path: bool,
}

impl SeveralWaysOut {
	fn build(&self) -> Arc<Mutex<Function>> {
		let (value, count) = (ARGUMENTS + 1, ARGUMENTS + 2);
		Function::create(ARGUMENTS, |nodes, passed| {
			let initial = first_round(self.start.clone()).map(|term| term.add(nodes, passed, ARGUMENTS)).collect();
			let id = Repeat::add_into(nodes, initial, |nodes, carried| {
				let mut results: Vec<Link> = round(Term::Argument(value)).map(|result| result.add(nodes, carried, count)).collect();
				let after = add_passed(nodes, &results);
				let [given, goes_on] = add_ways(nodes, after, count, &self.ways, &self.again, self.is_on_path)[..] else {
					panic!("a round gives two values")
				};
				results[usize::from(value)] = given;
				(results, goes_on)
			});
			vec![Link(id, value)]
		})
	}
}

fn several_ways_out() -> impl Strategy<Value = SeveralWaysOut> {
	(constant(), ways(), condition(ARGUMENTS + 2), 1..=ROUNDS_OF_LOOP, any::<bool>())
		.prop_map(|(start, ways, test, rounds, is_on_path)| SeveralWaysOut { start, ways, again: before_round(rounds, test), is_on_path })
}

/// Adds what `after` gives of the arguments and of `value`.
fn after_value(nodes: &mut Vec<Node>, arguments: u32, value: Link, after: &Term) -> Link {
	let values: Vec<_> = (0..ARGUMENTS).map(|port| Link(arguments, port)).chain([value]).collect();
	let passed = add_passed(nodes, &values);
	after.add(nodes, passed, ARGUMENTS + 1)
}

/// Adds a node whose ports are `values`, to add terms of them.
fn add_passed(nodes: &mut Vec<Node>, values: &[Link]) -> u32 {
	let id = u32::try_from(nodes.len()).unwrap();
	nodes.push(Node::Identity(Identity { sources: values.iter().copied().collect() }));
	id
}

/// Every pair of values that the arguments are tested with.
fn inputs() -> impl Iterator<Item = [i32; 2]> {
	VALUES.into_iter().flat_map(|x| VALUES.map(|y| [x, y]))
}

proptest! {
	#![proptest_config(ProptestConfig { cases: 512, failure_persistence: None, rng_seed: prop::test_runner::RngSeed::Fixed(0), ..ProptestConfig::default() })]

	#[test]
	fn the_passes_settle(program in program()) {
		let function = after_passes(&program);
		let before = term(&function);
		let changed = conditions::simplify(&mut Region::Function(Mutex::lock_arc(&function)), true).changed;
		prop_assert!(!changed, "{:?} becomes {:?}", before, term(&function));
	}

	#[test]
	fn a_region_is_given_only_what_it_uses(program in program()) {
		let function = after_passes(&program);
		let mut trimmed = false;

		region_driver::run_function(&function, &mut |mut region| {
			identity::remove(region.nodes_mut());
			TopologicalCompactor::new().run(&mut region);
			trimmed |= DeadPortEliminator::new().run(region.nodes_mut());
		});

		prop_assert!(!trimmed);
	}

	#[test]
	fn a_program_returns_what_it_did_after_any_rewrite(program in program(), limit in any::<prop::sample::Index>()) {
		let all = after_rewrites(&program, usize::MAX).1;
		let limit = limit.index(all + 1);
		let (function, count) = after_rewrites(&program, limit);
		prop_assert_eq!(count, limit);
		let result = term(&function);
		for arguments in inputs() {
			prop_assert_eq!(program.eval(&arguments), result.eval(&arguments), "{:?} of {:?}", arguments, result);
		}
	}

	#[test]
	fn a_program_returns_what_it_did(program in program()) {
		let result = optimized(&program);
		for arguments in inputs() {
			prop_assert_eq!(program.eval(&arguments), result.eval(&arguments), "{:?} of {:?}", arguments, result);
		}
	}

	#[test]
	fn a_condition_has_one_form_however_it_is_written(condition in condition(ARGUMENTS), choices in prop::collection::vec(0..6_u8, 32)) {
		let other = respelled(&condition, &mut choices.into_iter().chain(std::iter::repeat(5)));
		prop_assert_eq!(optimized(&condition), optimized(&other), "{:?}", other);
	}

	#[test]
	fn a_choice_is_that_of_the_opposite_condition_the_other_way_around(condition in condition(ARGUMENTS), first in work(ARGUMENTS), other in work(ARGUMENTS)) {
		let choice = |condition: &Term, arms: [&Term; 2]| Term::Select(Box::new(condition.clone()), arms.map(Term::clone).to_vec());
		prop_assert_eq!(optimized(&choice(&condition, [&first, &other])), optimized(&choice(&opposite(&condition), [&other, &first])));
	}

	#[test]
	fn a_choice_of_two_numbers_is_that_of_the_opposite_condition(condition in condition(ARGUMENTS), numbers in prop::array::uniform2(-9..9_i32), choices in prop::collection::vec(0..6_u8, 32)) {
		let choice = |condition: &Term, numbers: [i32; 2]| Term::Select(Box::new(condition.clone()), numbers.map(Term::Constant).to_vec());
		let [first, other] = numbers;
		let opposite = respelled(&opposite(&condition), &mut choices.into_iter().chain(std::iter::repeat(5)));
		prop_assert_eq!(optimized(&choice(&condition, [first, other])), optimized(&choice(&opposite, [other, first])));
	}

	/// The other form chooses a path by tests in a row, and works where they all fail, before a match on
	/// the path. The tests are against constants, since the passes do not relate `a < b` to `b < a`.
	#[test]
	fn an_arm_that_several_tests_lead_to_has_one_form(
		tests in prop::collection::vec(comparison_with(ARGUMENTS, constant().boxed()), 2..4), shared in work(ARGUMENTS), otherwise in work(ARGUMENTS)
	) {
		let any = |lhs, rhs| Term::Binary(BinaryOperator::Or, Box::new(lhs), Box::new(rhs));
		let whole = Term::Select(Box::new(tests.iter().cloned().reduce(any).unwrap()), vec![otherwise.clone(), shared.clone()]);
		let jumps = Function::create(ARGUMENTS, |nodes, arguments| {
			let first = add_tests_in_a_row(nodes, arguments, &tests, &otherwise);
			let passed = (0..ARGUMENTS).map(|port| Link(arguments, port)).chain([Link(first, 0)]).collect();
			let second = Match::create(passed, Link(first, 1), |parent, count| {
				let otherwise = Branch::create(parent.clone(), count, |_, arguments| vec![Link(arguments, ARGUMENTS)]);
				let shared = Branch::create(parent.clone(), count, |nodes, arguments| vec![shared.add(nodes, arguments, count)]);
				vec![otherwise, shared]
			});
			second.lock().is_on_path = true;
			nodes.push(Node::Match(second));
			vec![Link(u32::try_from(nodes.len() - 1).unwrap(), 0)]
		});
		run(&jumps, usize::MAX);
		prop_assert_eq!(term(&jumps), optimized(&whole));
	}

	/// The other form tests again, after the tests in a row, whether one of them held.
	#[test]
	fn a_match_on_what_tests_before_it_decide_is_part_of_them(
		tests in prop::collection::vec(comparison_with(ARGUMENTS, constant().boxed()), 2..4), shared in work(ARGUMENTS), otherwise in work(ARGUMENTS),
		choices in prop::collection::vec(0..6_u8, 32)
	) {
		let any = |lhs, rhs| Term::Binary(BinaryOperator::Or, Box::new(lhs), Box::new(rhs));
		let one = tests.iter().cloned().reduce(any).unwrap();
		let whole = Term::Select(Box::new(one.clone()), vec![otherwise.clone(), shared.clone()]);
		let again = respelled(&one, &mut choices.into_iter().chain(std::iter::repeat(5)));
		let twice = Function::create(ARGUMENTS, |nodes, arguments| {
			let first = add_tests_in_a_row(nodes, arguments, &tests, &otherwise);
			let condition = again.add(nodes, arguments, ARGUMENTS);
			let passed = (0..ARGUMENTS).map(|port| Link(arguments, port)).chain([Link(first, 0)]).collect();
			let second = Match::add_if_into(
				nodes,
				passed,
				condition,
				|_, arguments| vec![Link(arguments, ARGUMENTS)],
				|nodes, arguments| vec![shared.add(nodes, arguments, ARGUMENTS + 1)],
			);
			vec![Link(second, 0)]
		});
		run(&twice, usize::MAX);
		prop_assert_eq!(term(&twice), optimized(&whole));
	}

	/// The second match works only where the first one's test held and another one does.
	#[test]
	fn a_match_that_one_branch_before_it_leaves_open_is_in_that_branch(
		tests in prop::array::uniform2(comparison_with(ARGUMENTS, constant().boxed())), before in prop::array::uniform2(work(ARGUMENTS)), after in work(ARGUMENTS + 1)
	) {
		let [first, second] = tests;
		let build = |is_inside: bool| Function::create(ARGUMENTS, |nodes, passed| {
			let add_second = |nodes: &mut Vec<Node>, arguments: u32, value: Link, test: &Term| {
				let condition = test.add(nodes, arguments, ARGUMENTS);
				let given = (0..ARGUMENTS).map(|port| Link(arguments, port)).chain([value]).collect();
				let id = Match::add_if_into(
					nodes,
					given,
					condition,
					|_, arguments| vec![Link(arguments, ARGUMENTS)],
					|nodes, arguments| vec![after.add(nodes, arguments, ARGUMENTS + 1)],
				);
				Link(id, 0)
			};
			let condition = first.add(nodes, passed, ARGUMENTS);
			let id = Match::add_if_into(
				nodes,
				(0..ARGUMENTS).map(|port| Link(passed, port)).collect(),
				condition,
				|nodes, arguments| vec![before[0].add(nodes, arguments, ARGUMENTS)],
				|nodes, arguments| {
					let value = before[1].add(nodes, arguments, ARGUMENTS);
					vec![if is_inside { add_second(nodes, arguments, value, &second) } else { value }]
				},
			);
			let both = Term::Binary(BinaryOperator::And, Box::new(first.clone()), Box::new(second.clone()));
			vec![if is_inside { Link(id, 0) } else { add_second(nodes, passed, Link(id, 0), &both) }]
		});
		let [inside, outside] = [true, false].map(|is_inside| {
			let function = build(is_inside);
			run(&function, usize::MAX);
			term(&function)
		});
		prop_assert_eq!(inside, outside);
	}

	/// The first match works in each branch and gives a number, in a branch one that a condition chooses. The
	/// second match is on the number. The other form works where the first one would give the number.
	#[test]
	fn a_match_on_what_the_branches_of_another_compute_is_part_of_them(
		tests in prop::array::uniform2(comparison_with(ARGUMENTS, constant().boxed())), before in prop::array::uniform2(work(ARGUMENTS)),
		after in work(ARGUMENTS + 1), offset in 1..5
	) {
		let [test, chooses] = tests;
		let build = |is_inside: bool| Function::create(ARGUMENTS, |nodes, passed| {
			let add_after = |nodes: &mut Vec<Node>, arguments: u32, value: Link, condition: Link| {
				let given = (0..ARGUMENTS).map(|port| Link(arguments, port)).chain([value]).collect();
				let id = Match::add_if_into(
					nodes,
					given,
					condition,
					|_, arguments| vec![Link(arguments, ARGUMENTS)],
					|nodes, arguments| vec![after.add(nodes, arguments, ARGUMENTS + 1)],
				);
				Link(id, 0)
			};
			let condition = test.add(nodes, passed, ARGUMENTS);
			let id = Match::add_if_into(
				nodes,
				(0..ARGUMENTS).map(|port| Link(passed, port)).collect(),
				condition,
				|nodes, arguments| vec![before[0].add(nodes, arguments, ARGUMENTS), Node::add_i32_into(nodes, offset)],
				|nodes, arguments| {
					let value = before[1].add(nodes, arguments, ARGUMENTS);
					let chosen = chooses.add(nodes, arguments, ARGUMENTS);
					let offset = Node::add_i32_into(nodes, offset);
					let number = BinaryOperation::add_into(nodes, chosen, offset, Type::I32, BinaryOperator::Add);
					vec![if is_inside { add_after(nodes, arguments, value, chosen) } else { value }, number]
				},
			);
			let number = Node::add_i32_into(nodes, offset + 1);
			let is_chosen = CompareOperation::add_into(nodes, Link(id, 1), number, Type::I32, CompareOperator::Equal);
			vec![if is_inside { Link(id, 0) } else { add_after(nodes, passed, Link(id, 0), is_chosen) }]
		});
		let [inside, outside] = [true, false].map(|is_inside| {
			let function = build(is_inside);
			run(&function, usize::MAX);
			term(&function)
		});
		prop_assert_eq!(inside, outside);
	}

	/// The first match gives the number of one of three ways, two of them from one branch. What comes after
	/// is a chain of tests of the number, whose last arm works. The other form works in the first match.
	#[test]
	fn a_chain_of_tests_of_the_way_taken_is_part_of_the_match_that_took_it(
		tests in prop::array::uniform2(comparison_with(ARGUMENTS, constant().boxed())), before in prop::array::uniform2(work(ARGUMENTS)),
		after in work(ARGUMENTS + 1), way in 0..3
	) {
		let [test, chooses] = tests;
		let build = |is_inside: bool| Function::create(ARGUMENTS, |nodes, passed| {
			let add_after = |nodes: &mut Vec<Node>, arguments: u32, value: Link| {
				let given: Vec<_> = (0..ARGUMENTS).map(|port| Link(arguments, port)).chain([value]).collect();
				(given, |nodes: &mut Vec<Node>, arguments: u32| vec![after.add(nodes, arguments, ARGUMENTS + 1)])
			};
			let is_way = |nodes: &mut Vec<Node>, number: Link, other: i32| {
				let other = Node::add_i32_into(nodes, other);
				CompareOperation::add_into(nodes, number, other, Type::I32, CompareOperator::Equal)
			};
			// The ways are 0, and 1 or 2 where the test holds.
			let condition = test.add(nodes, passed, ARGUMENTS);
			let id = Match::add_if_into(
				nodes,
				(0..ARGUMENTS).map(|port| Link(passed, port)).collect(),
				condition,
				|nodes, arguments| {
					let value = before[0].add(nodes, arguments, ARGUMENTS);
					let value = if is_inside && way == 0 { after_value(nodes, arguments, value, &after) } else { value };
					vec![value, Node::add_i32_into(nodes, 0)]
				},
				|nodes, arguments| {
					let value = before[1].add(nodes, arguments, ARGUMENTS);
					let chosen = chooses.add(nodes, arguments, ARGUMENTS);
					let one = Node::add_i32_into(nodes, 1);
					let number = BinaryOperation::add_into(nodes, chosen, one, Type::I32, BinaryOperator::Add);
					let value = if is_inside && way != 0 {
						let is_taken = is_way(nodes, number, way);
						let (given, work) = add_after(nodes, arguments, value);
						Link(Match::add_if_into(nodes, given, is_taken, |_, arguments| vec![Link(arguments, ARGUMENTS)], work), 0)
					} else {
						value
					};
					vec![value, number]
				},
			);
			if is_inside {
				return vec![Link(id, 0)];
			}
			let [first, second] = [(way + 1) % 3, (way + 2) % 3];
			let is_first = is_way(nodes, Link(id, 1), first);
			let (mut given, work) = add_after(nodes, passed, Link(id, 0));
			given.push(Link(id, 1));
			let chain = Match::add_if_into(
				nodes,
				given,
				is_first,
				|nodes, arguments| {
					let is_second = is_way(nodes, Link(arguments, ARGUMENTS + 1), second);
					let given = (0..=ARGUMENTS).map(|port| Link(arguments, port)).collect();
					vec![Link(Match::add_if_into(nodes, given, is_second, work, |_, arguments| vec![Link(arguments, ARGUMENTS)]), 0)]
				},
				|_, arguments| vec![Link(arguments, ARGUMENTS)],
			);
			vec![Link(chain, 0)]
		});
		let [inside, outside] = [true, false].map(|is_inside| {
			let function = build(is_inside);
			run(&function, usize::MAX);
			term(&function)
		});
		prop_assert_eq!(inside, outside);
	}

	/// Two ways lead to one arm, and only one of them has to test whether to work first.
	#[test]
	fn a_test_that_an_arm_begins_with_goes_where_it_is_open(
		ways in prop::array::uniform3(comparison_with(ARGUMENTS, constant().boxed())), kept in 0..ARGUMENTS, first in work(ARGUMENTS), divisor in 2..9, other in work(ARGUMENTS)
	) {
		let [is_early, is_other, is_working] = &ways;
		let arguments = |id: u32| (0..ARGUMENTS).map(move |port| Link(id, port));
		let choose = |nodes: &mut Vec<Node>, arguments: Vec<Link>, condition: Link, on_false: &dyn Fn(&mut Vec<Node>, u32) -> Vec<Link>, on_true: &dyn Fn(&mut Vec<Node>, u32) -> Vec<Link>| {
			nodes.push(Node::Match(Match::create_if(arguments, condition, on_false, on_true)));
			u32::try_from(nodes.len() - 1).unwrap()
		};
		let work_or_keep = |nodes: &mut Vec<Node>, from: u32, condition: Link| {
			Link(choose(nodes, arguments(from).collect(), condition, &|_, inner| vec![Link(inner, kept)], &|nodes, inner| vec![first.add(nodes, inner, ARGUMENTS)]), 0)
		};
		let program = |is_in_arm: bool| Function::create(ARGUMENTS, |nodes, outer| {
			let decided = |nodes: &mut Vec<Node>, from: u32| if is_in_arm { Node::add_i32_into(nodes, 0) } else { Link(from, kept) };
			let condition = is_early.add(nodes, outer, ARGUMENTS);
			let ways = choose(nodes, arguments(outer).collect(), condition, &|nodes, from| {
				let condition = is_other.add(nodes, from, ARGUMENTS);
				let ways = choose(nodes, arguments(from).collect(), condition, &|nodes, from| {
					let path = Term::Path(Some(0)).add(nodes, from, ARGUMENTS);
					let test = is_working.add(nodes, from, ARGUMENTS);
					vec![path, if is_in_arm { test } else { work_or_keep(nodes, from, test) }]
				}, &|nodes, from| vec![Term::Path(Some(1)).add(nodes, from, ARGUMENTS), decided(nodes, from)]);
				vec![Link(ways, 0), Link(ways, 1)]
			}, &|nodes, from| vec![Term::Path(Some(0)).add(nodes, from, ARGUMENTS), decided(nodes, from)]);
			let passed = arguments(outer).chain([Link(ways, 1)]).collect();
			let arm = choose(nodes, passed, Link(ways, 0), &|nodes, from| {
				let given = Link(from, ARGUMENTS);
				let value = if is_in_arm { work_or_keep(nodes, from, given) } else { given };
				let divisor = Node::add_i32_into(nodes, divisor);
				vec![BinaryOperation::add_into(nodes, value, divisor, Type::I32, BinaryOperator::Divide { is_signed: false })]
			}, &|nodes, from| vec![other.add(nodes, from, ARGUMENTS)]);
			let Node::Match(matcher) = &nodes[usize::try_from(arm).unwrap()] else { unreachable!() };
			matcher.lock().is_on_path = true;
			vec![Link(arm, 0)]
		});
		let [in_arm, in_front] = [true, false].map(|is_in_arm| {
			let program = program(is_in_arm);
			run(&program, usize::MAX);
			term(&program)
		});
		prop_assert_eq!(in_arm, in_front);
	}

	#[test]
	fn a_match_is_given_a_value_once(test in condition(ARGUMENTS), arms in prop::array::uniform2(work(ARGUMENTS)), choices in prop::collection::vec(any::<bool>(), 8)) {
		let mut choices = choices.into_iter().chain(std::iter::repeat(false));
		let arms = arms.map(|arm| arm.reading_either(ARGUMENTS, &mut choices));
		let function = Function::create(ARGUMENTS, |nodes, passed| {
			let condition = test.add(nodes, passed, ARGUMENTS);
			let given = (0..2 * ARGUMENTS).map(|port| Link(passed, port % ARGUMENTS)).collect();
			let matcher = Match::create(given, condition, |parent, count| {
				let arm = |arm: &Term| Branch::create(parent.clone(), count, |nodes, arguments| vec![arm.add(nodes, arguments, count)]);
				arms.iter().map(arm).collect()
			});
			nodes.push(Node::Match(matcher));
			vec![Link(u32::try_from(nodes.len()).unwrap() - 1, 0)]
		});
		run(&function, usize::MAX);
		region_driver::run_function(&function, &mut |mut region| {
			for node in region.nodes_mut() {
				if let Node::Match(matcher) = node {
					let given = matcher.lock().arguments.clone();
					assert!((1..given.len()).all(|port| !given[..port].contains(&given[port])), "{given:?}");
				}
			}
		});
	}

	#[test]
	fn a_value_that_a_loop_carries_twice_is_carried_once(repeat in repeat(), choices in prop::collection::vec(any::<bool>(), 64)) {
		let twice = carried_twice(&repeat, &mut choices.into_iter().cycle());
		let [once, twice] = [&repeat, &twice].map(after_passes);
		prop_assert_eq!(carry_count(&once), carry_count(&twice));
		for arguments in inputs() {
			prop_assert_eq!(term(&once).eval(&arguments), term(&twice).eval(&arguments));
		}
	}

	#[test]
	fn a_value_that_only_its_own_next_rounds_read_is_not_carried(repeat in repeat(), start in constant(), next in selects(ARGUMENTS + 3, constant().boxed())) {
		let mut more = repeat.clone();
		let Term::Loop { initial, results, .. } = &mut more else { panic!("only a loop has carries") };
		initial.push(start);
		results.push(next);
		let [without, with] = [&repeat, &more].map(after_passes);
		prop_assert_eq!(carry_count(&without), carry_count(&with));
		prop_assert_eq!(term(&without), term(&with));
	}

	/// The loop around the other one goes on by a test of what that one gives, which the inner loop can make as
	/// well. What comes after the inner loop is work.
	#[test]
	fn a_loop_that_begins_with_a_loop_is_one_loop(
		start in constant(), next in work(ARGUMENTS + 2), rest in work(ARGUMENTS + 2), tests in prop::array::uniform2(condition(ARGUMENTS + 2)),
		rounds in 1..=ROUNDS_OF_LOOP, is_decided_inside in any::<bool>()
	) {
		let (value, count) = (ARGUMENTS + 1, ARGUMENTS + 2);
		let [goes_on, goes_on_outside] = tests.map(|test| before_round(rounds, test));
		let add_round = |nodes: &mut Vec<Node>, carried: u32| -> (Vec<Link>, Link) {
			(round(next.clone()).map(|result| result.add(nodes, carried, count)).collect(), goes_on.add(nodes, carried, count))
		};
		let looping = |body: &dyn Fn(&mut Vec<Node>, u32) -> (Vec<Link>, Link)| {
			Function::create(ARGUMENTS, |nodes, passed| {
				let initial = first_round(start.clone()).map(|term| term.add(nodes, passed, ARGUMENTS)).collect();
				vec![Link(Repeat::add_into(nodes, initial, |nodes, carried| body(nodes, carried)), value)]
			})
		};
		let nested = looping(&|nodes, carried| {
			let mut initial: Vec<Link> = (0..count).map(|port| Link(carried, port)).collect();
			initial.push(Node::add_i32_into(nodes, 0));
			let inner = Repeat::add_into(nodes, initial, |nodes, carried| {
				let (mut given, goes_on) = add_round(nodes, carried);
				let after = add_passed(nodes, &given);
				given.push(goes_on_outside.add(nodes, after, count));
				(given, goes_on)
			});
			let mut results: Vec<Link> = (0..value).map(|port| Link(inner, port)).collect();
			results.push(rest.add(nodes, inner, count));
			let goes_on = if is_decided_inside { Link(inner, count) } else { goes_on_outside.add(nodes, inner, count) };
			(results, goes_on)
		});
		let one = looping(&|nodes, carried| {
			let (mut given, goes_on) = add_round(nodes, carried);
			let choice = Match::add_if_into(
				nodes,
				given.clone(),
				goes_on,
				|nodes, arguments| {
					let paths = [0, 1].map(|path| Term::Path(Some(path))).to_vec();
					let again = Term::Select(Box::new(goes_on_outside.clone()), paths);
					vec![rest.add(nodes, arguments, count), again.add(nodes, arguments, count)]
				},
				|nodes, arguments| vec![Link(arguments, value), Node::add_path_into(nodes, Some(1))],
			);
			given[usize::from(value)] = Link(choice, 0);
			(given, Link(choice, 1))
		});
		let before = term(&nested);
		for function in [&nested, &one] {
			run(function, usize::MAX);
		}
		let after = term(&nested);
		for arguments in inputs() {
			prop_assert_eq!(before.eval(&arguments), after.eval(&arguments), "{:?} of {:?}", arguments, after);
		}
		prop_assert_eq!(after, term(&one));
	}

	/// The work goes on in one branch of the first test, which also makes the second one of a value from
	/// outside. The match after it is on a path from there, or on the tests again.
	#[test]
	fn a_decision_made_beside_work_is_that_of_its_tests(
		tests in prop::array::uniform2(condition(ARGUMENTS)), first in work(ARGUMENTS), arms in prop::array::uniform2(work(ARGUMENTS + 1)),
		is_on_path in any::<bool>()
	) {
		let [test, other] = tests;
		let build = |is_beside: bool| Function::create(ARGUMENTS, |nodes, passed| {
			let choice = |choice: u16| if is_on_path { Term::Path(Some(choice)) } else { Term::Constant(choice.into()) };
			let choose = |test: &Term, on_false: Term, on_true: Term| Term::Select(Box::new(test.clone()), vec![on_false, on_true]);
			let arguments: Vec<Link> = (0..ARGUMENTS).map(|port| Link(passed, port)).collect();
			let condition = test.add(nodes, passed, ARGUMENTS);
			let id = Match::add_if_into(
				nodes,
				arguments.clone(),
				condition,
				|nodes, arguments| {
					let decision = choose(&other, choice(0), choice(1)).add(nodes, arguments, ARGUMENTS);
					vec![first.add(nodes, arguments, ARGUMENTS), decision]
				},
				|nodes, arguments| vec![Link(arguments, 0), choice(1).add(nodes, arguments, ARGUMENTS)],
			);
			let after = if is_beside {
				Link(id, 1)
			} else {
				choose(&test, choose(&other, choice(0), choice(1)), choice(1)).add(nodes, passed, ARGUMENTS)
			};
			let given: Vec<Link> = arguments.into_iter().chain([Link(id, 0)]).collect();
			let matcher = Match::create(given, after, |parent, count| {
				let arm = |arm: &Term| Branch::create(parent.clone(), count, |nodes, arguments| vec![arm.add(nodes, arguments, count)]);
				arms.iter().map(arm).collect()
			});
			matcher.lock().is_on_path = is_on_path;
			nodes.push(Node::Match(matcher));
			vec![Link(u32::try_from(nodes.len()).unwrap() - 1, 0)]
		});
		let before = term(&build(true));
		let [beside, outside] = [true, false].map(|is_beside| {
			let function = build(is_beside);
			run(&function, usize::MAX);
			term(&function)
		});
		for arguments in inputs() {
			prop_assert_eq!(before.eval(&arguments), beside.eval(&arguments), "{:?} of {:?}", arguments, beside);
		}
		prop_assert_eq!(beside, outside);
	}

	#[test]
	fn a_loop_with_several_ways_out_returns_what_it_did(repeat in several_ways_out(), limit in any::<prop::sample::Index>()) {
		let before = term(&repeat.build());
		let [function, stopped] = [(); 2].map(|()| repeat.build());
		let rewrites = run(&function, usize::MAX);
		run(&stopped, limit.index(rewrites + 1));
		for after in [function, stopped] {
			let after = term(&after);
			for arguments in inputs() {
				prop_assert_eq!(before.eval(&arguments), after.eval(&arguments), "{:?} of {:?}", arguments, after);
			}
		}
	}

	/// The loop never changes what `test` is of, so the match after it is on what the loop gives, or on the
	/// test again. The loop gives whether that holds or the round goes on, which the last one does not.
	#[test]
	fn a_decision_of_what_a_loop_is_given_is_that_of_its_tests(
		start in constant(), next in work(ARGUMENTS + 2), test in condition(ARGUMENTS), other in condition(ARGUMENTS + 1),
		arms in prop::array::uniform2(work(ARGUMENTS + 2)), is_on_path in any::<bool>(), rounds in 1..=ROUNDS_OF_LOOP
	) {
		let count = ARGUMENTS + 2;
		let choice = |choice: u16| if is_on_path { Term::Path(Some(choice)) } else { Term::Constant(choice.into()) };
		let choose = |test: Term| Term::Select(Box::new(test), vec![choice(0), choice(1)]);
		let goes_on = before_round(rounds, Term::Constant(1));
		let part = Term::Binary(BinaryOperator::And, Box::new(goes_on.clone()), Box::new(other));
		let decision = choose(Term::Binary(BinaryOperator::Or, Box::new(test.clone()), Box::new(part)));
		let build = |is_given: bool| Function::create(ARGUMENTS, |nodes, passed| {
			let mut initial: Vec<Link> = first_round(start.clone()).map(|term| term.add(nodes, passed, ARGUMENTS)).collect();
			if is_given {
				initial.push(choice(0).add(nodes, passed, ARGUMENTS));
			}
			let id = Repeat::add_into(nodes, initial, |nodes, carried| {
				let mut results: Vec<Link> = round(next.clone()).map(|result| result.add(nodes, carried, count)).collect();
				if is_given {
					results.push(decision.add(nodes, carried, count));
				}
				(results, goes_on.add(nodes, carried, count))
			});
			let after = if is_given { Link(id, count) } else { choose(test.clone()).add(nodes, passed, ARGUMENTS) };
			let matcher = Match::create((0..count).map(|port| Link(id, port)).collect(), after, |parent, count| {
				let arm = |arm: &Term| Branch::create(parent.clone(), count, |nodes, arguments| vec![arm.add(nodes, arguments, count)]);
				arms.iter().map(arm).collect()
			});
			matcher.lock().is_on_path = is_on_path;
			nodes.push(Node::Match(matcher));
			vec![Link(u32::try_from(nodes.len()).unwrap() - 1, 0)]
		});
		let before = term(&build(true));
		let [given, outside] = [true, false].map(|is_given| {
			let function = build(is_given);
			run(&function, usize::MAX);
			term(&function)
		});
		for arguments in inputs() {
			prop_assert_eq!(before.eval(&arguments), given.eval(&arguments), "{:?} of {:?}", arguments, given);
		}
		prop_assert_eq!(given, outside);
	}

	#[test]
	fn a_loop_with_several_ways_out_settles(repeat in several_ways_out()) {
		prop_assert!(settles(&repeat.build()));
	}

	/// A loop takes turns, and leaves only from the second. No round reads the turn that it hands on on its way out.
	#[test]
	fn a_loop_that_takes_turns_settles(
		start in constant(), works in prop::array::uniform3(leaving(ARGUMENTS + 2)), tests in prop::array::uniform2(condition(ARGUMENTS)),
		left_with in 0..2_u16, is_on_path in any::<bool>(), is_read in any::<bool>()
	) {
		let (value, count) = (ARGUMENTS + 1, ARGUMENTS + 2);
		let path = |nodes: &mut Vec<Node>, path| Node::add_path_into(nodes, Some(path));
		let turn = |turn: u16| if is_on_path { Term::Path(Some(turn)) } else { Term::Constant(turn.into()) };
		let [starts_with, goes_on] = &tests;
		let [first, second, last] = &works;
		let function = Function::create(ARGUMENTS, |nodes, passed| {
			let mut initial: Vec<Link> = first_round(start).map(|term| term.add(nodes, passed, ARGUMENTS)).collect();
			initial.push(Term::Select(Box::new(starts_with.clone()), vec![turn(0), turn(1)]).add(nodes, passed, ARGUMENTS));
			let id = Repeat::add_into(nodes, initial, |nodes, carried| {
				let mut results: Vec<Link> = round(Term::Argument(value)).map(|result| result.add(nodes, carried, count)).collect();
				let passed = (0..count).map(|port| Link(carried, port)).collect();
				let matcher = Match::create(passed, Link(carried, count), |parent, count| {
					let first = Branch::create(parent.clone(), count, |nodes, arguments| {
						vec![first.add(nodes, arguments, count), turn(1).add(nodes, arguments, count), path(nodes, 1)]
					});
					let second = Branch::create(parent.clone(), count, |nodes, arguments| {
						let passed = (0..count).map(|port| Link(arguments, port)).collect();
						let goes_on = goes_on.add(nodes, arguments, count);
						let id = Match::add_if_into(
							nodes,
							passed,
							goes_on,
							|nodes, arguments| vec![last.add(nodes, arguments, count), turn(left_with).add(nodes, arguments, count), path(nodes, 0)],
							|nodes, arguments| vec![second.add(nodes, arguments, count), turn(0).add(nodes, arguments, count), path(nodes, 1)],
						);
						(0..3).map(|port| Link(id, port)).collect()
					});
					vec![first, second]
				});
				matcher.lock().is_on_path = is_on_path;
				nodes.push(Node::Match(matcher));
				let id = u32::try_from(nodes.len()).unwrap() - 1;
				results[usize::from(value)] = Link(id, 0);
				results.push(Link(id, 1));
				(results, Link(id, 2))
			});
			if !is_read {
				return vec![Link(id, value)];
			}
			let matcher = Match::create(vec![Link(id, value)], Link(id, count), |parent, count| {
				let given = [Term::Constant(5), Term::Argument(0)];
				given.map(|given| Branch::create(parent.clone(), count, |nodes, arguments| vec![given.add(nodes, arguments, count)])).to_vec()
			});
			matcher.lock().is_on_path = is_on_path;
			nodes.push(Node::Match(matcher));
			vec![Link(u32::try_from(nodes.len()).unwrap() - 1, 0)]
		});
		prop_assert!(settles(&function));
	}

	/// A loop goes on where every test holds, and gives what the first that does not has for it. That is made in
	/// the loop, or after it where the loop gives a path that says which it is.
	#[test]
	fn work_on_the_way_out_of_a_loop_is_after_it(
		start in constant(), next in work(ARGUMENTS + 2), ways in prop::collection::vec((condition(ARGUMENTS + 2), leaving(ARGUMENTS + 2)), 1..=3),
		rounds in 1..=ROUNDS_OF_LOOP
	) {
		let (value, count) = (ARGUMENTS + 1, ARGUMENTS + 2);
		let ways: Vec<(Term, Term)> = ways.into_iter().map(|(test, work)| (before_round(rounds, test), work)).collect();
		// What the last test that holds gives, or what `leave` does for the first that does not.
		let choose = |goes_on: Term, leave: &dyn Fn(usize) -> Term| {
			ways.iter().enumerate().rev().fold(goes_on, |goes_on, (way, (test, _))| Term::Select(Box::new(test.clone()), vec![leave(way), goes_on]))
		};
		let path = |path: usize| Term::Path(Some(u16::try_from(path).unwrap()));
		let looping = |given: Term, way: Option<Term>| {
			Function::create(ARGUMENTS, |nodes, passed| {
				let mut initial: Vec<Link> = first_round(start.clone()).map(|term| term.add(nodes, passed, ARGUMENTS)).collect();
				if way.is_some() {
					initial.push(Node::add_path_into(nodes, None));
				}
				let id = Repeat::add_into(nodes, initial, |nodes, carried| {
					let mut results: Vec<Link> = round(next.clone()).map(|result| result.add(nodes, carried, count)).collect();
					let after = add_passed(nodes, &results);
					results[usize::from(value)] = given.add(nodes, after, count);
					results.extend(way.as_ref().map(|way| way.add(nodes, after, count)));
					(results, choose(path(1), &|_| path(0)).add(nodes, after, count))
				});
				let Some(_) = way else { return vec![Link(id, value)] };
				let passed = (0..count).map(|port| Link(id, port)).collect();
				let matcher = Match::create(passed, Link(id, count), |parent, count| {
					let work = |(_, work): &(Term, Term)| Branch::create(parent.clone(), count, |nodes, arguments| vec![work.add(nodes, arguments, count)]);
					// A match has two branches at least.
					ways.iter().chain((ways.len() == 1).then(|| &ways[0])).map(work).collect()
				});
				matcher.lock().is_on_path = true;
				nodes.push(Node::Match(matcher));
				vec![Link(u32::try_from(nodes.len()).unwrap() - 1, 0)]
			})
		};
		let inside = looping(choose(Term::Argument(value), &|way| ways[way].1.clone()), None);
		let after = looping(Term::Argument(value), Some(choose(Term::Path(None), &path)));
		let before = term(&inside);
		for function in [&inside, &after] {
			run(function, usize::MAX);
		}
		let moved = term(&inside);
		for arguments in inputs() {
			prop_assert_eq!(before.eval(&arguments), moved.eval(&arguments), "{:?} of {:?}", arguments, moved);
		}
		prop_assert_eq!(moved, term(&after));
	}

	#[test]
	fn carries_that_one_branch_leaves_as_they_are_are_one(first in constant(), test in condition(ARGUMENTS + 1), work in work(ARGUMENTS), rounds in 1..=ROUNDS_OF_LOOP, turns in prop::array::uniform2(any::<bool>())) {
		let (round, value) = (ARGUMENTS, ARGUMENTS + 1);
		let next = Term::Binary(BinaryOperator::Add, Box::new(Term::Argument(round)), Box::new(Term::Constant(1)));
		let goes_on = Term::Compare(CompareOperator::LessThan { is_signed: true }, Box::new(next.clone()), Box::new(Term::Constant(rounds)));
		let arguments = || (0..ARGUMENTS).map(Term::Argument);
		let carrying = |count: u16| {
			let handed_on = (0..count).map(|copy| {
				// A round leaves each copy as it is, or gives it what the other one holds.
				let kept = value + if count == 2 && turns[usize::from(copy)] { 1 - copy } else { copy };
				Term::Select(Box::new(test.clone()), vec![Term::Argument(kept), work.clone()])
			});
			Term::Loop {
				initial: arguments().chain([Term::Constant(0)]).chain((0..count).map(|_| first.clone())).collect(),
				results: arguments().chain([next.clone()]).chain(handed_on).collect(),
				condition: Box::new(goes_on.clone()),
				port: value + count - 1,
			}
		};
		let [once, twice] = [1, 2].map(|count| after_passes(&carrying(count)));
		prop_assert_eq!(carry_count(&once), carry_count(&twice));
		prop_assert_eq!(term(&once), term(&twice));
	}

	#[test]
	fn what_a_loop_gives_does_not_depend_on_a_start_that_no_round_reads(repeat in repeat(), start in -2..3_i32, taken in any::<prop::sample::Index>()) {
		let Term::Loop { initial, results, condition, .. } = repeat else { panic!("only a loop has carries") };
		let port = u16::try_from(taken.index(initial.len())).unwrap();
		let count = u16::try_from(initial.len()).unwrap();
		let mut more = (initial.clone(), results.clone());
		more.0.push(Term::Constant(start));
		more.1.push(results[usize::from(port)].clone());
		let read = Term::Loop { initial, results, condition: condition.clone(), port };
		let unread = Term::Loop { initial: more.0, results: more.1, condition, port: count };
		prop_assert_eq!(optimized(&read), optimized(&unread));
	}

	#[test]
	fn a_value_from_the_round_before_is_not_that_of_this_round(repeat in repeat(), start in 0..ARGUMENTS, late in any::<prop::sample::Index>(), divisor in 2..9) {
		let Term::Loop { mut initial, mut results, condition, .. } = repeat else { panic!("only a loop has carries") };
		let count = u16::try_from(initial.len()).unwrap();
		let late = u16::try_from(late.index(initial.len())).unwrap();
		let operator = BinaryOperator::Divide { is_signed: false };
		initial.extend([Term::Argument(start), Term::Constant(0)]);
		results.extend([
			Term::Argument(late),
			Term::Binary(operator, Box::new(Term::Argument(count)), Box::new(Term::Constant(divisor))),
		]);
		let program = Term::Loop { initial, results, condition, port: count + 1 };
		// The other passes put identities between the values of a loop, so the pass is also run without them.
		let moved = built(&program);
		let mut mover = InvariantPortMover::new();
		region_driver::run_function(&moved, &mut |mut region| {
			let _ = mover.run(region.nodes_mut());
		});
		let [moved, optimized] = [term(&moved), optimized(&program)];
		for arguments in inputs() {
			let expected = program.eval(&arguments);
			prop_assert_eq!(&expected, &moved.eval(&arguments));
			prop_assert_eq!(&expected, &optimized.eval(&arguments));
		}
	}

	#[test]
	fn a_path_that_stands_for_a_number_is_the_number(
		test in condition(ARGUMENTS), swapped in any::<bool>(), number in 0..ARGUMENTS, first in work(ARGUMENTS), second in work(ARGUMENTS)
	) {
		let choose = |fixed, open| {
			let places = if swapped { vec![open, fixed] } else { vec![fixed, open] };
			let chosen = Term::Select(Box::new(test.clone()), places);
			optimized(&Term::Select(Box::new(chosen), vec![first.clone(), second.clone()]))
		};
		let number = Term::Argument(number);
		let path = Term::Select(Box::new(number.clone()), vec![Term::Path(Some(0)), Term::Path(Some(1))]);
		prop_assert_eq!(choose(Term::Constant(0), number), choose(Term::Path(Some(0)), path));
	}

	#[test]
	fn a_path_that_a_loop_takes_from_a_number_keeps_its_meaning(
		rounds in 1..=ROUNDS_OF_LOOP, numbers in prop::array::uniform2(0..ARGUMENTS), is_turned in any::<bool>(), test in condition(ARGUMENTS),
		is_idle in any::<bool>()
	) {
		let (round, chosen) = (ARGUMENTS, ARGUMENTS + 1);
		let paths = if is_turned { [1, 0] } else { [0, 1] }.map(|path| Term::Path(Some(path)));
		let [first, second] = numbers.map(|number| Term::Select(Box::new(Term::Argument(number)), paths.to_vec()));
		let next = Term::Binary(BinaryOperator::Add, Box::new(Term::Argument(round)), Box::new(Term::Constant(1)));
		let goes_on = Term::Compare(CompareOperator::LessThan { is_signed: true }, Box::new(next.clone()), Box::new(Term::Constant(rounds)));
		let mut path = Term::Select(Box::new(test), vec![first, second]);
		if is_idle {
			// Only the last round chooses.
			path = Term::Select(Box::new(goes_on.clone()), vec![path, Term::Path(None)]);
		}
		let arguments = (0..ARGUMENTS).map(Term::Argument);
		let repeat = Term::Loop {
			initial: arguments.clone().chain([Term::Constant(0), Term::Path(None)]).collect(),
			results: arguments.chain([next, path]).collect(),
			condition: Box::new(goes_on),
			port: chosen,
		};
		// Arms that differ show which one is taken.
		let program = Term::Select(Box::new(repeat), vec![Term::Constant(2), Term::Constant(3)]);
		let optimized = optimized(&program);
		for arguments in [[0, 0], [0, 1], [1, 0], [1, 1]] {
			prop_assert_eq!(program.eval(&arguments), optimized.eval(&arguments));
		}
	}

	/// A loop on 1 never ends, so the two are compared and not run.
	#[test]
	fn a_loop_on_one_path_is_on_the_number(repeat in repeat(), goes_on in 0..2_u16) {
		let on = |chosen: Term| {
			let Term::Loop { initial, results, port, .. } = repeat.clone() else { unreachable!() };
			Term::Loop { initial, results, condition: Box::new(chosen), port }
		};
		prop_assert_eq!(optimized(&on(Term::Path(Some(goes_on)))), optimized(&on(Term::Constant(goes_on.into()))));
	}

	#[test]
	fn what_a_loop_starts_with_and_never_reads_is_nothing(value in work(ARGUMENTS), first in constant(), other in constant()) {
		let starting_with = |initial| {
			let goes_on = Term::Compare(CompareOperator::Equal, Box::new(Term::Argument(0)), Box::new(Term::Constant(0)));
			let results = vec![Term::Constant(1), Term::Argument(1), value.clone()];
			let initial = vec![Term::Argument(0), Term::Argument(1), initial];
			optimized(&Term::Loop { initial, results, condition: Box::new(goes_on), port: 2 })
		};
		prop_assert_eq!(starting_with(first), starting_with(other));
	}

	#[test]
	fn a_condition_is_decided_in_its_own_branches(condition in condition(ARGUMENTS), choices in prop::collection::vec(0..6_u8, 32)) {
		let inner = respelled(&condition, &mut choices.into_iter().chain(std::iter::repeat(5)));
		let nested = Term::Select(Box::new(condition.clone()), vec![inner.clone(), inner]);
		prop_assert_eq!(optimized(&nested), optimized(&condition));
	}
}
