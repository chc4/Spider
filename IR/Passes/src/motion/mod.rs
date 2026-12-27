//! Passes that move values or computations across region boundaries.

pub use self::{
	chosen_match_mover::run as move_chosen_match,
	head_controlled_loop_inverter::HeadControlledLoopInverter,
	invariant_port_mover::InvariantPortMover,
	loop_exit_mover::run as move_loop_exits,
	loop_merger::run as merge_loops,
	repeat_condition_canonicalizer::canonicalize_repeat_condition,
};

pub(crate) mod chosen_match_mover;
mod head_controlled_loop_inverter;
mod invariant_port_mover;
mod loop_exit_mover;
mod loop_merger;
mod repeat_condition_canonicalizer;
