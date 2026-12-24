//! Read-only graph queries.

pub use self::{
	repeat_match_correlation::{
		RepeatMatchCorrelation, analyze_repeat_matches, correlated_repeat_condition,
	},
	successor_finder::{Successor, SuccessorFinder},
};

mod repeat_match_correlation;
mod successor_finder;

pub mod interpret;
pub mod known_bits;
pub mod work;
