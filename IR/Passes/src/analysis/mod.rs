//! Read-only graph queries.

pub use self::{
	repeat_match_correlation::{
		RepeatMatchCorrelation, analyze_repeat_matches, correlated_repeat_condition,
	},
	successor_finder::{Successor, SuccessorFinder},
};

pub(crate) mod congruence;
mod repeat_match_correlation;
mod successor_finder;

pub mod demand;
pub mod interpret;
pub mod kinds;
pub mod known_bits;
pub mod work;
