//! Data flow graph intermediate representation.

extern crate alloc;

pub use list;

pub use self::{
	link::Link,
	node::{Node, Region, Shape, foreign, operation, region},
	state_tracer::state_source,
};

mod link;
mod node;
mod state_tracer;

pub mod region_driver;
pub mod tracer;
