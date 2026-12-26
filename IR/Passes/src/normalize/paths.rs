//! Paths as integers.

use alloc::sync::Arc;

use parking_lot::Mutex;

use ir_graph::{Node, region::Function, region_driver};

/// Makes every path of a function, and of the functions in it, the integer of its number, for a
/// target that branches on integers. The passes make paths, so it comes after them.
pub fn into_integers(function: &Arc<Mutex<Function>>) {
	region_driver::run_function(function, &mut |mut region| {
		for node in region.nodes_mut() {
			match node {
				&mut Node::Path(path) => *node = Node::I32(path.unwrap_or(0).into()),
				Node::Match(matcher) => matcher.lock().is_on_path = false,
				_ => {}
			}
		}
	});
}
