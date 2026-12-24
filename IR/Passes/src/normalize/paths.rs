//! Paths as integers.

use alloc::sync::Arc;

use parking_lot::Mutex;

use ir_graph::{Node, region::Function, region_driver};

/// Makes every path of a function, and of the functions in it, the integer of its number, for a
/// target that branches on integers.
pub fn into_integers(function: &Arc<Mutex<Function>>) {
	region_driver::run_function(function, &mut |mut region| {
		for node in region.nodes_mut() {
			if let &mut Node::Path(path) = node {
				*node = Node::I32(path.into());
			}
		}
	});
}
