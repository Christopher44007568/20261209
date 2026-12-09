//! Straightforward reference traversal: one independent BFS per query
//! group, with a freshly cleared visited vector each time.

use crate::graph::Graph;

/// Returns the full set of nodes reachable from any source, as a
/// deduplicated vector in discovery order.
pub fn reference_visited(graph: &Graph, sources: &[u32]) -> Vec<u32> {
    let n = graph.node_count as usize;
    let mut seen = vec![false; n];
    let mut queue: Vec<u32> = Vec::new();
    let mut visited: Vec<u32> = Vec::new();

    for &source in sources {
        let index = source as usize;
        if index >= n || seen[index] {
            continue;
        }
        seen[index] = true;
        queue.push(source);
        visited.push(source);
    }

    let mut head = 0;
    while head < queue.len() {
        let node = queue[head];
        head += 1;
        for &next in graph.neighbors(node) {
            let index = next as usize;
            if !seen[index] {
                seen[index] = true;
                queue.push(next);
                visited.push(next);
            }
        }
    }

    visited
}
