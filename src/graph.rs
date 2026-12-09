//! CSR (compressed sparse row) adjacency representation.
//!
//! The graph is stored as two flat `u32` arrays:
//! - `offsets[v]..offsets[v+1]` is the half-open edge range for node `v`.
//! - `edges[i]` is the destination node of the edge at index `i`.

#[derive(Clone, Debug)]
pub struct Graph {
    pub node_count: u32,
    pub offsets: Vec<u32>,
    pub edges: Vec<u32>,
}

impl Graph {
    /// Builds a CSR graph from per-node neighbor lists.
    ///
    /// Neighbor lists may contain duplicates or self loops; traversal
    /// semantics are identical to the reference because both consume the
    /// same representation.
    pub fn from_adjacency(adjacency: &[Vec<u32>]) -> Self {
        let node_count = adjacency.len() as u32;
        let mut offsets = Vec::with_capacity(adjacency.len() + 1);
        let total_edges: usize = adjacency.iter().map(Vec::len).sum();
        let mut edges = Vec::with_capacity(total_edges);

        offsets.push(0u32);
        for neighbors in adjacency {
            edges.extend_from_slice(neighbors);
            offsets.push(edges.len() as u32);
        }

        Graph {
            node_count,
            offsets,
            edges,
        }
    }

    #[inline]
    pub fn neighbors(&self, node: u32) -> &[u32] {
        let start = self.offsets[node as usize] as usize;
        let end = self.offsets[node as usize + 1] as usize;
        &self.edges[start..end]
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Bytes occupied by the adjacency table itself (struct fields excluded).
    pub fn adjacency_bytes(&self) -> usize {
        (self.offsets.capacity() + self.edges.capacity()) * std::mem::size_of::<u32>()
    }
}
