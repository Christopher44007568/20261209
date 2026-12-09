//! Deterministic graph and query generation (no external dependencies).

use crate::graph::Graph;

pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn below(&mut self, bound: u32) -> u32 {
        (self.next_u64() % u64::from(bound)) as u32
    }
}

/// Generates a directed graph with strong intra-cluster connectivity and
/// sparse inter-cluster edges, so reachable-set sizes vary with the start
/// node's cluster.
pub fn generate_graph(
    node_count: u32,
    cluster_count: u32,
    avg_degree: u32,
    cross_percent: u32,
    seed: u64,
) -> Graph {
    let mut rng = Rng::new(seed);
    let per_cluster = node_count.div_ceil(cluster_count);
    let mut adjacency: Vec<Vec<u32>> = Vec::with_capacity(node_count as usize);

    for node in 0..node_count {
        let cluster = node / per_cluster;
        let base = cluster * per_cluster;
        let span = (node_count - base).min(per_cluster);
        let degree = avg_degree + rng.below(2);
        let mut neighbors = Vec::with_capacity(degree as usize);

        for _ in 0..degree {
            // Most edges stay inside the cluster; sparse cross-cluster
            // edges keep reachable sets local to the source's component.
            let target = if rng.below(100) >= cross_percent {
                base + rng.below(span)
            } else {
                rng.below(node_count)
            };
            neighbors.push(target);
        }
        adjacency.push(neighbors);
    }

    Graph::from_adjacency(&adjacency)
}

/// Generates `group_count` query groups, each with `sources_per_group`
/// start nodes. Duplicate or out-of-range sources are intentionally allowed
/// at the call boundary; processors must treat them defensively.
pub fn generate_queries(
    group_count: usize,
    sources_per_group: usize,
    node_count: u32,
    seed: u64,
) -> Vec<Vec<u32>> {
    let mut rng = Rng::new(seed ^ 0x1234_5678);
    (0..group_count)
        .map(|_| {
            (0..sources_per_group)
                .map(|_| rng.below(node_count))
                .collect()
        })
        .collect()
}
