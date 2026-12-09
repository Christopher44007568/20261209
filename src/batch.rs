//! Batched multi-source traversal.
//!
//! The processor keeps two reusable scratch buffers for its whole lifetime:
//! - `stamps`: per-node epoch marker. A node is visited in group `k` iff
//!   `stamps[node] == k + 1`, so no O(V) clearing happens between groups.
//! - `queue`: BFS queue; capacity is retained across groups.

use crate::graph::Graph;

/// Order-independent fingerprint of a visited set, accumulated while the
/// BFS runs so that no per-group result vector needs to be retained.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fingerprint {
    pub count: u64,
    pub mix_a: u64,
    pub mix_b: u64,
}

impl Fingerprint {
    #[inline]
    fn add_node(&mut self, node: u32) {
        self.count += 1;
        // Two independent splitmix64-derived mixes make accidental
        // collisions across distinct node sets practically impossible.
        let h1 = splitmix64(u64::from(node).wrapping_add(0x9e37_79b9_7f4a_7c15));
        let h2 = splitmix64(u64::from(node) ^ 0xd1b5_4394_efc1_68b7);
        self.mix_a = self.mix_a.wrapping_add(h1);
        self.mix_b ^= h2;
    }

    /// Computes the fingerprint of an already-materialized visited set.
    pub fn of_nodes(nodes: &[u32]) -> Fingerprint {
        let mut fingerprint = Fingerprint::default();
        for &node in nodes {
            fingerprint.add_node(node);
        }
        fingerprint
    }
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

pub struct BatchProcessor<'a> {
    graph: &'a Graph,
    stamps: Vec<u32>,
    queue: Vec<u32>,
}

impl<'a> BatchProcessor<'a> {
    pub fn new(graph: &'a Graph) -> Self {
        BatchProcessor {
            graph,
            stamps: vec![0; graph.node_count as usize],
            queue: Vec::new(),
        }
    }

    /// Scratch memory in bytes (adjacency table is not included).
    pub fn scratch_bytes(&self) -> usize {
        (self.stamps.capacity() + self.queue.capacity()) * std::mem::size_of::<u32>()
    }

    /// Traverses one query group and returns its visited-set fingerprint.
    fn traverse(&mut self, sources: &[u32], epoch: u32) -> Fingerprint {
        let n = self.graph.node_count;
        let mut fingerprint = Fingerprint::default();
        self.queue.clear();

        for &source in sources {
            if source >= n {
                continue;
            }
            let index = source as usize;
            if self.stamps[index] != epoch {
                self.stamps[index] = epoch;
                self.queue.push(source);
                fingerprint.add_node(source);
            }
        }

        let mut head = 0;
        while head < self.queue.len() {
            let node = self.queue[head];
            head += 1;
            for &next in self.graph.neighbors(node) {
                let index = next as usize;
                if self.stamps[index] != epoch {
                    self.stamps[index] = epoch;
                    self.queue.push(next);
                    fingerprint.add_node(next);
                }
            }
        }

        fingerprint
    }

    /// Traverses one query group, materializing the visited set into `out`
    /// (cleared first, capacity retained). Used for exact verification.
    pub fn run_group_collect(
        &mut self,
        sources: &[u32],
        epoch: u32,
        out: &mut Vec<u32>,
    ) -> Fingerprint {
        out.clear();
        let n = self.graph.node_count;
        self.queue.clear();
        let mut fingerprint = Fingerprint::default();

        for &source in sources {
            if source >= n {
                continue;
            }
            let index = source as usize;
            if self.stamps[index] != epoch {
                self.stamps[index] = epoch;
                self.queue.push(source);
                out.push(source);
                fingerprint.add_node(source);
            }
        }

        let mut head = 0;
        while head < self.queue.len() {
            let node = self.queue[head];
            head += 1;
            for &next in self.graph.neighbors(node) {
                let index = next as usize;
                if self.stamps[index] != epoch {
                    self.stamps[index] = epoch;
                    self.queue.push(next);
                    out.push(next);
                    fingerprint.add_node(next);
                }
            }
        }

        fingerprint
    }

    /// Runs all query groups. `base + i + 1` is the epoch of group `i`, so
    /// repeated trials on the same processor never collide. Epoch zero is
    /// never used, keeping zero-initialized stamps safe.
    pub fn run_all(&mut self, groups: &[Vec<u32>], base: u32) -> Vec<Fingerprint> {
        groups
            .iter()
            .enumerate()
            .map(|(i, sources)| self.traverse(sources, base + (i + 1) as u32))
            .collect()
    }
}
