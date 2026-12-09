use crate::error::{Result, SummaryError};
use crate::summary::DistanceSummary;
use crate::topk::{sort_hits, Hit, TopK};
use crate::vector::VectorTable;

#[derive(Debug, Clone)]
pub struct NeighborIndex {
    store: VectorTable,
    summary: DistanceSummary,
}

impl NeighborIndex {
    pub fn build(store: VectorTable) -> Self {
        let summary = DistanceSummary::build(&store);
        Self { store, summary }
    }

    pub fn from_parts(store: VectorTable, summary: DistanceSummary) -> Self {
        Self { store, summary }
    }

    pub fn into_parts(self) -> (VectorTable, DistanceSummary) {
        (self.store, self.summary)
    }

    pub fn store(&self) -> &VectorTable {
        &self.store
    }

    pub fn summary(&self) -> &DistanceSummary {
        &self.summary
    }

    pub fn delete(&mut self, id: u32) -> bool {
        self.summary.delete(id)
    }

    pub fn add(&mut self, vector: &[f32]) -> Result<u32> {
        let id = self.store.push(vector)?;
        self.summary.add_vector(id, vector)?;
        Ok(id)
    }

    pub fn affine_transformed(mut self, scale: f32, translation: &[f32]) -> Result<Self> {
        self.store.transform_affine(scale, translation)?;
        self.summary.transform_affine(scale, translation)?;
        Ok(self)
    }

    fn validate_query(&self, query: &[f32], k: usize) -> Result<()> {
        if k == 0 {
            return Err(SummaryError::InvalidDimension("k must be non-zero".into()));
        }
        if query.len() != self.summary.dimension() {
            return Err(SummaryError::InvalidLength(format!(
                "query has {} coordinates, expected {}",
                query.len(),
                self.summary.dimension()
            )));
        }
        Ok(())
    }

    pub fn query_top_k(&self, query: &[f32], k: usize) -> Result<Vec<Hit>> {
        self.validate_query(query, k)?;
        if self.summary.live_count() == 0 {
            return Ok(Vec::new());
        }

        let mut top_k = TopK::new(k);
        for block in self.summary.blocks() {
            if top_k.is_full() {
                if let Some(worst_distance) = top_k.worst_distance_squared() {
                    let lower_bound = block.lower_bound_squared(query);
                    if lower_bound > worst_distance {
                        continue;
                    }
                }
            }

            for offset in 0..block.count {
                let id = block.start + offset;
                if self.summary.is_deleted(id) {
                    continue;
                }
                let distance_squared = self.store.distance_squared(id, query)?;
                top_k.push(id, distance_squared);
            }
        }
        Ok(top_k.into_sorted())
    }

    pub fn rank_all(&self, query: &[f32]) -> Result<Vec<Hit>> {
        if query.len() != self.summary.dimension() {
            return Err(SummaryError::InvalidLength(format!(
                "query has {} coordinates, expected {}",
                query.len(),
                self.summary.dimension()
            )));
        }
        let mut hits = Vec::with_capacity(self.summary.live_count() as usize);
        for id in 0..self.summary.object_count() {
            if self.summary.is_deleted(id) {
                continue;
            }
            let distance_squared = self.store.distance_squared(id, query)?;
            hits.push(Hit::new(id, distance_squared));
        }
        Ok(sort_hits(hits))
    }

    pub fn brute_force_top_k(&self, query: &[f32], k: usize) -> Result<Vec<Hit>> {
        self.validate_query(query, k)?;
        let mut ranked = self.rank_all(query)?;
        ranked.truncate(k);
        Ok(ranked)
    }
}

pub fn count_rank_inversions(actual: &[Hit], expected_order: &[u32]) -> usize {
    let expected_rank = |id: u32| -> Option<usize> {
        expected_order
            .iter()
            .position(|expected_id| *expected_id == id)
    };
    let mut inversions = 0;
    for (left_index, left_hit) in actual.iter().enumerate() {
        let left_rank = expected_rank(left_hit.id);
        for right_hit in actual.iter().skip(left_index + 1) {
            let right_rank = expected_rank(right_hit.id);
            if let (Some(left_rank), Some(right_rank)) = (left_rank, right_rank) {
                if left_rank > right_rank {
                    inversions += 1;
                }
            }
        }
    }
    inversions
}
