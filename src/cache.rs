//! Precomputed plan cache.
//!
//! The user requirements explicitly allow extra memory in exchange for
//! throughput. A whole epoch is small compared to model activations, so we
//! compute every item's mask and augmentation plan once and serve canonical
//! indices from contiguous storage afterwards.

use crate::schedule::{outcome_digest, Plan, TaskOutcome, WorkItem};

/// Immutable cache of all outcomes for a [`Plan`].
#[derive(Clone, Debug)]
pub struct PlanCache {
    outcomes: Vec<TaskOutcome>,
    payload_bytes: usize,
}

impl PlanCache {
    /// Build every outcome in canonical order.
    pub fn build(plan: &Plan) -> Self {
        let n = plan.item_count();
        let mut outcomes = Vec::with_capacity(n);
        for index in 0..n {
            outcomes.push(plan.item(index).outcome());
        }
        let payload_bytes = outcomes
            .iter()
            .map(|o| o.dropout.capacity() + std::mem::size_of::<TaskOutcome>())
            .sum();
        Self {
            outcomes,
            payload_bytes,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.outcomes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.outcomes.is_empty()
    }

    /// O(1) lookup by canonical index.
    #[inline]
    pub fn get(&self, index: usize) -> &TaskOutcome {
        &self.outcomes[index]
    }

    #[inline]
    pub fn get_item(&self, item: &WorkItem) -> &TaskOutcome {
        self.get(item.index)
    }

    /// Approximate retained payload, excluding Vec bookkeeping overhead that
    /// is already counted in `size_of::<TaskOutcome>()`.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.payload_bytes
    }

    pub fn digest(&self) -> u64 {
        outcome_digest(&self.outcomes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_matches_direct_computation() {
        let mut plan = Plan::new(123, 3);
        plan.micro_batches = 2;
        plan.batch_size = 5;
        plan.feature_dim = 32;
        let cache = PlanCache::build(&plan);
        assert_eq!(cache.len(), plan.item_count());
        for i in 0..cache.len() {
            assert_eq!(cache.get(i), &plan.item(i).outcome());
        }
        assert_eq!(cache.digest(), outcome_digest(&plan.outcomes(1)));
    }
}
