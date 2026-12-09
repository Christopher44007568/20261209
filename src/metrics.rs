#[derive(Debug, Clone)]
pub struct LatencyStats {
    sorted_ns: Vec<u128>,
}

impl LatencyStats {
    pub fn from_samples(mut samples_ns: Vec<u128>) -> Self {
        samples_ns.sort_unstable();
        Self {
            sorted_ns: samples_ns,
        }
    }

    pub fn len(&self) -> usize {
        self.sorted_ns.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sorted_ns.is_empty()
    }

    pub fn percentile_ns(&self, percentile: f64) -> u128 {
        assert!(!self.is_empty());
        let rank = (percentile / 100.0 * self.len() as f64).ceil() as usize;
        let index = rank.saturating_sub(1).min(self.len() - 1);
        self.sorted_ns[index]
    }

    pub fn min_ns(&self) -> u128 {
        *self.sorted_ns.first().unwrap()
    }

    pub fn max_ns(&self) -> u128 {
        *self.sorted_ns.last().unwrap()
    }

    pub fn slowest_five_percent_count(&self) -> usize {
        (self.len() * 5).div_ceil(100)
    }

    pub fn slowest_five_percent_worst_ns(&self) -> u128 {
        self.max_ns()
    }

    pub fn as_millis(nanoseconds: u128) -> f64 {
        nanoseconds as f64 / 1_000_000.0
    }
}
