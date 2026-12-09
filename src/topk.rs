#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub id: u32,
    pub distance_squared: f64,
}

impl Hit {
    pub fn new(id: u32, distance_squared: f64) -> Self {
        Self {
            id,
            distance_squared,
        }
    }

    fn precedes(&self, other: &Hit) -> bool {
        match self.distance_squared.total_cmp(&other.distance_squared) {
            std::cmp::Ordering::Less => true,
            std::cmp::Ordering::Greater => false,
            std::cmp::Ordering::Equal => self.id < other.id,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TopK {
    limit: usize,
    entries: Vec<Hit>,
}

impl TopK {
    pub fn new(limit: usize) -> Self {
        assert!(limit > 0, "top-k limit must be non-zero");
        Self {
            limit,
            entries: Vec::with_capacity(limit),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn is_full(&self) -> bool {
        self.entries.len() == self.limit
    }

    pub fn worst_distance_squared(&self) -> Option<f64> {
        self.entries.last().map(|hit| hit.distance_squared)
    }

    pub fn push(&mut self, id: u32, distance_squared: f64) {
        let candidate = Hit::new(id, distance_squared);
        if self.is_full() && !candidate.precedes(&self.entries[self.limit - 1]) {
            return;
        }

        let position = self
            .entries
            .partition_point(|entry| entry.precedes(&candidate));
        self.entries.insert(position, candidate);
        if self.entries.len() > self.limit {
            self.entries.truncate(self.limit);
        }
    }

    pub fn into_sorted(self) -> Vec<Hit> {
        self.entries
    }
}

pub fn sort_hits(mut hits: Vec<Hit>) -> Vec<Hit> {
    hits.sort_by(|left, right| {
        left.distance_squared
            .total_cmp(&right.distance_squared)
            .then_with(|| left.id.cmp(&right.id))
    });
    hits
}
