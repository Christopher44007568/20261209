use crate::error::{Result, SummaryError};

#[derive(Debug, Clone)]
pub struct VectorTable {
    dimension: u32,
    values: Vec<f32>,
}

impl VectorTable {
    pub fn new(dimension: usize, values: Vec<f32>) -> Result<Self> {
        if dimension == 0 {
            return Err(SummaryError::InvalidDimension(
                "dimension must be non-zero".into(),
            ));
        }
        if !values.len().is_multiple_of(dimension) {
            return Err(SummaryError::InvalidLength(format!(
                "{} values are not divisible by dimension {dimension}",
                values.len()
            )));
        }
        Ok(Self {
            dimension: dimension as u32,
            values,
        })
    }

    pub fn push(&mut self, vector: &[f32]) -> Result<u32> {
        if vector.len() != self.dimension as usize {
            return Err(SummaryError::InvalidLength(format!(
                "expected {} coordinates, got {}",
                self.dimension,
                vector.len()
            )));
        }
        let id = self.len();
        self.values.extend_from_slice(vector);
        Ok(id)
    }

    pub fn len(&self) -> u32 {
        (self.values.len() / self.dimension as usize) as u32
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn dimension(&self) -> usize {
        self.dimension as usize
    }

    pub fn raw_bytes(&self) -> usize {
        self.values.len() * std::mem::size_of::<f32>()
    }

    pub fn vector(&self, id: u32) -> Result<&[f32]> {
        let start = id as usize * self.dimension as usize;
        let end = start + self.dimension as usize;
        self.values
            .get(start..end)
            .ok_or(SummaryError::UnknownObject(id))
    }

    pub fn distance_squared(&self, id: u32, query: &[f32]) -> Result<f64> {
        let vector = self.vector(id)?;
        Ok(distance_squared(vector, query))
    }

    pub fn transform_affine(&mut self, scale: f32, translation: &[f32]) -> Result<()> {
        if translation.len() != self.dimension as usize {
            return Err(SummaryError::InvalidLength(format!(
                "translation has {} coordinates, expected {}",
                translation.len(),
                self.dimension
            )));
        }
        for row in self.values.chunks_exact_mut(self.dimension as usize) {
            for (coordinate, shift) in row.iter_mut().zip(translation) {
                *coordinate = *coordinate * scale + *shift;
            }
        }
        Ok(())
    }
}

pub fn distance_squared(vector: &[f32], query: &[f32]) -> f64 {
    debug_assert_eq!(vector.len(), query.len());
    let mut accumulated = 0.0_f64;
    for (left, right) in vector.iter().zip(query.iter()) {
        let delta = *left as f64 - *right as f64;
        accumulated += delta * delta;
    }
    accumulated
}

pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e3779b97f4a7c15,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    pub fn next_f32_unit(&mut self) -> f32 {
        (self.next_u64() >> 24) as f32 / (1_u64 << 40) as f32
    }

    pub fn uniform(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.next_f32_unit()
    }
}

pub fn generate_uniform_vectors(count: usize, dimension: usize, seed: u64) -> Vec<f32> {
    let mut rng = DeterministicRng::new(seed);
    let mut values = Vec::with_capacity(count * dimension);
    for _ in 0..count * dimension {
        values.push(rng.uniform(-1.0, 1.0));
    }
    values
}
