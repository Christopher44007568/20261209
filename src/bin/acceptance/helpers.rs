use neighbor_distance_summary::{count_rank_inversions, DeterministicRng, NeighborIndex};
use std::error::Error;

pub type BoxError = Box<dyn Error>;

pub fn generate_queries(
    count: usize,
    dimension: usize,
    seed: u64,
    low: f32,
    high: f32,
) -> Vec<Vec<f32>> {
    let mut rng = DeterministicRng::new(seed);
    (0..count)
        .map(|_| {
            (0..dimension)
                .map(|_| rng.uniform(low, high))
                .collect::<Vec<f32>>()
        })
        .collect()
}

pub fn choose_deleted_objects(count: usize, deleted_count: usize, seed: u64) -> Vec<u32> {
    let mut rng = DeterministicRng::new(seed);
    let mut chosen = std::collections::HashSet::with_capacity(deleted_count);
    while chosen.len() < deleted_count {
        chosen.insert((rng.next_u64() as usize) % count);
    }
    let mut deleted: Vec<u32> = chosen.into_iter().map(|id| id as u32).collect();
    deleted.sort_unstable();
    deleted
}

pub fn compare_top_k(
    index: &NeighborIndex,
    query: &[f32],
    k: usize,
) -> Result<ComparisonOutcome, BoxError> {
    let actual = index.query_top_k(query, k)?;
    let expected = index.brute_force_top_k(query, k)?;
    let expected_order: Vec<u32> = expected.iter().map(|hit| hit.id).collect();
    let inversions = count_rank_inversions(&actual, &expected_order);
    let pair_comparisons = actual.len().saturating_sub(1) * actual.len() / 2;

    let mut failures = Vec::new();
    if actual.len() != expected.len() {
        failures.push(format!(
            "result length mismatch: summary={}, oracle={}",
            actual.len(),
            expected.len()
        ));
    }
    for (position, (actual_hit, expected_hit)) in actual.iter().zip(expected.iter()).enumerate() {
        if actual_hit.id != expected_hit.id {
            failures.push(format!(
                "position {position}: summary id={}, oracle id={}",
                actual_hit.id, expected_hit.id
            ));
            break;
        }
        if (actual_hit.distance_squared - expected_hit.distance_squared).abs() > 1e-10 {
            failures.push(format!(
                "position {position}: distance mismatch {} vs {}",
                actual_hit.distance_squared, expected_hit.distance_squared
            ));
            break;
        }
    }
    if inversions != 0 {
        failures.push(format!("{inversions} ranking inversions"));
    }

    Ok(ComparisonOutcome {
        checks: actual.len(),
        pair_comparisons,
        inversions,
        failures,
    })
}

#[derive(Debug, Default)]
pub struct ComparisonOutcome {
    pub checks: usize,
    pub pair_comparisons: usize,
    pub inversions: usize,
    pub failures: Vec<String>,
}

pub fn integer_affine_order_check(
    count: usize,
    dimension: usize,
    k: usize,
    seed: u64,
) -> Result<usize, BoxError> {
    let mut rng = DeterministicRng::new(seed);
    let mut values = Vec::with_capacity(count * dimension);
    for _ in 0..count * dimension {
        values.push((rng.next_u64() as i32 % 65 - 32) as f32);
    }
    let store = neighbor_distance_summary::VectorTable::new(dimension, values)?;
    let base = NeighborIndex::build(store);

    let query: Vec<f32> = (0..dimension)
        .map(|_| (rng.next_u64() as i32 % 41 - 20) as f32)
        .collect();
    let base_hits = base.query_top_k(&query, k)?;
    let base_order: Vec<u32> = base_hits.iter().map(|hit| hit.id).collect();

    let scale = 3.0_f32;
    let translation: Vec<f32> = (0..dimension)
        .map(|coordinate| coordinate as f32 - 4.0)
        .collect();
    let transformed = base.affine_transformed(scale, &translation)?;
    let transformed_query: Vec<f32> = query
        .iter()
        .zip(&translation)
        .map(|(value, shift)| *value * scale + *shift)
        .collect();
    let transformed_hits = transformed.query_top_k(&transformed_query, k)?;
    Ok(count_rank_inversions(&transformed_hits, &base_order))
}
