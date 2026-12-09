use neighbor_distance_summary::{Hit, LatencyStats, NeighborIndex};
use std::hint::black_box;
use std::time::Instant;

pub struct BenchmarkResult {
    pub stats: LatencyStats,
    pub round_max_ms: Vec<f64>,
}

pub fn measure_queries(
    index: &NeighborIndex,
    queries: &[Vec<f32>],
    k: usize,
    rounds: usize,
    warmup: usize,
) -> Result<BenchmarkResult, Box<dyn std::error::Error>> {
    for query in queries.iter().take(warmup.min(queries.len())) {
        let hits: Vec<Hit> = index.query_top_k(query, k)?;
        black_box(hits);
    }

    let mut samples = Vec::with_capacity(queries.len() * rounds);
    let mut round_max_ms = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let mut round_max_ns = 0_u128;
        for query in queries {
            let started = Instant::now();
            let hits = index.query_top_k(query, k)?;
            let elapsed = started.elapsed().as_nanos();
            black_box(hits);
            samples.push(elapsed);
            round_max_ns = round_max_ns.max(elapsed);
        }
        round_max_ms.push(LatencyStats::as_millis(round_max_ns));
    }

    Ok(BenchmarkResult {
        stats: LatencyStats::from_samples(samples),
        round_max_ms,
    })
}
