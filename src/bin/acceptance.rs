#[path = "acceptance/bench.rs"]
mod bench;
#[path = "acceptance/helpers.rs"]
mod helpers;
#[path = "acceptance/report.rs"]
mod report;

use bench::measure_queries;
use helpers::{
    choose_deleted_objects, compare_top_k, generate_queries, integer_affine_order_check,
};
use neighbor_distance_summary::{DistanceSummary, LatencyStats, NeighborIndex, VectorTable};
use report::AcceptanceReport;
use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy)]
struct Profile {
    name: &'static str,
    objects: usize,
    dimension: usize,
    audit_queries: usize,
    timing_queries: usize,
    timing_rounds: usize,
    top_k: usize,
    deleted_objects: usize,
}

impl Profile {
    fn quick() -> Self {
        Self {
            name: "quick",
            objects: 20_000,
            dimension: 32,
            audit_queries: 32,
            timing_queries: 300,
            timing_rounds: 2,
            top_k: 16,
            deleted_objects: 200,
        }
    }

    fn standard() -> Self {
        Self {
            name: "standard",
            objects: 120_000,
            dimension: 64,
            audit_queries: 64,
            timing_queries: 1_000,
            timing_rounds: 3,
            top_k: 16,
            deleted_objects: 1_200,
        }
    }

    fn large() -> Self {
        Self {
            name: "large",
            objects: 300_000,
            dimension: 64,
            audit_queries: 64,
            timing_queries: 2_000,
            timing_rounds: 3,
            top_k: 16,
            deleted_objects: 3_000,
        }
    }
}

fn parse_args() -> (Profile, PathBuf) {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let mut profile = Profile::standard();
    let mut output = PathBuf::from("artifacts/acceptance.json");
    let mut index = 0;

    while index < arguments.len() {
        match arguments[index].as_str() {
            "--quick" => profile = Profile::quick(),
            "--standard" => profile = Profile::standard(),
            "--large" => profile = Profile::large(),
            "--output" => {
                index += 1;
                if index < arguments.len() {
                    output = PathBuf::from(&arguments[index]);
                }
            }
            value if value.starts_with("--output=") => {
                output = PathBuf::from(value.trim_start_matches("--output="));
            }
            "--help" | "-h" => {
                println!("usage: acceptance [--quick|--standard|--large] [--output PATH]");
                std::process::exit(0);
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
        index += 1;
    }
    (profile, output)
}

fn main() {
    if let Err(error) = run() {
        eprintln!("acceptance failed: {error}");
        std::process::exit(1);
    }
}

fn add_comparison(report: &mut AcceptanceReport, outcome: helpers::ComparisonOutcome) {
    report.ranking_checks += outcome.checks;
    report.pair_comparisons += outcome.pair_comparisons;
    report.ranking_inversions += outcome.inversions;
    report.failures.extend(outcome.failures);
}

fn run() -> Result<(), Box<dyn Error>> {
    let (profile, output_path) = parse_args();
    println!(
        "Neighbor distance summary acceptance: profile={} objects={} dimension={} k={}",
        profile.name, profile.objects, profile.dimension, profile.top_k
    );

    let generated_at_unix = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let values = neighbor_distance_summary::generate_uniform_vectors(
        profile.objects,
        profile.dimension,
        0x5EED_0058,
    );
    let store = VectorTable::new(profile.dimension, values)?;
    let mut index = NeighborIndex::build(store);
    let audit_queries = generate_queries(
        profile.audit_queries,
        profile.dimension,
        0x51A_0058 + 1,
        -2.0,
        2.0,
    );

    let mut report = AcceptanceReport {
        generated_at_unix,
        profile: profile.name.to_owned(),
        objects: profile.objects,
        dimension: profile.dimension,
        audit_queries: profile.audit_queries,
        timing_queries: profile.timing_queries,
        timing_rounds: profile.timing_rounds,
        top_k: profile.top_k,
        ..AcceptanceReport::default()
    };

    for query in &audit_queries {
        let outcome = compare_top_k(&index, query, profile.top_k)?;
        add_comparison(&mut report, outcome);
    }

    let deleted = choose_deleted_objects(profile.objects, profile.deleted_objects, 0xDE1E_7E1E);
    for id in &deleted {
        if !index.delete(*id) {
            report
                .failures
                .push(format!("failed to delete object {id}"));
        }
    }
    report.deleted_objects = deleted.len();

    for query in &audit_queries {
        let outcome = compare_top_k(&index, query, profile.top_k)?;
        add_comparison(&mut report, outcome);
        let hits = index.query_top_k(query, profile.top_k)?;
        report.deleted_leakage += hits.iter().filter(|hit| deleted.contains(&hit.id)).count();
    }

    let summary_bytes = index.summary().encode()?;
    fs::create_dir_all("artifacts")?;
    fs::write("artifacts/neighbor-summary.bin", &summary_bytes)?;
    let decoded_summary = DistanceSummary::decode(&summary_bytes)?;
    let (store, _) = index.into_parts();
    let restored = NeighborIndex::from_parts(store, decoded_summary);
    report.persistence_ok = true;

    for query in &audit_queries {
        let outcome = compare_top_k(&restored, query, profile.top_k)?;
        add_comparison(&mut report, outcome);
    }

    let scale = 2.375_f32;
    let translation = generate_queries(1, profile.dimension, 0xAFF1_0058, -3.0, 3.0)
        .pop()
        .expect("translation generated");
    let transformed = restored.clone().affine_transformed(scale, &translation)?;
    let transformed_queries: Vec<Vec<f32>> = audit_queries
        .iter()
        .map(|query| {
            query
                .iter()
                .zip(&translation)
                .map(|(value, shift)| value * scale + shift)
                .collect()
        })
        .collect();
    for query in &transformed_queries {
        let outcome = compare_top_k(&transformed, query, profile.top_k)?;
        add_comparison(&mut report, outcome);
    }

    report.affine_order_inversions = integer_affine_order_check(512, 8, 16, 0x1AFF_0058)?;
    if report.affine_order_inversions != 0 {
        report.failures.push(format!(
            "integer affine order inversions: {}",
            report.affine_order_inversions
        ));
    }

    let timing_queries = generate_queries(
        profile.timing_queries,
        profile.dimension,
        0xBEEF_0058,
        -2.0,
        2.0,
    );
    let benchmark = measure_queries(
        &restored,
        &timing_queries,
        profile.top_k,
        profile.timing_rounds,
        64,
    )?;
    report.latency_samples = benchmark.stats.len();
    report.p50_ms = LatencyStats::as_millis(benchmark.stats.percentile_ns(50.0));
    report.p95_ms = LatencyStats::as_millis(benchmark.stats.percentile_ns(95.0));
    report.p99_ms = LatencyStats::as_millis(benchmark.stats.percentile_ns(99.0));
    report.max_ms = LatencyStats::as_millis(benchmark.stats.max_ns());
    report.slowest_five_percent_worst_ms =
        LatencyStats::as_millis(benchmark.stats.slowest_five_percent_worst_ns());
    report.slowest_five_percent_p95_ms = report.p95_ms;
    report.round_max_ms = benchmark.round_max_ms;

    report.summary_bytes = summary_bytes.len();
    report.original_vector_bytes = profile.objects * profile.dimension * std::mem::size_of::<f32>();
    report.summary_ratio = report.summary_bytes as f64 / report.original_vector_bytes as f64;

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(&output_path, report.to_json())?;

    println!(
        "correctness: checks={} pairs={} inversions={} affine_inversions={} deleted_leakage={} persistence={}",
        report.ranking_checks,
        report.pair_comparisons,
        report.ranking_inversions,
        report.affine_order_inversions,
        report.deleted_leakage,
        report.persistence_ok
    );
    println!(
        "summary: {} bytes / {} vector bytes = {:.4} (limit 0.30)",
        report.summary_bytes, report.original_vector_bytes, report.summary_ratio
    );
    println!(
        "latency: samples={} p50={:.3}ms p95(slowest5 boundary)={:.3}ms p99={:.3}ms max(diagnostic)={:.3}ms (p95 limit 20ms)",
        report.latency_samples,
        report.p50_ms,
        report.p95_ms,
        report.p99_ms,
        report.max_ms
    );
    println!("report: {}", output_path.display());

    if !report.requirements_passed() {
        eprintln!("acceptance gates failed:");
        for failure in &report.failures {
            eprintln!("  - {failure}");
        }
        std::process::exit(1);
    }
    println!("ACCEPTANCE PASSED");
    Ok(())
}
