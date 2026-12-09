//! End-to-end acceptance harness:
//! - merge-order and serialization invariants,
//! - zero false negatives on every inserted key,
//! - held-out false-positive rate below 1%,
//! - fixed bitmap memory and RSS reporting,
//! - optimized summary versus a fair textbook global Bloom baseline.

use mergeable_bloom::baseline::TextbookBloom;
use mergeable_bloom::{MergeableBloomSummary, DEFAULT_PROBES, DEFAULT_SEED};
use std::fs;
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const ABSENT_BASE: u64 = 1 << 63;
const MAX_VALIDATED_MEMORY_BYTES: usize = 128 * 1024 * 1024;
const REQUIRED_SPEEDUP: f64 = 3.0;
const MAX_FPR: f64 = 0.01;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound.max(1)
    }
}

#[derive(Clone)]
struct Options {
    profile: String,
    inserted: usize,
    absent_queries: usize,
    output: PathBuf,
}

impl Options {
    fn parse() -> Self {
        let mut profile = "standard".to_string();
        let mut inserted: Option<usize> = None;
        let mut absent_queries: Option<usize> = None;
        let mut output = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("artifacts")
            .join("acceptance.json");

        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--quick" => profile = "quick".to_string(),
                "--standard" => profile = "standard".to_string(),
                "--full" => profile = "full".to_string(),
                "--n" => {
                    inserted = Some(
                        args.next()
                            .expect("--n requires a value")
                            .parse()
                            .expect("--n must be an integer"),
                    );
                }
                "--queries" => {
                    absent_queries = Some(
                        args.next()
                            .expect("--queries requires a value")
                            .parse()
                            .expect("--queries must be an integer"),
                    );
                }
                "--output" => {
                    output = PathBuf::from(args.next().expect("--output requires a path"));
                }
                "-h" | "--help" => {
                    print!(
                        "usage: acceptance [--quick|--standard|--full] [--n N] [--queries Q] [--output PATH]\n\
                         quick:    500k inserted, 500k absent queries\n\
                         standard: 10m inserted, 10m absent queries (default)\n\
                         full:     100m inserted, 20m absent queries, 128 MiB bitmap\n"
                    );
                    std::process::exit(0);
                }
                other => {
                    eprintln!("unknown argument: {other}");
                    std::process::exit(2);
                }
            }
        }

        let (default_n, default_q) = match profile.as_str() {
            "quick" => (500_000usize, 500_000usize),
            "full" => (100_000_000usize, 20_000_000usize),
            _ => (10_000_000usize, 10_000_000usize),
        };

        Self {
            profile,
            inserted: inserted.unwrap_or(default_n),
            absent_queries: absent_queries.unwrap_or(default_q),
            output,
        }
    }
}

#[derive(Clone, Debug)]
struct BenchmarkResult {
    name: String,
    inserted: usize,
    present_queries: usize,
    absent_queries: usize,
    insert_seconds: f64,
    present_seconds: f64,
    absent_seconds: f64,
    false_negatives: u64,
    false_positives: u64,
    observed_fpr: f64,
    bitmap_bytes: usize,
    peak_rss_kib: u64,
}

impl BenchmarkResult {
    fn insert_ops_per_second(&self) -> f64 {
        self.inserted as f64 / self.insert_seconds.max(1e-9)
    }

    fn present_qps(&self) -> f64 {
        self.present_queries as f64 / self.present_seconds.max(1e-9)
    }

    fn absent_qps(&self) -> f64 {
        self.absent_queries as f64 / self.absent_seconds.max(1e-9)
    }

    fn query_ops_per_second(&self) -> f64 {
        let queries = self.present_queries + self.absent_queries;
        queries as f64 / (self.present_seconds + self.absent_seconds).max(1e-9)
    }

    fn mixed_ops_per_second(&self) -> f64 {
        let operations = self.inserted + self.present_queries + self.absent_queries;
        let seconds = self.insert_seconds + self.present_seconds + self.absent_seconds;
        operations as f64 / seconds.max(1e-9)
    }

    fn to_json(&self, indent: &str) -> String {
        format!(
            "{indent}{{\n\
{indent}  \"name\": \"{name}\",\n\
{indent}  \"inserted\": {inserted},\n\
{indent}  \"presentQueries\": {present_queries},\n\
{indent}  \"absentQueries\": {absent_queries},\n\
{indent}  \"insertSeconds\": {insert_seconds:.6},\n\
{indent}  \"presentSeconds\": {present_seconds:.6},\n\
{indent}  \"absentSeconds\": {absent_seconds:.6},\n\
{indent}  \"insertOpsPerSecond\": {insert_ops:.1},\n\
{indent}  \"presentQps\": {present_qps:.1},\n\
{indent}  \"absentQps\": {absent_qps:.1},\n\
{indent}  \"queryOpsPerSecond\": {query_ops:.1},\n\
{indent}  \"mixedOpsPerSecond\": {mixed_ops:.1},\n\
{indent}  \"falseNegatives\": {false_negatives},\n\
{indent}  \"falsePositives\": {false_positives},\n\
{indent}  \"observedFalsePositiveRate\": {fpr:.8},\n\
{indent}  \"bitmapBytes\": {bitmap_bytes},\n\
{indent}  \"peakRssKib\": {rss}\n\
{indent}}}",
            name = self.name,
            inserted = self.inserted,
            present_queries = self.present_queries,
            absent_queries = self.absent_queries,
            insert_seconds = self.insert_seconds,
            present_seconds = self.present_seconds,
            absent_seconds = self.absent_seconds,
            insert_ops = self.insert_ops_per_second(),
            present_qps = self.present_qps(),
            absent_qps = self.absent_qps(),
            query_ops = self.query_ops_per_second(),
            mixed_ops = self.mixed_ops_per_second(),
            false_negatives = self.false_negatives,
            false_positives = self.false_positives,
            fpr = self.observed_fpr,
            bitmap_bytes = self.bitmap_bytes,
            rss = self.peak_rss_kib,
        )
    }
}

struct CorrectnessOutcome {
    checks: u32,
    failures: Vec<String>,
    merged_keys_checked: u64,
}

#[repr(C)]
struct Timeval {
    seconds: i64,
    microseconds: i64,
}

#[repr(C)]
struct Rusage {
    utime: Timeval,
    stime: Timeval,
    max_rss: i64,
    _remaining: [i64; 13],
}

extern "C" {
    fn getrusage(who: i32, usage: *mut Rusage) -> i32;
}

fn peak_rss_kib() -> u64 {
    unsafe {
        let mut usage: Rusage = std::mem::zeroed();
        if getrusage(0, &mut usage) == 0 {
            usage.max_rss.max(0) as u64
        } else {
            0
        }
    }
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

fn json_escape(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
        .replace('\t', "\\t")
}

fn best_benchmark(runs: Vec<BenchmarkResult>) -> BenchmarkResult {
    runs.into_iter()
        .max_by(|left, right| {
            left.mixed_ops_per_second()
                .partial_cmp(&right.mixed_ops_per_second())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .expect("at least one benchmark run")
}

fn main() {
    let options = Options::parse();
    println!(
        "acceptance profile={} inserted={} absent_queries={}",
        options.profile, options.inserted, options.absent_queries
    );

    let correctness = run_correctness();
    let trials = if options.profile == "full" { 1 } else { 3 };
    let optimized_runs: Vec<BenchmarkResult> = (0..trials)
        .map(|_| run_optimized(options.inserted, options.absent_queries))
        .collect();
    let optimized = best_benchmark(optimized_runs);
    let baseline_runs: Vec<BenchmarkResult> = (0..trials)
        .map(|_| {
            run_baseline(
                options.inserted,
                options.absent_queries,
                optimized.bitmap_bytes,
            )
        })
        .collect();
    let baseline = best_benchmark(baseline_runs);

    let speedup_insert = optimized.insert_ops_per_second() / baseline.insert_ops_per_second();
    let speedup_query = optimized.query_ops_per_second() / baseline.query_ops_per_second();
    let speedup_mixed = optimized.mixed_ops_per_second() / baseline.mixed_ops_per_second();
    let fpr = optimized.false_positives as f64 / options.absent_queries.max(1) as f64;

    let requirements_passed = correctness.failures.is_empty()
        && correctness.checks > 0
        && optimized.false_negatives == 0
        && fpr < MAX_FPR
        && optimized.bitmap_bytes <= MAX_VALIDATED_MEMORY_BYTES
        && speedup_mixed >= REQUIRED_SPEEDUP;

    let report = Report {
        generated_at_unix: unix_seconds(),
        profile: options.profile.clone(),
        inserted: options.inserted,
        absent_queries: options.absent_queries,
        correctness_checks: correctness.checks,
        correctness_failures: correctness.failures.clone(),
        merged_keys_checked: correctness.merged_keys_checked,
        optimized_fpr: fpr,
        theoretical_fpr: optimized_theoretical_fpr(options.inserted),
        optimized: optimized.clone(),
        baseline: baseline.clone(),
        speedup_insert,
        speedup_query,
        speedup_mixed,
        requirements_passed,
    };

    let json = report.to_json();
    if let Some(parent) = options.output.parent() {
        fs::create_dir_all(parent).expect("create output directory");
    }
    fs::write(&options.output, json).expect("write acceptance JSON");

    println!(
        "correctness checks: {} failures: {}",
        correctness.checks,
        correctness.failures.len()
    );
    println!("zero false negatives: {}", optimized.false_negatives == 0);
    println!(
        "observed FPR: {:.6} ({}/{})",
        fpr, optimized.false_positives, options.absent_queries
    );
    println!(
        "bitmap: {} bytes; peak RSS {} KiB",
        optimized.bitmap_bytes, optimized.peak_rss_kib
    );
    println!(
        "throughput speedup vs textbook baseline: insert={:.2}x query={:.2}x mixed={:.2}x",
        speedup_insert, speedup_query, speedup_mixed
    );
    println!("report: {}", options.output.display());

    if !requirements_passed {
        eprintln!("acceptance requirements failed");
        for failure in &correctness.failures {
            eprintln!("  - {failure}");
        }
        std::process::exit(1);
    }
    println!("acceptance passed");
}

struct Report {
    generated_at_unix: u64,
    profile: String,
    inserted: usize,
    absent_queries: usize,
    correctness_checks: u32,
    correctness_failures: Vec<String>,
    merged_keys_checked: u64,
    optimized_fpr: f64,
    theoretical_fpr: f64,
    optimized: BenchmarkResult,
    baseline: BenchmarkResult,
    speedup_insert: f64,
    speedup_query: f64,
    speedup_mixed: f64,
    requirements_passed: bool,
}

impl Report {
    fn to_json(&self) -> String {
        let failures = self
            .correctness_failures
            .iter()
            .map(|failure| format!("    \"{}\"", json_escape(failure)))
            .collect::<Vec<_>>()
            .join(",\n");
        format!(
            "{{\n\
  \"generatedAtUnix\": {generated},\n\
  \"profile\": \"{profile}\",\n\
  \"requirements\": {{\"maxFalsePositiveRate\": {max_fpr}, \"minimumMixedSpeedup\": {speed_req}, \"maxValidatedBitmapBytes\": {mem_limit}}},\n\
  \"scale\": {{\"inserted\": {inserted}, \"absentQueries\": {absent}}},\n\
  \"correctness\": {{\"checks\": {checks}, \"mergedKeysChecked\": {keys_checked}, \"passed\": {correct_passed}, \"failures\": [\n{failures}\n  ]}},\n\
  \"falsePositiveRate\": {{\"observed\": {fpr:.8}, \"theoreticalConfigEstimate\": {theory:.8}, \"limit\": {max_fpr}}},\n\
  \"memory\": {{\"optimizedBitmapBytes\": {opt_bytes}, \"baselineBitmapBytes\": {base_bytes}, \"optimizedPeakRssKib\": {rss}, \"validatedLimitBytes\": {mem_limit}}},\n\
  \"speedup\": {{\"insert\": {si:.4}, \"query\": {sq:.4}, \"mixed\": {sm:.4}, \"requiredMixed\": {speed_req}}},\n\
  \"optimized\": {opt_json},\n\
  \"baseline\": {base_json},\n\
  \"requirementsPassed\": {passed}\n\
}}\n",
            generated = self.generated_at_unix,
            profile = json_escape(&self.profile),
            max_fpr = MAX_FPR,
            speed_req = REQUIRED_SPEEDUP,
            mem_limit = MAX_VALIDATED_MEMORY_BYTES,
            inserted = self.inserted,
            absent = self.absent_queries,
            checks = self.correctness_checks,
            keys_checked = self.merged_keys_checked,
            correct_passed = self.correctness_failures.is_empty(),
            failures = if failures.is_empty() { String::new() } else { format!("\n{failures}\n  ") },
            fpr = self.optimized_fpr,
            theory = self.theoretical_fpr,
            opt_bytes = self.optimized.bitmap_bytes,
            base_bytes = self.baseline.bitmap_bytes,
            rss = self.optimized.peak_rss_kib,
            si = self.speedup_insert,
            sq = self.speedup_query,
            sm = self.speedup_mixed,
            opt_json = self.optimized.to_json("  "),
            base_json = self.baseline.to_json("  "),
            passed = self.requirements_passed,
        )
    }
}

fn check(outcome: &mut CorrectnessOutcome, condition: bool, label: &str) {
    outcome.checks += 1;
    if !condition {
        outcome.failures.push(label.to_string());
    }
}

fn merge_orders(shard_count: usize, seed: u64) -> Vec<Vec<usize>> {
    let forward: Vec<usize> = (0..shard_count).collect();
    let reverse: Vec<usize> = (0..shard_count).rev().collect();
    let mut random = forward.clone();
    let mut rng = Rng(seed);
    for index in (1..shard_count).rev() {
        let other = rng.below(index as u64 + 1) as usize;
        random.swap(index, other);
    }
    vec![forward, reverse, random]
}

fn build_direct(keys: &[u64], capacity: usize) -> MergeableBloomSummary {
    let mut summary = MergeableBloomSummary::with_capacity(capacity).expect("capacity");
    for key in keys {
        summary.insert_u64(*key);
    }
    summary
}

fn build_round_robin_shards(
    keys: &[u64],
    shard_count: usize,
    capacity: usize,
) -> Vec<MergeableBloomSummary> {
    let mut shards = (0..shard_count)
        .map(|_| MergeableBloomSummary::with_capacity(capacity).expect("capacity"))
        .collect::<Vec<_>>();
    for (index, key) in keys.iter().enumerate() {
        shards[index % shard_count].insert_u64(*key);
    }
    shards
}

fn run_correctness() -> CorrectnessOutcome {
    let mut outcome = CorrectnessOutcome {
        checks: 0,
        failures: Vec::new(),
        merged_keys_checked: 0,
    };

    let sizes = [0usize, 1, 2, 7, 64, 1_000, 50_000];
    for &item_count in &sizes {
        let keys: Vec<u64> = (0..item_count as u64).collect();
        let direct = build_direct(&keys, item_count.max(1));
        let shard_counts = [1usize, 2, 4, 8]
            .into_iter()
            .filter(|count| *count <= item_count.max(1))
            .collect::<Vec<_>>();

        for shard_count in shard_counts {
            let shards = build_round_robin_shards(&keys, shard_count, item_count.max(1));
            let orders = merge_orders(
                shard_count,
                0x5235_0052_0000_0000 ^ ((item_count as u64) << 8) ^ shard_count as u64,
            );
            let mut reference_encoding: Option<Vec<u8>> = None;

            for order in &orders {
                let mut merged = shards[order[0]].clone();
                for &shard_index in &order[1..] {
                    let result = merged.merge(&shards[shard_index]);
                    check(
                        &mut outcome,
                        result.is_ok(),
                        &format!("merge failed n={item_count} k={shard_count} order={order:?}"),
                    );
                }

                let encoded = merged.encode();
                if let Some(reference) = &reference_encoding {
                    check(
                        &mut outcome,
                        encoded == *reference,
                        &format!(
                            "merge order changed bitmap n={item_count} k={shard_count} order={order:?}"
                        ),
                    );
                } else {
                    reference_encoding = Some(encoded.clone());
                    check(
                        &mut outcome,
                        encoded == direct.encode(),
                        &format!(
                            "sharded merge differs from direct n={item_count} k={shard_count}"
                        ),
                    );
                }

                for key in &keys {
                    outcome.merged_keys_checked += 1;
                    if !merged.contains_u64(*key) {
                        outcome.failures.push(format!(
                            "false negative n={item_count} k={shard_count} key={key}"
                        ));
                    }
                }
            }

            let merged_many = MergeableBloomSummary::merge_many(&shards);
            check(
                &mut outcome,
                merged_many.is_ok(),
                &format!("merge_many failed n={item_count} k={shard_count}"),
            );
            if let Ok(merged) = merged_many {
                let encoded = merged.encode();
                if let Some(reference) = &reference_encoding {
                    check(
                        &mut outcome,
                        encoded == *reference,
                        &format!("merge_many differs n={item_count} k={shard_count}"),
                    );
                }
                let decoded = MergeableBloomSummary::decode(&encoded);
                check(
                    &mut outcome,
                    decoded
                        .as_ref()
                        .is_ok_and(|decoded| decoded.encode() == encoded),
                    &format!("encode/decode roundtrip failed n={item_count} k={shard_count}"),
                );
            }
        }
    }

    let identical_shard = {
        let mut summary = MergeableBloomSummary::new(10_000);
        for common in 0..1_000u64 {
            summary.insert_u64(common);
        }
        for local in 0..2_000u64 {
            summary.insert_u64(10_000 + local);
        }
        summary
    };
    let identical_shards: Vec<_> = (0..16).map(|_| identical_shard.clone()).collect();
    let identical_merged = MergeableBloomSummary::merge_many(&identical_shards).unwrap();
    check(
        &mut outcome,
        identical_merged.encode() == identical_shard.encode(),
        "16 identical shards must merge idempotently",
    );
    for key in (0..1_000u64).chain(10_000..12_000) {
        outcome.merged_keys_checked += 1;
        check(
            &mut outcome,
            identical_merged.contains_u64(key),
            &format!("overlapping-shard false negative key={key}"),
        );
    }

    let strings: Vec<String> = (0..20_000)
        .map(|index| format!("user-session-{index:08}"))
        .collect();
    let mut string_shards = vec![MergeableBloomSummary::with_capacity(strings.len()).unwrap(); 4];
    for (index, value) in strings.iter().enumerate() {
        string_shards[index % 4].insert(value.as_bytes());
    }
    let mut direct_string_summary = MergeableBloomSummary::with_capacity(strings.len()).unwrap();
    for value in &strings {
        direct_string_summary.insert(value.as_bytes());
    }
    let merged_strings = MergeableBloomSummary::merge_many(&string_shards).unwrap();
    check(
        &mut outcome,
        merged_strings.encode() == direct_string_summary.encode(),
        "string-key sharded merge must equal direct insertion",
    );
    for value in &strings {
        outcome.merged_keys_checked += 1;
        check(
            &mut outcome,
            merged_strings.contains(value.as_bytes()),
            &format!("string false negative: {value}"),
        );
    }

    let seed_config =
        mergeable_bloom::SummaryConfig::for_capacity(1_000, DEFAULT_PROBES, DEFAULT_SEED ^ 1)
            .unwrap();
    let other_seed = MergeableBloomSummary::with_config(seed_config, 1_000).unwrap();
    let mut base = MergeableBloomSummary::new(1_000);
    check(
        &mut outcome,
        base.merge(&other_seed).is_err(),
        "different seed summaries must be rejected by merge",
    );
    check(
        &mut outcome,
        base.encode() == MergeableBloomSummary::new(1_000).encode(),
        "failed merge must not mutate destination",
    );

    outcome
}

fn run_optimized(inserted: usize, absent_queries: usize) -> BenchmarkResult {
    let mut summary = MergeableBloomSummary::with_capacity(inserted).expect("benchmark capacity");
    let bitmap_bytes = summary.bitmap_bytes();
    const CHUNK: usize = 8_192;
    const PREFETCH_DISTANCE: usize = 64;
    let mut keys = Vec::with_capacity(CHUNK);

    let start = Instant::now();
    for chunk_start in (0..inserted).step_by(CHUNK) {
        let chunk_end = (chunk_start + CHUNK).min(inserted);
        keys.clear();
        keys.extend(chunk_start as u64..chunk_end as u64);
        summary.insert_u64_batch_prefetched(&keys, PREFETCH_DISTANCE);
    }
    let insert_seconds = start.elapsed().as_secs_f64();

    let mut false_negatives = 0u64;
    let start = Instant::now();
    for chunk_start in (0..inserted).step_by(CHUNK) {
        let chunk_end = (chunk_start + CHUNK).min(inserted);
        keys.clear();
        keys.extend(chunk_start as u64..chunk_end as u64);
        let hits = summary.count_u64_batch_prefetched(&keys, PREFETCH_DISTANCE);
        false_negatives += keys.len() as u64 - hits;
    }
    let present_seconds = start.elapsed().as_secs_f64();

    let mut false_positives = 0u64;
    let start = Instant::now();
    for chunk_start in (0..absent_queries).step_by(CHUNK) {
        let chunk_end = (chunk_start + CHUNK).min(absent_queries);
        keys.clear();
        keys.extend(
            (chunk_start as u64..chunk_end as u64).map(|index| ABSENT_BASE.wrapping_add(index)),
        );
        false_positives += summary.count_u64_batch_prefetched(&keys, PREFETCH_DISTANCE);
    }
    let absent_seconds = start.elapsed().as_secs_f64();
    let observed_fpr = false_positives as f64 / absent_queries.max(1) as f64;

    BenchmarkResult {
        name: "blocked-mergeable-bloom-batch-prefetch".to_string(),
        inserted,
        present_queries: inserted,
        absent_queries,
        insert_seconds,
        present_seconds,
        absent_seconds,
        false_negatives,
        false_positives,
        observed_fpr,
        bitmap_bytes,
        peak_rss_kib: peak_rss_kib(),
    }
}

fn run_baseline(inserted: usize, absent_queries: usize, memory_bytes: usize) -> BenchmarkResult {
    let mut baseline =
        TextbookBloom::with_bit_count(memory_bytes * 8, DEFAULT_PROBES, DEFAULT_SEED);

    let start = Instant::now();
    for key in 0..inserted as u64 {
        baseline.insert_u64(key);
    }
    let insert_seconds = start.elapsed().as_secs_f64();

    let mut false_negatives = 0u64;
    let start = Instant::now();
    for key in 0..inserted as u64 {
        if !baseline.contains_u64(key) {
            false_negatives += 1;
        }
    }
    let present_seconds = start.elapsed().as_secs_f64();

    let mut false_positives = 0u64;
    let start = Instant::now();
    for index in 0..absent_queries as u64 {
        let key = ABSENT_BASE.wrapping_add(index);
        if baseline.contains_u64(key) {
            false_positives += 1;
        }
    }
    let absent_seconds = start.elapsed().as_secs_f64();
    let observed_fpr = false_positives as f64 / absent_queries.max(1) as f64;

    BenchmarkResult {
        name: "textbook-global-bloom-baseline".to_string(),
        inserted,
        present_queries: inserted,
        absent_queries,
        insert_seconds,
        present_seconds,
        absent_seconds,
        false_negatives,
        false_positives,
        observed_fpr,
        bitmap_bytes: baseline.bitmap_bytes(),
        peak_rss_kib: peak_rss_kib(),
    }
}

fn optimized_theoretical_fpr(inserted: usize) -> f64 {
    MergeableBloomSummary::with_capacity(inserted)
        .map(|summary| summary.estimated_false_positive_rate())
        .unwrap_or(f64::NAN)
}
