use distinct_summary::{
    FastSketch, PackedSketch, FAST_ENCODED_BYTES, HEADER_BYTES, REGISTER_COUNT,
};
use std::fmt::Write as _;
use std::time::Instant;

const MAX_RELATIVE_ERROR: f64 = 0.05;
const MIN_MERGE_SPEEDUP: f64 = 2.0;
const MAX_SUMMARY_BYTES: usize = 8192;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

struct Record {
    scenario: String,
    exact: u64,
    estimate: u64,
    shard_count: usize,
    merge_order: &'static str,
}

impl Record {
    fn rel_err(&self) -> f64 {
        if self.exact == 0 {
            return if self.estimate == 0 { 0.0 } else { 1.0 };
        }
        (self.estimate as f64 - self.exact as f64).abs() / self.exact as f64
    }

    fn to_json(&self) -> String {
        format!(
            "{{\"scenario\":\"{}\",\"exact\":{},\"estimate\":{},\"relative_error\":{:.6},\"shard_count\":{},\"merge_order\":\"{}\"}}",
            self.scenario,
            self.exact,
            self.estimate,
            self.rel_err(),
            self.shard_count,
            self.merge_order
        )
    }
}

struct Eval {
    records: Vec<Record>,
    invariance_checks: u32,
    invariance_failures: Vec<String>,
}

impl Eval {
    fn new() -> Self {
        Eval {
            records: Vec::new(),
            invariance_checks: 0,
            invariance_failures: Vec::new(),
        }
    }

    fn check_invariance(&mut self, label: &str, a: &FastSketch, b: &FastSketch) {
        self.invariance_checks += 1;
        if a.registers() != b.registers() {
            self.invariance_failures.push(label.to_string());
        }
    }

    fn run_sharded(
        &mut self,
        scenario: &str,
        shards: &[FastSketch],
        exact: u64,
        orders: &[(&'static str, Vec<usize>)],
    ) {
        let mut reference: Option<FastSketch> = None;
        for (order_name, order) in orders {
            let mut acc = FastSketch::new();
            for &i in order {
                acc.merge(&shards[i]);
            }
            if let Some(prev) = &reference {
                self.check_invariance(&format!("{scenario}/order={order_name}"), prev, &acc);
            } else {
                reference = Some(acc.clone());
            }
            self.records.push(Record {
                scenario: format!("{scenario}/order={order_name}"),
                exact,
                estimate: acc.estimate(),
                shard_count: shards.len(),
                merge_order: order_name,
            });
        }
        if let Some(acc) = &reference {
            let mut dup = acc.clone();
            let snapshot = acc.clone();
            dup.merge(&snapshot);
            self.check_invariance(&format!("{scenario}/self-merge"), acc, &dup);
        }
    }
}

fn merge_orders(k: usize, seed: u64) -> Vec<(&'static str, Vec<usize>)> {
    let forward: Vec<usize> = (0..k).collect();
    let reverse: Vec<usize> = (0..k).rev().collect();
    let mut random = forward.clone();
    let mut rng = Rng(seed);
    for i in (1..k).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        random.swap(i, j);
    }
    vec![
        ("forward", forward),
        ("reverse", reverse),
        ("random", random),
    ]
}

fn shard_elements(elements: &[u64], k: usize) -> Vec<FastSketch> {
    let mut shards: Vec<FastSketch> = (0..k).map(|_| FastSketch::new()).collect();
    for (i, &e) in elements.iter().enumerate() {
        shards[i % k].add_u64(e);
    }
    shards
}

fn run_integer_matrix(eval: &mut Eval) {
    let sizes = [
        0u64, 1, 2, 3, 7, 16, 31, 64, 128, 256, 1000, 4096, 10000, 25000, 60000, 120000,
    ];
    for &n in &sizes {
        let elements: Vec<u64> = (0..n).collect();
        let mut shard_counts = vec![1usize, 2, 8, 32];
        shard_counts.retain(|&k| k <= (n as usize).max(1));
        shard_counts.dedup();
        for k in shard_counts {
            let shards = shard_elements(&elements, k);
            let orders = merge_orders(k, 0xabcd + n + k as u64);
            eval.run_sharded(&format!("integer/n={n}/shards={k}"), &shards, n, &orders);
        }
    }
}

fn run_random_u64(eval: &mut Eval) {
    let mut rng = Rng(0x517c_c1b7_2722_0a95);
    let elements: Vec<u64> = (0..100_000).map(|_| rng.next()).collect();

    let shards = shard_elements(&elements, 16);
    eval.run_sharded(
        "random-u64/contiguous-16",
        &shards,
        100_000,
        &merge_orders(16, 1),
    );

    let shards = shard_elements(&elements, 7);
    eval.run_sharded(
        "random-u64/round-robin-7",
        &shards,
        100_000,
        &merge_orders(7, 2),
    );

    let mut assign_rng = Rng(99);
    let mut shards: Vec<FastSketch> = (0..13).map(|_| FastSketch::new()).collect();
    for &e in &elements {
        shards[assign_rng.below(13) as usize].add_u64(e);
    }
    eval.run_sharded(
        "random-u64/random-assign-13",
        &shards,
        100_000,
        &merge_orders(13, 3),
    );

    for &seed in &[0x517c_c1b7_2722_0a95u64, 1, 2, 0x1234_5678_9abc_def0] {
        let mut r = Rng(seed);
        let mut s = FastSketch::new();
        for _ in 0..100_000 {
            s.add_u64(r.next());
        }
        eval.records.push(Record {
            scenario: format!("random-u64/seed=0x{seed:016x}"),
            exact: 100_000,
            estimate: s.estimate(),
            shard_count: 1,
            merge_order: "direct",
        });
    }
}

fn run_strings(eval: &mut Eval) {
    let strings: Vec<String> = (0..50_000)
        .map(|i| format!("user-session-{i:08}"))
        .collect();
    for k in [1usize, 8, 32] {
        let mut shards: Vec<FastSketch> = (0..k).map(|_| FastSketch::new()).collect();
        for (i, s) in strings.iter().enumerate() {
            shards[i % k].add_bytes(s.as_bytes());
        }
        eval.run_sharded(
            &format!("string/n=50000/shards={k}"),
            &shards,
            50_000,
            &merge_orders(k, 10 + k as u64),
        );
    }
}

fn run_overlap(eval: &mut Eval) {
    let common: Vec<u64> = (0..1_000).collect();
    let mut shards: Vec<FastSketch> = (0..16).map(|_| FastSketch::new()).collect();
    for (i, shard) in shards.iter_mut().enumerate() {
        for &c in &common {
            shard.add_u64(c);
        }
        for j in 0..2_000u64 {
            shard.add_u64(1_000_000 + i as u64 * 2_000 + j);
        }
    }
    let exact = 1_000 + 16 * 2_000;
    eval.run_sharded(
        "overlap/common=1000/shards=16",
        &shards,
        exact,
        &merge_orders(16, 77),
    );
    let mut with_empty = shards.clone();
    with_empty.push(FastSketch::new());
    eval.run_sharded(
        "overlap/with-empty-shard",
        &with_empty,
        exact,
        &[("forward", (0..17).collect())],
    );
}

fn run_duplicate_storm(eval: &mut Eval) {
    let mut shard = FastSketch::new();
    for i in 0..20_000u64 {
        shard.add_u64(i);
    }
    let shards: Vec<FastSketch> = (0..16).map(|_| shard.clone()).collect();
    eval.run_sharded(
        "duplicate-storm/16-identical-shards",
        &shards,
        20_000,
        &[("random", merge_orders(16, 555)[2].1.clone())],
    );
}

struct BenchResult {
    shard_count: usize,
    merges_per_trial: usize,
    samples: usize,
    baseline_median_ns: u64,
    fast_median_ns: u64,
    registers_equivalent: bool,
}

fn median(mut v: Vec<u64>) -> u64 {
    v.sort_unstable();
    v[v.len() / 2]
}

fn run_benchmark() -> BenchResult {
    const SHARDS: usize = 256;
    const SAMPLES: usize = 61;

    let mut rng = Rng(0xdead_beef);
    let shard_data: Vec<Vec<u64>> = (0..SHARDS)
        .map(|_| (0..2_000).map(|_| rng.next()).collect())
        .collect();
    let fast_shards: Vec<FastSketch> = shard_data
        .iter()
        .map(|data| {
            let mut s = FastSketch::new();
            for &e in data {
                s.add_u64(e);
            }
            s
        })
        .collect();
    let packed_shards: Vec<PackedSketch> = shard_data
        .iter()
        .map(|data| {
            let mut s = PackedSketch::new();
            for &e in data {
                s.add_u64(e);
            }
            s
        })
        .collect();

    let mut baseline_times = Vec::with_capacity(SAMPLES);
    let mut fast_times = Vec::with_capacity(SAMPLES);
    let mut baseline_acc = PackedSketch::new();
    let mut fast_acc = FastSketch::new();

    for _ in 0..SAMPLES {
        let start = Instant::now();
        let mut acc = PackedSketch::new();
        for s in &packed_shards {
            acc.merge(s);
        }
        baseline_times.push(start.elapsed().as_nanos() as u64);
        baseline_acc = acc;

        let start = Instant::now();
        let mut acc = FastSketch::new();
        for s in &fast_shards {
            acc.merge(s);
        }
        fast_times.push(start.elapsed().as_nanos() as u64);
        fast_acc = acc;
    }

    BenchResult {
        shard_count: SHARDS,
        merges_per_trial: SHARDS,
        samples: SAMPLES,
        baseline_median_ns: median(baseline_times),
        fast_median_ns: median(fast_times),
        registers_equivalent: baseline_acc.to_registers() == *fast_acc.registers(),
    }
}

fn main() {
    let mut eval = Eval::new();
    run_integer_matrix(&mut eval);
    run_random_u64(&mut eval);
    run_strings(&mut eval);
    run_overlap(&mut eval);
    run_duplicate_storm(&mut eval);

    let bench = run_benchmark();

    let max_err = eval
        .records
        .iter()
        .map(Record::rel_err)
        .fold(0.0f64, f64::max);
    let worst = eval
        .records
        .iter()
        .find(|r| r.rel_err() >= max_err)
        .expect("records");

    let size_ok = FAST_ENCODED_BYTES <= MAX_SUMMARY_BYTES;
    let invariance_ok = eval.invariance_failures.is_empty();
    let error_ok = max_err <= MAX_RELATIVE_ERROR;
    let speedup = bench.baseline_median_ns as f64 / bench.fast_median_ns as f64;
    let speed_ok = speedup >= MIN_MERGE_SPEEDUP && bench.registers_equivalent;
    let pass = size_ok && invariance_ok && error_ok && speed_ok;

    let merges_per_sec_baseline =
        bench.merges_per_trial as f64 / (bench.baseline_median_ns as f64 / 1e9);
    let merges_per_sec_fast = bench.merges_per_trial as f64 / (bench.fast_median_ns as f64 / 1e9);

    let mut json = String::new();
    writeln!(json, "{{").unwrap();
    writeln!(
        json,
        "  \"generatedAtUnix\": {},",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
    )
    .unwrap();
    writeln!(json, "  \"requirements\": {{").unwrap();
    writeln!(json, "    \"maxRelativeError\": {MAX_RELATIVE_ERROR},").unwrap();
    writeln!(json, "    \"minimumMergeSpeedup\": {MIN_MERGE_SPEEDUP},").unwrap();
    writeln!(json, "    \"maxSummaryBytes\": {MAX_SUMMARY_BYTES}").unwrap();
    writeln!(json, "  }},").unwrap();
    writeln!(json, "  \"summarySize\": {{").unwrap();
    writeln!(json, "    \"headerBytes\": {HEADER_BYTES},").unwrap();
    writeln!(json, "    \"registerCount\": {REGISTER_COUNT},").unwrap();
    writeln!(json, "    \"encodedBytes\": {FAST_ENCODED_BYTES},").unwrap();
    writeln!(json, "    \"limitBytes\": {MAX_SUMMARY_BYTES},").unwrap();
    writeln!(json, "    \"passed\": {size_ok}").unwrap();
    writeln!(json, "  }},").unwrap();
    writeln!(json, "  \"invariance\": {{").unwrap();
    writeln!(json, "    \"checks\": {},", eval.invariance_checks).unwrap();
    writeln!(json, "    \"passed\": {invariance_ok},").unwrap();
    let failures = eval
        .invariance_failures
        .iter()
        .map(|f| format!("\"{f}\""))
        .collect::<Vec<_>>()
        .join(", ");
    writeln!(json, "    \"failures\": [{failures}]").unwrap();
    writeln!(json, "  }},").unwrap();
    writeln!(json, "  \"errorMatrix\": {{").unwrap();
    writeln!(json, "    \"caseCount\": {},", eval.records.len()).unwrap();
    writeln!(json, "    \"maxRelativeError\": {max_err:.6},").unwrap();
    writeln!(json, "    \"worstScenario\": \"{}\",", worst.scenario).unwrap();
    writeln!(json, "    \"worstExact\": {},", worst.exact).unwrap();
    writeln!(json, "    \"worstEstimate\": {},", worst.estimate).unwrap();
    writeln!(json, "    \"passed\": {error_ok},").unwrap();
    writeln!(json, "    \"records\": [").unwrap();
    for (i, r) in eval.records.iter().enumerate() {
        let comma = if i + 1 == eval.records.len() { "" } else { "," };
        writeln!(json, "      {}{}", r.to_json(), comma).unwrap();
    }
    writeln!(json, "    ]").unwrap();
    writeln!(json, "  }},").unwrap();
    writeln!(json, "  \"mergeBenchmark\": {{").unwrap();
    writeln!(json, "    \"shardCount\": {},", bench.shard_count).unwrap();
    writeln!(json, "    \"mergesPerTrial\": {},", bench.merges_per_trial).unwrap();
    writeln!(json, "    \"samples\": {},", bench.samples).unwrap();
    writeln!(
        json,
        "    \"baselineMedianNs\": {},",
        bench.baseline_median_ns
    )
    .unwrap();
    writeln!(json, "    \"fastMedianNs\": {},", bench.fast_median_ns).unwrap();
    writeln!(json, "    \"speedup\": {speedup:.3},").unwrap();
    writeln!(
        json,
        "    \"baselineMergesPerSecond\": {merges_per_sec_baseline:.1},"
    )
    .unwrap();
    writeln!(
        json,
        "    \"fastMergesPerSecond\": {merges_per_sec_fast:.1},"
    )
    .unwrap();
    writeln!(
        json,
        "    \"baselineGibPerSecond\": {:.3},",
        merges_per_sec_baseline * REGISTER_COUNT as f64 / (1u64 << 30) as f64
    )
    .unwrap();
    writeln!(
        json,
        "    \"fastGibPerSecond\": {:.3},",
        merges_per_sec_fast * REGISTER_COUNT as f64 / (1u64 << 30) as f64
    )
    .unwrap();
    writeln!(
        json,
        "    \"registerOutputsEquivalent\": {},",
        bench.registers_equivalent
    )
    .unwrap();
    writeln!(json, "    \"passed\": {speed_ok}").unwrap();
    writeln!(json, "  }},").unwrap();
    writeln!(json, "  \"pass\": {pass}").unwrap();
    writeln!(json, "}}").unwrap();

    std::fs::create_dir_all("artifacts").unwrap();
    std::fs::write("artifacts/acceptance.json", &json).unwrap();

    println!("summary size: {FAST_ENCODED_BYTES} bytes (limit {MAX_SUMMARY_BYTES})");
    println!(
        "invariance: {} checks, ok={invariance_ok}",
        eval.invariance_checks
    );
    println!("max relative error: {max_err:.4} (limit {MAX_RELATIVE_ERROR})");
    println!(
        "merge speedup: {speedup:.2}x (need >= {MIN_MERGE_SPEEDUP}x), equivalent={}",
        bench.registers_equivalent
    );
    println!("PASS: {pass}");
    if !pass {
        std::process::exit(1);
    }
}
