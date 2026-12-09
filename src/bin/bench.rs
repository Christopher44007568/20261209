//! Throughput benchmark and acceptance gate.
//!
//! Baseline under test: [`ReseedBaseline`], which creates a fresh generator and
//! performs every draw for every item on every request. The optimized path
//! keeps the per-item outcomes in memory (extra state is allowed by the brief)
//! and serves canonical indices without recomputing.

use std::env;
use std::hint::black_box;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use randctl::augment::AugmentSpec;
use randctl::baseline::{PositionalBaseline, ReseedBaseline};
use randctl::cache::PlanCache;
use randctl::dropout::DropoutSpec;
use randctl::schedule::TaskOutcome;
use randctl::Plan;

fn main() -> ExitCode {
    let cfg = Config::from_args();
    println!("randctl throughput benchmark");
    println!(
        "items={} feature_dim={} passes={} reps={}",
        cfg.items, cfg.feature_dim, cfg.passes, cfg.reps
    );

    let mut plan = Plan::new(cfg.seed, cfg.items as u32);
    plan.batch_size = 1;
    plan.micro_batches = 1;
    plan.epochs = 1;
    plan.feature_dim = cfg.feature_dim;
    plan.dropout = DropoutSpec::new(0.1);
    plan.augment = AugmentSpec::default();
    let n = plan.item_count();

    let baseline = ReseedBaseline::new(&plan);
    let cache = PlanCache::build(&plan);
    let positional = PositionalBaseline::new(&plan);

    // Warm up allocators and instruction cache.
    let _ = black_box(baseline.outcomes(64));
    let _ = black_box(cache.get(0).dropout.len());

    let baseline_time = best_of(cfg.reps, || {
        let mut acc = 0u64;
        for _ in 0..cfg.passes {
            acc ^= baseline
                .outcomes(n)
                .iter()
                .map(checksum)
                .fold(0u64, |a, b| a ^ b);
        }
        acc
    });

    let cold_time = best_of(cfg.reps, || {
        let cache = PlanCache::build(&plan);
        black_box(cache.digest())
    });

    let warm_time = best_of(cfg.reps, || {
        let mut acc = 0u64;
        for _ in 0..cfg.passes {
            for i in 0..n {
                acc ^= checksum(cache.get(i));
            }
        }
        acc
    });

    // Positional replay is O(i) per lookup; keep it modest but representative.
    let pn = n.min(512);
    let positional_time = best_of(cfg.reps, || {
        let mut acc = 0u64;
        for i in 0..pn {
            acc ^= checksum(&positional.outcome_at(i));
        }
        acc
    });

    let base_rate = rate(n * cfg.passes, baseline_time);
    let cold_rate = rate(n, cold_time);
    let warm_rate = rate(n * cfg.passes, warm_time);
    let pos_rate = rate(pn, positional_time);

    println!();
    println!(" baseline_reseed  {:>12.0} items/s", base_rate);
    println!("randctl_cold      {:>12.0} items/s", cold_rate);
    println!("randctl_warm      {:>12.0} items/s", warm_rate);
    println!("baseline_position {:>12.0} items/s", pos_rate);
    println!();
    println!("cache payload     {:>12} bytes", cache.memory_bytes());
    println!(
        "speedup vs reseed baseline : {:.2}x (gate >= 1.50x)",
        warm_rate / base_rate
    );
    println!("speedup vs positional base : {:.2}x", warm_rate / pos_rate);
    println!("cold build vs reseed       : {:.2}x", cold_rate / base_rate);

    let ok = warm_rate >= base_rate * 1.5 && warm_rate >= pos_rate * 1.5;
    if ok {
        println!("\nPASS");
        ExitCode::SUCCESS
    } else {
        println!("\nFAIL: throughput requirement not met");
        ExitCode::FAILURE
    }
}

#[derive(Clone, Copy)]
struct Config {
    items: usize,
    feature_dim: u32,
    passes: usize,
    reps: usize,
    seed: u64,
}

impl Config {
    fn from_args() -> Self {
        let mut cfg = Self {
            items: 4096,
            feature_dim: 64,
            passes: 3,
            reps: 5,
            seed: 0x5EED_1234,
        };
        let args: Vec<String> = env::args().collect();
        let mut i = 1;
        while i < args.len() {
            match args[i].as_str() {
                "--items" | "-n" => {
                    cfg.items = parse_arg(&args, &mut i).max(1);
                }
                "--feature-dim" | "-d" => {
                    cfg.feature_dim = parse_arg(&args, &mut i).max(1) as u32;
                }
                "--passes" | "-p" => {
                    cfg.passes = parse_arg(&args, &mut i).max(1);
                }
                "--reps" | "-r" => {
                    cfg.reps = parse_arg(&args, &mut i).max(1);
                }
                "--seed" | "-s" => {
                    cfg.seed = parse_arg(&args, &mut i) as u64;
                }
                other => {
                    eprintln!("unknown argument: {other}");
                    std::process::exit(2);
                }
            }
            i += 1;
        }
        cfg
    }
}

fn parse_arg(args: &[String], i: &mut usize) -> usize {
    *i += 1;
    args.get(*i)
        .unwrap_or_else(|| {
            eprintln!("missing value for {}", args[*i - 1]);
            std::process::exit(2)
        })
        .parse()
        .unwrap_or_else(|_| {
            eprintln!("invalid number: {}", args[*i]);
            std::process::exit(2)
        })
}

fn best_of<F: FnMut() -> u64>(reps: usize, mut f: F) -> Duration {
    let mut best = Duration::MAX;
    for _ in 0..reps {
        let start = Instant::now();
        black_box(f());
        let elapsed = start.elapsed();
        if elapsed < best {
            best = elapsed;
        }
    }
    best
}

fn rate(items: usize, elapsed: Duration) -> f64 {
    if elapsed.as_secs_f64() <= 0.0 {
        return f64::INFINITY;
    }
    items as f64 / elapsed.as_secs_f64()
}

#[inline]
fn checksum(o: &TaskOutcome) -> u64 {
    let mut h = o.dropout.len() as u64;
    for &b in &o.dropout {
        h = h.wrapping_mul(31).wrapping_add(u64::from(b));
    }
    let a = o.augment;
    h ^= (a.flip_horizontal as u64) << 1
        | (a.flip_vertical as u64) << 2
        | (a.quarter_turns as u64) << 3;
    h ^= (a.crop_dx as u64).wrapping_mul(0x9E37_79B9)
        ^ (a.crop_dy as u64).wrapping_mul(0x85EB_CA6B)
        ^ (a.brightness_ppm as u64).wrapping_mul(0xC2B2_AE35)
        ^ a.noise_ppm as u64;
    h
}
