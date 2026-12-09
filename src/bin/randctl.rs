//! Small end-to-end demo / consistency checker.
//!
//! Example:
//!   cargo run --release --bin randctl -- --check --workers 8 --seed 42
//!
//! `--check` executes the same plan with 1, 2, 3, 4 and 8 workers, in both
//! forward and reverse startup order and both partition modes, and verifies
//! that every canonical dropout mask and augmentation plan is byte-identical.

use std::env;
use std::process::ExitCode;

use randctl::augment::AugmentSpec;
use randctl::dropout::DropoutSpec;
use randctl::schedule::{outcome_digest, PartitionMode};
use randctl::splitmix::SplitMix64;
use randctl::Plan;

fn main() -> ExitCode {
    let cfg = Config::from_args();
    let mut plan = Plan::new(cfg.seed, cfg.steps);
    plan.epochs = cfg.epochs;
    plan.micro_batches = cfg.micro;
    plan.batch_size = cfg.batch;
    plan.feature_dim = cfg.feature_dim;
    plan.dropout = DropoutSpec::new(0.1);
    plan.augment = AugmentSpec::default();

    let reference = plan.outcomes(1);
    let reference_digest = outcome_digest(&reference);

    if cfg.check {
        let mut all_ok = true;
        for &workers in &[1usize, 2, 3, 4, 8] {
            for mode in [PartitionMode::Strided, PartitionMode::Block] {
                for reverse_start in [false, true] {
                    let order = startup_order(workers, cfg.seed, reverse_start);
                    let got = plan.execute(workers, &order, mode, cfg.reverse_local);
                    let digest = outcome_digest(&got);
                    if digest != reference_digest {
                        all_ok = false;
                        println!(
                            "MISMATCH workers={workers} mode={mode:?} reverse_start={reverse_start}"
                        );
                    }
                }
            }
        }
        println!(
            "consistent={all_ok} workers=1,2,3,4,8 modes=strided,block digest=0x{reference_digest:016x}"
        );
        return if all_ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }

    let order = startup_order(cfg.workers, cfg.seed, cfg.reverse_start);
    let outcomes = plan.execute(cfg.workers, &order, cfg.mode, cfg.reverse_local);
    let digest = outcome_digest(&outcomes);
    println!(
        "items={} workers={} mode={:?} digest=0x{digest:016x}",
        plan.item_count(),
        cfg.workers,
        cfg.mode
    );
    if digest == reference_digest {
        println!("matches single-worker reference: yes");
        ExitCode::SUCCESS
    } else {
        println!("matches single-worker reference: NO");
        ExitCode::FAILURE
    }
}

fn startup_order(workers: usize, seed: u64, reverse: bool) -> Vec<usize> {
    let mut order: Vec<usize> = (0..workers).collect();
    let mut rng = SplitMix64::new(seed ^ 0xA5A5_5A5A_DEAD_BEEF);
    for i in (1..workers).rev() {
        let j = rng.next_bounded((i + 1) as u32) as usize;
        order.swap(i, j);
    }
    if reverse {
        order.reverse();
    }
    order
}

struct Config {
    seed: u64,
    workers: usize,
    epochs: u32,
    steps: u32,
    micro: u16,
    batch: u32,
    feature_dim: u32,
    mode: PartitionMode,
    reverse_local: bool,
    reverse_start: bool,
    check: bool,
}

impl Config {
    fn from_args() -> Self {
        let mut cfg = Self {
            seed: 42,
            workers: 4,
            epochs: 1,
            steps: 8,
            micro: 2,
            batch: 8,
            feature_dim: 32,
            mode: PartitionMode::Strided,
            reverse_local: false,
            reverse_start: false,
            check: false,
        };
        let args: Vec<String> = env::args().collect();
        let mut i = 1;
        while i < args.len() {
            match args[i].as_str() {
                "--check" => cfg.check = true,
                "--seed" => cfg.seed = value(&args, &mut i) as u64,
                "--workers" => cfg.workers = value(&args, &mut i).max(1),
                "--epochs" => cfg.epochs = value(&args, &mut i).max(1) as u32,
                "--steps" => cfg.steps = value(&args, &mut i).max(1) as u32,
                "--micro" => cfg.micro = value(&args, &mut i).max(1) as u16,
                "--batch" => cfg.batch = value(&args, &mut i).max(1) as u32,
                "--feature-dim" => cfg.feature_dim = value(&args, &mut i).max(1) as u32,
                "--mode" => {
                    cfg.mode = match args.get(i + 1).map(String::as_str) {
                        Some("block") => PartitionMode::Block,
                        Some("strided") | None => PartitionMode::Strided,
                        Some(other) => {
                            eprintln!("invalid mode {other}; expected strided or block");
                            std::process::exit(2);
                        }
                    };
                    i += 1;
                }
                "--reverse-local" => cfg.reverse_local = true,
                "--reverse-start" => cfg.reverse_start = true,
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

fn value(args: &[String], i: &mut usize) -> usize {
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
