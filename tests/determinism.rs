//! End-to-end determinism tests.

use randctl::augment::AugmentSpec;
use randctl::cache::PlanCache;
use randctl::dropout::DropoutSpec;
use randctl::schedule::{outcome_digest, PartitionMode, Plan, TaskOutcome};
use randctl::splitmix::SplitMix64;

fn plan(seed: u64) -> Plan {
    let mut p = Plan::new(seed, 12);
    p.epochs = 2;
    p.micro_batches = 3;
    p.batch_size = 10;
    p.feature_dim = 24;
    p.dropout = DropoutSpec::new(0.2);
    p.augment = AugmentSpec::default();
    p
}

fn shuffled_ranks(workers: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..workers).collect();
    let mut rng = SplitMix64::new(seed);
    for i in (1..workers).rev() {
        let j = rng.next_bounded((i + 1) as u32) as usize;
        order.swap(i, j);
    }
    order
}

fn reference(plan: &Plan) -> Vec<TaskOutcome> {
    plan.outcomes(1)
}

#[test]
fn worker_count_and_startup_order_are_invisible() {
    let plan = plan(0xC0FFEE);
    let reference = reference(&plan);
    let reference_digest = outcome_digest(&reference);

    for workers in [2, 3, 4, 5, 8, 16] {
        for mode in [PartitionMode::Strided, PartitionMode::Block] {
            for reverse_local in [false, true] {
                for trial in 0..4u64 {
                    let order = shuffled_ranks(workers, plan.run_seed ^ trial);
                    let got = plan.execute(workers, &order, mode, reverse_local);
                    assert_eq!(got.len(), reference.len());
                    assert_eq!(got, reference, "workers={workers} mode={mode:?}");
                    assert_eq!(outcome_digest(&got), reference_digest);
                }
            }
        }
    }
}

#[test]
fn repeated_runs_produce_identical_sequences() {
    let plan = plan(7);
    let expected = reference(&plan);
    let expected_digest = outcome_digest(&expected);
    for _ in 0..8 {
        let again = reference(&plan);
        assert_eq!(again, expected);
        assert_eq!(outcome_digest(&again), expected_digest);
    }
}

#[test]
fn dropout_and_augmentation_sequences_match_independently() {
    let plan = plan(99);
    let base = plan.execute(1, &[0], PartitionMode::Strided, false);
    let other = plan.execute(7, &shuffled_ranks(7, 3), PartitionMode::Block, true);

    let dropout_a: Vec<&Vec<u8>> = base.iter().map(|o| &o.dropout).collect();
    let dropout_b: Vec<&Vec<u8>> = other.iter().map(|o| &o.dropout).collect();
    assert_eq!(dropout_a, dropout_b);
    assert!(base.iter().all(|o| o.augment.brightness_ppm >= -100_000));
    assert!(base.iter().all(|o| o.augment.brightness_ppm <= 100_000));
    assert_eq!(
        base.iter().map(|o| o.augment).collect::<Vec<_>>(),
        other.iter().map(|o| o.augment).collect::<Vec<_>>()
    );
}

#[test]
fn cache_matches_stateless_computation() {
    let plan = plan(1234);
    let cache = PlanCache::build(&plan);
    let direct = reference(&plan);
    assert_eq!(cache.len(), direct.len());
    assert_eq!(cache.digest(), outcome_digest(&direct));
    for (i, expected) in direct.iter().enumerate() {
        assert_eq!(cache.get(i), expected);
    }
}

#[test]
fn different_run_seeds_change_the_sequence() {
    let a = plan(1);
    let b = plan(2);
    assert_ne!(
        outcome_digest(&a.outcomes(1)),
        outcome_digest(&b.outcomes(1))
    );
}

#[test]
fn dropout_rate_is_close_to_configured_probability() {
    let mut p = Plan::new(5, 1);
    p.batch_size = 20_000;
    p.micro_batches = 1;
    p.feature_dim = 8;
    p.dropout = DropoutSpec::new(0.25);
    let dropped: usize = p
        .outcomes(1)
        .iter()
        .map(|o| o.dropout.iter().filter(|&&b| b == 1).count())
        .sum();
    let total = 20_000 * 8;
    let rate = dropped as f64 / total as f64;
    assert!((rate - 0.25).abs() < 0.01, "rate={rate}");
}
