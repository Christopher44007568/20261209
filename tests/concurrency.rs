//! Real-thread check: worker threads race freely, yet the merged canonical
//! sequence is identical to a single-worker run.

use std::thread;

use randctl::augment::AugmentSpec;
use randctl::dropout::DropoutSpec;
use randctl::schedule::{PartitionMode, Plan, TaskOutcome};

#[test]
fn concurrent_workers_merge_to_the_same_sequence() {
    let mut plan = Plan::new(0x1234_5678, 24);
    plan.micro_batches = 4;
    plan.batch_size = 16;
    plan.feature_dim = 40;
    plan.dropout = DropoutSpec::new(0.15);
    plan.augment = AugmentSpec::default();

    let reference = plan.outcomes(1);
    let n = plan.item_count();

    for workers in [2, 4, 8] {
        let handles: Vec<_> = (0..workers)
            .map(|rank| {
                thread::spawn(move || {
                    let mut local = Vec::new();
                    for index in plan.assigned(workers, rank, PartitionMode::Block) {
                        local.push((index, plan.item(index).outcome()));
                    }
                    local
                })
            })
            .collect();

        let mut slots: Vec<Option<TaskOutcome>> = Vec::with_capacity(n);
        slots.resize(n, None);
        for handle in handles {
            for (index, outcome) in handle.join().expect("worker thread panicked") {
                assert!(slots[index].is_none(), "index {index} produced twice");
                slots[index] = Some(outcome);
            }
        }
        let merged: Vec<TaskOutcome> = slots
            .into_iter()
            .map(|slot| slot.expect("missing canonical index"))
            .collect();
        assert_eq!(merged, reference, "workers={workers}");
    }
}
