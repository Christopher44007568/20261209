//! Logical training plan and worker-partition simulation.
//!
//! The plan enumerates items in canonical order; a worker partition is only a
//! *view* over that order. Outcomes are collected back by canonical index, so
//! changing the number of workers or the startup order cannot change what a
//! logical item receives.

use crate::augment::{AugmentPlan, AugmentSpec};
use crate::dropout::{dropout_mask, DropoutSpec};
use crate::key::{StreamKey, TaskId};

/// How canonical item indices are handed to workers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartitionMode {
    /// Item `i` goes to worker `i % workers`.
    Strided,
    /// Canonical order is cut into `workers` contiguous, balanced blocks.
    Block,
}

/// Static description of one epoch schedule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plan {
    pub run_seed: u64,
    pub epochs: u32,
    pub steps_per_epoch: u32,
    pub micro_batches: u16,
    pub batch_size: u32,
    pub feature_dim: u32,
    pub dropout: DropoutSpec,
    pub augment: AugmentSpec,
}

impl Plan {
    pub fn new(run_seed: u64, steps_per_epoch: u32) -> Self {
        Self {
            run_seed,
            epochs: 1,
            steps_per_epoch: steps_per_epoch.max(1),
            micro_batches: 1,
            batch_size: 64,
            feature_dim: 128,
            dropout: DropoutSpec::default(),
            augment: AugmentSpec::default(),
        }
    }

    /// Number of logical stochastic items in the whole plan.
    pub fn item_count(&self) -> usize {
        let per_epoch = u64::from(self.steps_per_epoch)
            .saturating_mul(u64::from(self.micro_batches))
            .saturating_mul(u64::from(self.batch_size));
        let total = per_epoch.saturating_mul(u64::from(self.epochs.max(1)));
        usize::try_from(total).unwrap_or(usize::MAX)
    }

    /// Decode canonical index `index` into a `WorkItem`.
    ///
    /// Deterministic and allocation-free; any worker can request any index.
    pub fn item(&self, index: usize) -> WorkItem {
        assert!(index < self.item_count(), "index out of plan range");
        let bs = usize::try_from(self.batch_size.max(1)).unwrap();
        let micros = usize::from(self.micro_batches.max(1));
        let steps = usize::try_from(self.steps_per_epoch.max(1)).unwrap();

        let sample = (index % bs) as u32;
        let micro = ((index / bs) % micros) as u16;
        let step = ((index / (bs * micros)) % steps) as u32;
        let epoch = (index / (bs * micros * steps)) as u32;
        let key = StreamKey::new(self.run_seed, epoch, step, micro, sample, 0);

        WorkItem {
            index,
            task_id: TaskId::from_parts(epoch, step, micro, sample),
            key,
            feature_dim: self.feature_dim,
            dropout: self.dropout,
            augment: self.augment,
        }
    }

    /// Canonical indices assigned to `rank` under `mode`.
    pub fn assigned(&self, workers: usize, rank: usize, mode: PartitionMode) -> Vec<usize> {
        assert!(workers > 0 && rank < workers, "invalid worker/rank");
        let n = self.item_count();
        match mode {
            PartitionMode::Strided => (rank..n).step_by(workers).collect(),
            PartitionMode::Block => {
                let base = n / workers;
                let extra = n % workers;
                let start = rank * base + rank.min(extra);
                let len = base + usize::from(rank < extra);
                (start..start + len).collect()
            }
        }
    }

    /// Simulate `workers` workers starting in `startup_order` (a permutation of
    /// ranks) and, optionally, walking their local list backwards.
    ///
    /// The return value is always canonical: `result[i]` is the outcome of
    /// logical item `i`, no matter how execution was interleaved.
    pub fn execute(
        &self,
        workers: usize,
        startup_order: &[usize],
        mode: PartitionMode,
        reverse_local: bool,
    ) -> Vec<TaskOutcome> {
        assert_eq!(
            startup_order.len(),
            workers,
            "startup order must list every rank"
        );
        let n = self.item_count();
        let mut slots: Vec<Option<TaskOutcome>> = Vec::with_capacity(n);
        slots.resize(n, None);
        for &rank in startup_order {
            assert!(rank < workers, "startup order contains invalid rank");
            let mut local = self.assigned(workers, rank, mode);
            if reverse_local {
                local.reverse();
            }
            for index in local {
                slots[index] = Some(self.item(index).outcome());
            }
        }
        slots
            .into_iter()
            .map(|slot| slot.expect("every canonical index must be produced"))
            .collect()
    }

    /// Canonical execution with the trivial startup order.
    pub fn outcomes(&self, workers: usize) -> Vec<TaskOutcome> {
        let order: Vec<usize> = (0..workers).collect();
        self.execute(workers, &order, PartitionMode::Strided, false)
    }
}

/// One stochastic training item.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorkItem {
    pub index: usize,
    pub task_id: TaskId,
    pub key: StreamKey,
    pub feature_dim: u32,
    pub dropout: DropoutSpec,
    pub augment: AugmentSpec,
}

impl WorkItem {
    /// Compute the item's mask and augmentation plan from scratch.
    #[inline]
    pub fn outcome(&self) -> TaskOutcome {
        TaskOutcome {
            dropout: dropout_mask(self.key, self.feature_dim as usize, &self.dropout),
            augment: AugmentPlan::from_key(self.key, &self.augment),
        }
    }
}

/// Everything a worker needs to apply for one item.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TaskOutcome {
    /// `1` means the activation was dropped.
    pub dropout: Vec<u8>,
    pub augment: AugmentPlan,
}

/// FNV-1a over outcomes in canonical order. Two runs with the same digest got
/// byte-identical dropout masks and augmentation plans, in the same sequence.
pub fn outcome_digest(outcomes: &[TaskOutcome]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for item in outcomes {
        for &b in &item.dropout {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
        }
        let a = item.augment;
        for word in [
            u64::from(a.flip_horizontal),
            u64::from(a.flip_vertical),
            u64::from(a.quarter_turns),
            a.crop_dx as u64,
            a.crop_dy as u64,
            a.brightness_ppm as u64,
            a.contrast_ppm as u64,
            u64::from(a.noise_ppm),
        ] {
            h = (h ^ word).wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_plan() -> Plan {
        let mut p = Plan::new(99, 4);
        p.micro_batches = 2;
        p.batch_size = 8;
        p.feature_dim = 16;
        p
    }

    #[test]
    fn partitions_cover_everything_once() {
        let plan = tiny_plan();
        for workers in 1..=8 {
            let expected: Vec<usize> = (0..plan.item_count()).collect();
            for mode in [PartitionMode::Strided, PartitionMode::Block] {
                let mut all = Vec::new();
                for rank in 0..workers {
                    all.extend(plan.assigned(workers, rank, mode));
                }
                all.sort_unstable();
                assert_eq!(all, expected, "workers={workers} mode={mode:?}");
            }
        }
    }

    #[test]
    fn worker_count_and_startup_order_do_not_change_outcomes() {
        let plan = tiny_plan();
        let one = plan.outcomes(1);
        for workers in [2, 3, 5, 8] {
            for reverse in [false, true] {
                let mut order: Vec<usize> = (0..workers).collect();
                order.reverse();
                for mode in [PartitionMode::Strided, PartitionMode::Block] {
                    let got = plan.execute(workers, &order, mode, reverse);
                    assert_eq!(got, one, "workers={workers} mode={mode:?}");
                }
            }
        }
    }
}
