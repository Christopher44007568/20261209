#!/usr/bin/env python3
"""End-to-end demonstration of exact recomputation, cancellation and resume."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from actrecompute.checkpoint import load_checkpoint, save_checkpoint
from actrecompute.config import ModelConfig, TrainConfig
from actrecompute.errors import CancellationRequested
from actrecompute.planning import UNIFORM
from actrecompute.trainer import RecomputeTrainer


def main() -> int:
    model_config = ModelConfig(
        batch_size=64, width=24, layers=16, seed=20261209, dtype_bytes=4
    )
    config = TrainConfig(
        model=model_config, mode="selective", save_budget=4, learning_rate=1e-3
    )

    reference = RecomputeTrainer(config)
    reference_losses = [result.loss for result in reference.run(8)]

    with tempfile.TemporaryDirectory(prefix="actrecompute-demo-") as tmp:
        checkpoint_path = os.path.join(tmp, "trainer.json")
        interrupted = RecomputeTrainer(config)
        first_losses = [result.loss for result in interrupted.run(4)]
        save_checkpoint(interrupted, checkpoint_path, extra={"demo": "mid-run"})

        resumed = RecomputeTrainer(config)
        resumed, extra = load_checkpoint(checkpoint_path, resumed)
        resumed_losses = [result.loss for result in resumed.run(4)]

        resumed_all_losses = first_losses + resumed_losses
        trajectory_match = resumed_all_losses == reference_losses
        parameter_diff = max(
            abs(a - b)
            for left, right in zip(reference.model.layers, resumed.model.layers)
            for row_a, row_b in zip(left.weight, right.weight)
            for a, b in zip(row_a, row_b)
        )

        cancelling = RecomputeTrainer(
            TrainConfig(model=model_config, mode=UNIFORM, window=4)
        )

        def cancel_after_first_segment() -> bool:
            counters = cancelling.active_counters
            return (
                counters is not None
                and counters.segment_replays_completed >= 1
            )

        cancellation = None
        try:
            cancelling.train_step(cancel=cancel_after_first_segment)
        except CancellationRequested as exc:
            cancellation = exc.counters.summary()

    summary = {
        "reference_losses": reference_losses,
        "resumed_losses": resumed_all_losses,
        "trajectory_losses_match": trajectory_match,
        "max_parameter_abs_diff": parameter_diff,
        "checkpoint_extra": extra,
        "cancellation": cancellation,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not trajectory_match or parameter_diff != 0.0 or cancellation is None:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
