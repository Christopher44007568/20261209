"""Demonstrate crash recovery and verify the four acceptance criteria.

Run with:
    python examples/demo_recovery.py

The script trains an uninterrupted reference run, then repeats the same
run while simulating a crash halfway and resuming from the checkpoint.
It prints the evidence for every requirement:

1. model, optimizer, sampler and augmentation state are all restored;
2. random sequences before and after recovery match exactly;
3. checkpoint loading stays below five seconds;
4. the worst-case replay never exceeds 10% of one epoch.
"""

from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path

import torch

from resumable_training import TrainConfig, Trainer


def main() -> None:
    workdir = Path(tempfile.mkdtemp(prefix="recovery-demo-"))
    config = TrainConfig(
        num_samples=512,
        batch_size=32,
        max_steps=24,
        checkpoint_every_steps=1,
    )
    epoch_steps = config.num_samples // config.batch_size

    reference = Trainer(config, str(workdir / "reference"))
    reference.seed_all(config.seed)
    reference_losses = reference.train()

    crashed = Trainer(config, str(workdir / "run"))
    crashed.seed_all(config.seed)
    crashed.train(stop_after_step=11)

    resumed = Trainer(config, str(workdir / "run"))
    start = time.perf_counter()
    info = resumed.resume()
    resume_seconds = time.perf_counter() - start
    resumed_losses = resumed.train()

    max_weight_gap = max(
        (a - b).abs().max().item()
        for a, b in zip(reference.model.parameters(), resumed.model.parameters())
    )
    loss_gap = max(
        abs(a - b)
        for a, b in zip(
            reference_losses[info["global_step"]:], resumed_losses
        )
    )
    rng_match = torch.equal(
        reference.current_rng_state()["torch_cpu"],
        resumed.current_rng_state()["torch_cpu"],
    )
    replay_fraction = resumed.manager.worst_case_replay_fraction()

    print("=== recovery report ===")
    print(f"checkpoint step            : {info['global_step']}")
    print(f"optimizer momentum restored: "
          f"{bool(resumed.optimizer.state_dict()['state'])}")
    print(f"sampler state identical    : "
          f"{reference.sampler.state_dict() == resumed.sampler.state_dict()}")
    print(f"augmentation rng identical : "
          f"{torch.equal(reference.transform.state_dict()['generator'], resumed.transform.state_dict()['generator'])}")
    print(f"model max weight gap       : {max_weight_gap:.2e}")
    print(f"max post-resume loss gap   : {loss_gap:.2e}")
    print(f"random sequence identical  : {rng_match}")
    print(f"resume wall time (s)       : {resume_seconds:.4f} (< 5.0)")
    print(f"torch.load time (s)        : {info['load_seconds']:.4f}")
    print(f"steps per epoch            : {epoch_steps}")
    print(f"worst-case replay fraction : {replay_fraction:.4f} (<= 0.10)")

    assert max_weight_gap < 1e-6
    assert loss_gap < 1e-6
    assert rng_match
    assert resume_seconds < 5.0
    assert replay_fraction <= 0.10
    shutil.rmtree(workdir)
    print("all acceptance criteria satisfied")


if __name__ == "__main__":
    main()
