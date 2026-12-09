"""End-to-end example: gradient accumulation, truncation, empty batches,
checkpoint save / interrupt / resume.

Run:  python examples/train_toy.py
"""

from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mptrainer import (  # noqa: E402
    MixedPrecisionTrainer, load_checkpoint, save_checkpoint,
    sum_cross_entropy,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def make_data(device: str):
    gen = torch.Generator().manual_seed(0)
    batches = []
    lengths = [16, 3, 0, 42, 8, 27, 0, 33, 11, 5]  # includes empty batches
    for n in lengths:
        x = torch.randn(n, 32, generator=gen).to(device)
        y = torch.randint(0, 64, (n,), generator=gen).to(device)
        batches.append((x, y))
    return batches


def make_model(device: str) -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Linear(32, 128), nn.GELU(), nn.Linear(128, 64),
    ).to(device)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batches = make_data(device)

    model = make_model(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    trainer = MixedPrecisionTrainer(
        model, optimizer, accum_steps=4, autocast_enabled=(device == "cuda"),
    )

    ckpt_path = Path(tempfile.gettempdir()) / "mptrainer_toy.pt"

    # --- first epoch fragment: stop mid-window and checkpoint ----------
    for i, (x, y) in enumerate(batches[:5]):
        trainer.micro_batch(lambda: sum_cross_entropy(model(x), y, ignore_index=None))
    save_checkpoint(trainer, ckpt_path, extra={"next_batch": 5})
    print("checkpointed at micro-batch 5 (mid-window):",
          trainer.metrics["optimizer_steps"], "optimizer steps")

    # --- "restart": fresh objects, resume, finish the epoch ------------
    model2 = make_model(device)
    optimizer2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    trainer2 = MixedPrecisionTrainer(
        model2, optimizer2, accum_steps=4, autocast_enabled=(device == "cuda"),
    )
    extra = load_checkpoint(trainer2, ckpt_path)
    for x, y in batches[extra["next_batch"]:]:
        trainer2.micro_batch(lambda: sum_cross_entropy(model2(x), y, ignore_index=None))
    trainer2.flush()  # truncated final window: 10 % 4 = 2 micro-batches

    print("finished:", trainer2.metrics)
    assert trainer2.metrics["empty_micro_batches"] == 2
    assert trainer2.metrics["skipped_steps"] == 0
    assert all(torch.isfinite(p).all() for p in model2.parameters())
    print("OK: no NaN/Inf, no skipped steps, empties handled explicitly")


if __name__ == "__main__":
    main()
