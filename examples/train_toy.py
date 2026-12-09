"""End-to-end toy training demo: shuffled shards -> merge -> contrastive steps.

Run with the project venv::

    .venv/bin/python examples/train_toy.py
"""

from __future__ import annotations

import torch

from mini_shard_clr import make_synthetic_shards, merge_shards
from mini_shard_clr.model import ContrastiveEmbedding, contrastive_optimizer_step


def main(steps: int = 12, seed: int = 23) -> None:
    torch.set_num_threads(4)
    data = make_synthetic_shards(
        rows=256, dim=64, negatives_per_row=8, shards=4,
        duplicate_every=3, seed=seed,
    )
    batch = merge_shards(data.shards)
    print(
        f"merged {batch.stats.records} records into {batch.num_rows} rows / "
        f"{batch.num_samples} samples; removed "
        f"{batch.stats.deduplicated_negatives} duplicate negative copies"
    )

    model = ContrastiveEmbedding(batch.num_samples, batch.dim)
    with torch.no_grad():
        model.weight.copy_(batch.embeddings)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    for step in range(steps):
        loss = contrastive_optimizer_step(
            model, batch, optimizer, temperature=0.07, chunk_size=16, chunked=True
        )
        print(f"step {step:02d} loss={loss:.6f}")


if __name__ == "__main__":
    main()
