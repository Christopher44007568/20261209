import torch

from mini_shard_clr import make_synthetic_shards, merge_shards
from mini_shard_clr.model import ContrastiveEmbedding, contrastive_optimizer_step


def test_chunked_training_reduces_loss():
    torch.set_num_threads(2)
    data = make_synthetic_shards(
        rows=64, dim=16, negatives_per_row=6, shards=3, duplicate_every=2, seed=9
    )
    batch = merge_shards(data.shards)
    model = ContrastiveEmbedding(batch.num_samples, batch.dim)
    with torch.no_grad():
        model.weight.copy_(batch.embeddings)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    losses = []
    for _ in range(10):
        losses.append(
            contrastive_optimizer_step(
                model, batch, optimizer, temperature=0.07, chunk_size=8, chunked=True
            )
        )
    assert losses[-1] < losses[0] * 0.25
    assert all(torch.isfinite(model.weight).all() for _ in [0])


def test_serial_training_step_also_runs():
    torch.set_num_threads(2)
    data = make_synthetic_shards(
        rows=24, dim=8, negatives_per_row=4, shards=2, seed=4
    )
    batch = merge_shards(data.shards)
    model = ContrastiveEmbedding(batch.num_samples, batch.dim, init_scale=0.05)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loss = contrastive_optimizer_step(
        model, batch, optimizer, temperature=0.1, chunked=False
    )
    assert isinstance(loss, float) and loss > 0
    assert model.weight.grad is None or torch.isfinite(model.weight.grad).all()
