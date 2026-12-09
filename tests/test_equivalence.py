import pytest
import torch

from mini_shard_clr import (
    chunked_contrastive_loss,
    chunked_train_step,
    make_synthetic_shards,
    merge_shards,
    serial_contrastive_loss,
    serial_train_step,
)
from mini_shard_clr.loss import grad_relative_error


@pytest.mark.parametrize(
    "rows,dim,k,chunk,seed",
    [
        (32, 16, 6, 1, 1),
        (64, 32, 8, 4, 2),
        (48, 24, 10, 16, 3),
        (96, 48, 16, 8, 4),
    ],
)
def test_serial_and_chunked_match_within_tolerance(rows, dim, k, chunk, seed):
    torch.set_num_threads(2)
    data = make_synthetic_shards(
        rows=rows, dim=dim, negatives_per_row=k, shards=4,
        duplicate_every=3, seed=seed,
    )
    batch = merge_shards(data.shards)
    emb_ref = batch.embeddings.clone().requires_grad_(True)
    emb_fast = batch.embeddings.clone().requires_grad_(True)

    loss_ref = serial_contrastive_loss(batch, emb_ref, 0.07)
    loss_ref.backward()
    loss_fast = chunked_contrastive_loss(batch, emb_fast, 0.07, chunk)
    loss_fast.backward()

    loss_rel = abs(float(loss_ref.detach()) - float(loss_fast.detach())) / max(
        abs(float(loss_ref.detach())), 1e-12
    )
    grad_rel = grad_relative_error(emb_ref.grad, emb_fast.grad)
    assert loss_rel < 1e-5, f"loss rel {loss_rel}"
    assert grad_rel < 1e-5, f"grad rel {grad_rel}"


def test_float64_paths_are_near_exact():
    torch.set_num_threads(2)
    data = make_synthetic_shards(
        rows=40, dim=16, negatives_per_row=6, shards=3, seed=12, dtype=torch.float64
    )
    batch = merge_shards(data.shards)
    batch = batch.to(torch.device("cpu"), torch.float64)
    emb_ref = batch.embeddings.clone().requires_grad_(True)
    emb_fast = batch.embeddings.clone().requires_grad_(True)
    loss_ref = serial_contrastive_loss(batch, emb_ref, 0.07)
    loss_ref.backward()
    loss_fast = chunked_contrastive_loss(batch, emb_fast, 0.07, 5)
    loss_fast.backward()
    loss_rel = abs(float(loss_ref.detach()) - float(loss_fast.detach())) / abs(float(loss_ref.detach()))
    assert loss_rel < 1e-10
    assert grad_relative_error(emb_ref.grad, emb_fast.grad) < 1e-9


def test_memory_efficient_chunk_step_matches_serial_grads():
    torch.set_num_threads(2)
    data = make_synthetic_shards(rows=64, dim=24, negatives_per_row=8, shards=4, seed=8)
    batch = merge_shards(data.shards)
    emb_s = batch.embeddings.clone().requires_grad_(True)
    emb_c = batch.embeddings.clone().requires_grad_(True)
    loss_s = serial_train_step(batch, emb_s, 0.07)
    loss_c = chunked_train_step(batch, emb_c, 0.07, chunk_size=7)
    assert abs(loss_s - loss_c) / max(abs(loss_s), 1e-12) < 1e-5
    assert grad_relative_error(emb_s.grad, emb_c.grad) < 1e-5


def test_loss_is_invariant_to_row_permutation():
    torch.set_num_threads(2)
    data = make_synthetic_shards(rows=48, dim=16, negatives_per_row=6, shards=3, seed=19)
    batch = merge_shards(data.shards)
    emb_a = batch.embeddings.clone().requires_grad_(True)
    emb_b = batch.embeddings.clone().requires_grad_(True)
    loss_a = chunked_contrastive_loss(batch, emb_a, 0.07, 8)
    loss_a.backward()

    perm = torch.randperm(batch.num_rows, generator=torch.Generator().manual_seed(5))
    permuted = type(batch)(
        row_ids=[batch.row_ids[i] for i in perm.tolist()],
        sample_ids=batch.sample_ids,
        row_to_index=batch.row_to_index,
        sample_to_index=batch.sample_to_index,
        embeddings=batch.embeddings,
        weights=batch.weights,
        anchor_idx=batch.anchor_idx[perm],
        positive_idx=batch.positive_idx[perm],
        negative_idx=batch.negative_idx[perm],
        negative_mask=batch.negative_mask[perm],
        negative_counts=batch.negative_counts[perm],
        stats=batch.stats,
        shard_ids=batch.shard_ids,
    )
    loss_b = chunked_contrastive_loss(permuted, emb_b, 0.07, 8)
    loss_b.backward()
    rel = abs(float(loss_a.detach()) - float(loss_b.detach())) / abs(float(loss_a.detach()))
    assert rel < 1e-5
    assert grad_relative_error(emb_a.grad, emb_b.grad) < 1e-5


def test_temperature_changes_gradient_scale():
    data = make_synthetic_shards(rows=16, dim=8, negatives_per_row=4, shards=2, seed=2)
    batch = merge_shards(data.shards)
    emb_hot = batch.embeddings.clone().requires_grad_(True)
    emb_cold = batch.embeddings.clone().requires_grad_(True)
    serial_contrastive_loss(batch, emb_hot, temperature=0.05).backward()
    serial_contrastive_loss(batch, emb_cold, temperature=0.2).backward()
    assert float(emb_hot.grad.norm()) != pytest.approx(float(emb_cold.grad.norm()), rel=1e-3)
