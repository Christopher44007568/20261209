"""Distributed correctness tests for the vocab-parallel cross-entropy.

Every rank recomputes the single-machine full-vocabulary reference locally
and checks loss, per-class gradient and class counts item-by-item (<= 1e-5).
"""

from __future__ import annotations

import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

from conftest import init_process, run_distributed
from vocab_parallel_ce import VocabParallelCrossEntropyLoss, VocabPartition

ATOL = 1e-5
IGNORE_INDEX = -100


def _reference(full_logits, targets, reduction):
    """Single-machine full-vocab baseline: loss, d(loss)/d(logits), counts.

    Computed in float64 so the reference itself is not the limiting factor
    for the 1e-5 alignment budget.
    """
    logits = full_logits.double().requires_grad_(True)
    loss = F.cross_entropy(
        logits, targets, ignore_index=IGNORE_INDEX, reduction=reduction
    )
    seed = torch.ones_like(loss) if reduction == "none" else None
    loss.backward(seed)
    counts = torch.bincount(
        targets.reshape(-1)[targets.reshape(-1) != IGNORE_INDEX],
        minlength=full_logits.shape[-1],
    )
    return loss.detach(), logits.grad, counts


def _check_case(module, full_logits, targets, reduction, tag):
    rank = module.rank
    start, end = module.shard_start, module.shard_end
    local = full_logits[:, start:end].clone().requires_grad_(True)

    loss, counts = module(local, targets, return_counts=True)
    seed = torch.ones_like(loss) if reduction == "none" else None
    loss.backward(seed)

    ref_loss, ref_grad, ref_counts = _reference(full_logits, targets, reduction)

    if torch.isnan(ref_loss).any():
        assert torch.isnan(loss).all(), f"{tag}: expected nan loss on rank {rank}"
    else:
        diff = (loss - ref_loss).abs().max().item()
        assert diff <= ATOL, f"{tag}: loss diff {diff} on rank {rank}"
    grad_slice = local.grad - ref_grad[:, start:end]
    grad_diff = grad_slice.abs().max().item() if grad_slice.numel() else 0.0
    assert grad_diff <= ATOL, f"{tag}: grad diff {grad_diff} on rank {rank}"
    assert torch.equal(counts, ref_counts), f"{tag}: class counts differ on rank {rank}"
    if reduction == "mean" and not torch.isnan(ref_loss).any():
        # Parity with the standard float32 single-machine baseline as well.
        ref32 = F.cross_entropy(
            full_logits, targets, ignore_index=IGNORE_INDEX, reduction="mean"
        )
        assert abs(loss.item() - ref32.item()) <= ATOL, (
            f"{tag}: float32 baseline diff on rank {rank}"
        )
    expected_tokens = int((targets != IGNORE_INDEX).sum().item())
    assert module.last_token_count == expected_tokens, (
        f"{tag}: normalisation denominator wrong on rank {rank}"
    )


def _uneven_empty_shard_worker(rank, world_size, init_file):
    """Uneven shards (1 vs 60 vs 70 classes) plus a zero-width empty shard."""
    init_process(rank, world_size, init_file)
    partition = VocabPartition(vocab_size=131, shard_sizes=(0, 1, 60, 70))
    assert partition.shard_range(0) == (0, 0)  # empty shard owns no classes

    gen = torch.Generator().manual_seed(1234)
    num_rows = 48
    full_logits = torch.randn(num_rows, 131, generator=gen) * 3.0

    cases = {
        "random": torch.randint(0, 131, (num_rows,), generator=gen),
        "duplicates": torch.tensor([5, 5, 70, 70, 70, 130] * 8),
        "boundaries": torch.tensor([0, 1, 60, 61, 120, 121, 130, 65] * 6),
    }
    ignored = cases["random"].clone()
    ignored[torch.rand(num_rows, generator=gen) < 0.35] = IGNORE_INDEX
    cases["ignored"] = ignored
    cases["all_ignored"] = torch.full((num_rows,), IGNORE_INDEX)

    # A slow shard must simply be waited on, never dropped.
    if rank == 0:
        time.sleep(1.0)

    for reduction in ("mean", "sum", "none"):
        module = VocabParallelCrossEntropyLoss(
            partition, ignore_index=IGNORE_INDEX, reduction=reduction
        )
        for tag, targets in cases.items():
            if tag == "all_ignored" and reduction != "mean":
                continue
            _check_case(module, full_logits, targets, reduction, f"{tag}/{reduction}")

    dist.barrier()
    dist.destroy_process_group()


def _balanced_worker(rank, world_size, init_file):
    """Balanced partition with a non-divisible vocabulary size."""
    init_process(rank, world_size, init_file)
    partition = VocabPartition.balanced(vocab_size=97, world_size=world_size)

    gen = torch.Generator().manual_seed(7)
    num_rows = 64
    full_logits = torch.randn(num_rows, 97, generator=gen) * 2.0
    targets = torch.randint(0, 97, (num_rows,), generator=gen)
    targets[::5] = IGNORE_INDEX

    module = VocabParallelCrossEntropyLoss(partition, ignore_index=IGNORE_INDEX)
    _check_case(module, full_logits, targets, "mean", "balanced")

    dist.barrier()
    dist.destroy_process_group()


def test_uneven_shards_with_empty_shard():
    run_distributed(4, _uneven_empty_shard_worker)


def test_balanced_partition():
    run_distributed(3, _balanced_worker)


def test_partition_validation():
    partition = VocabPartition.balanced(vocab_size=10, world_size=4)
    assert partition.shard_sizes == (3, 3, 2, 2)
    assert partition.shard_range(2) == (6, 8)

    for bad_sizes in ((5, 4), (11,), (6, -1, 5)):
        try:
            VocabPartition(vocab_size=10, shard_sizes=bad_sizes)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted invalid shard sizes {bad_sizes}")


def test_single_process_fallback():
    """Without torch.distributed the module degrades to plain cross-entropy."""
    partition = VocabPartition(vocab_size=17, shard_sizes=(17,))
    module = VocabParallelCrossEntropyLoss(partition, ignore_index=IGNORE_INDEX)
    logits = torch.randn(9, 17).requires_grad_(True)
    targets = torch.randint(0, 17, (9,))
    targets[0] = IGNORE_INDEX
    loss, counts = module(logits, targets, return_counts=True)
    loss.backward()
    ref_loss, ref_grad, ref_counts = _reference(logits.detach(), targets, "mean")
    assert abs(loss.item() - ref_loss.item()) <= ATOL
    assert (logits.grad - ref_grad).abs().max().item() <= ATOL
    assert torch.equal(counts, ref_counts)
