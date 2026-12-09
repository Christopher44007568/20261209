"""Distributed correctness for cross-shard logits.

Every rank holds only its vocabulary slice.  Each rank recomputes the
single-machine full-vocabulary oracle locally and checks the loss, the
per-class gradient slice, the raw/weighted class counts and the effective
count against it at <= 1e-6.  The cases exercise empty shards, empty
classes, duplicate records, uneven boundaries, ignore rules, sample
weights and label smoothing together.
"""

from __future__ import annotations

import time

import torch

from conftest import destroy_process, init_process, run_distributed
from fused_weighted_ce import (
    FusedWeightedCrossEntropyLoss,
    UnfusedWeightedCrossEntropyLoss,
    VocabPartition,
)
from fused_weighted_ce.reference import single_machine_reference

ATOL = 1e-6
STRICT = 1e-9
IGNORE = -100


def _max_abs_diff(a, b) -> float:
    diff = (a - b).abs()
    return float(diff.max().item()) if diff.numel() > 0 else 0.0


def _check_case(
    rank,
    partition,
    full_logits,
    targets,
    weights,
    reduction,
    eps,
    tag,
    atol=ATOL,
    check_unfused=True,
):
    start, end = partition.shard_range(rank)
    dtype = full_logits.dtype
    local = full_logits[:, start:end].clone().requires_grad_(True)

    module = FusedWeightedCrossEntropyLoss(
        partition,
        ignore_index=IGNORE,
        label_smoothing=eps,
        reduction=reduction,
    )
    loss, counts = module(
        local, targets, sample_weight=weights, return_counts=True
    )
    seed = torch.ones_like(loss) if reduction == "none" else None
    loss.backward(seed)

    ref = single_machine_reference(
        full_logits,
        targets,
        sample_weight=weights,
        ignore_index=IGNORE,
        label_smoothing=eps,
        reduction=reduction,
    )

    ref_is_nan = bool(torch.isnan(ref.loss).any())
    if ref_is_nan:
        assert bool(torch.isnan(loss).all()), f"{tag}: expected nan loss on rank {rank}"
    else:
        diff = _max_abs_diff(loss.detach().to(torch.float64), ref.loss)
        assert diff <= atol, f"{tag}: loss diff {diff} on rank {rank}"

    grad_diff = _max_abs_diff(
        local.grad.to(torch.float64), ref.grad[:, start:end]
    )
    assert grad_diff <= atol, f"{tag}: grad diff {grad_diff} on rank {rank}"

    assert torch.equal(counts, ref.counts), f"{tag}: raw counts differ rank {rank}"
    eff_counts = module.last_effective_class_counts
    eff_diff = (eff_counts - ref.effective_class_counts).abs().max().item()
    assert eff_diff <= atol, f"{tag}: weighted counts diff {eff_diff} rank {rank}"
    assert module.last_token_count == ref.valid_count, f"{tag}: token count"
    assert abs(module.last_effective_count - ref.effective_count) <= atol, (
        f"{tag}: effective count {module.last_effective_count} vs "
        f"{ref.effective_count} rank {rank}"
    )

    if check_unfused:
        baseline = UnfusedWeightedCrossEntropyLoss(
            partition,
            ignore_index=IGNORE,
            label_smoothing=eps,
            reduction=reduction,
        )
        local_b = full_logits[:, start:end].clone().requires_grad_(True)
        out_b = baseline(local_b, targets, sample_weight=weights)
        seed_b = torch.ones_like(out_b) if reduction == "none" else None
        out_b.backward(seed_b)
        if not ref_is_nan:
            b_loss_diff = _max_abs_diff(
                out_b.detach().to(torch.float64), ref.loss
            )
            assert b_loss_diff <= atol, f"{tag}: unfused loss {b_loss_diff}"
        b_grad_diff = _max_abs_diff(
            local_b.grad.to(torch.float64), ref.grad[:, start:end]
        )
        assert b_grad_diff <= atol, f"{tag}: unfused grad {b_grad_diff} rank {rank}"


def _uneven_empty_shard_worker(rank, world_size, init_file, threads):
    init_process(rank, world_size, init_file, threads=threads)
    partition = VocabPartition(vocab_size=131, shard_sizes=(0, 1, 60, 70))
    assert partition.shard_range(0) == (0, 0)
    assert partition.shard_range(1) == (0, 1)
    assert partition.shard_range(2) == (1, 61)
    assert partition.shard_range(3) == (61, 131)

    gen = torch.Generator().manual_seed(1234)
    num_rows = 48
    full_logits = torch.randn(num_rows, 131, dtype=torch.float64, generator=gen) * 3.0

    random_targets = torch.randint(0, 131, (num_rows,), generator=gen)
    cases = {
        "random": random_targets,
        "duplicates": torch.tensor([5, 5, 70, 70, 70, 130] * 8),
        "boundaries": torch.tensor([0, 1, 60, 61, 120, 121, 130, 65] * 6),
    }
    ignored = random_targets.clone()
    ignore_mask = torch.rand(num_rows, generator=gen) < 0.35
    ignored[ignore_mask] = IGNORE
    cases["ignored"] = ignored
    cases["all_ignored"] = torch.full((num_rows,), IGNORE)

    weight_gen = torch.Generator().manual_seed(99)
    weights = torch.rand(num_rows, dtype=torch.float64, generator=weight_gen) + 0.2
    # Zero weights exercise the weighted denominator and rare-class handling.
    weights[::11] = 0.0

    # A slow shard must be waited on by the blocking collectives, never dropped.
    if rank == 0:
        time.sleep(0.5)

    for eps in (0.0, 0.1):
        for reduction in ("mean", "sum", "none"):
            for tag, targets in cases.items():
                case_weights = weights
                if tag == "all_ignored":
                    case_weights = weights
                _check_case(
                    rank,
                    partition,
                    full_logits,
                    targets,
                    case_weights,
                    reduction,
                    eps,
                    f"{tag}/eps{eps}/{reduction}",
                    atol=STRICT,
                    check_unfused=(tag == "random" and eps == 0.1 and reduction == "mean"),
                )

    # Float32 path against the float64 oracle at the required 1e-6 bound.
    f32_logits = full_logits.float()
    _check_case(
        rank,
        partition,
        f32_logits,
        cases["ignored"],
        weights.float(),
        "mean",
        0.1,
        "float32/ignored/mean",
        atol=ATOL,
        check_unfused=True,
    )
    destroy_process()


def _balanced_worker(rank, world_size, init_file, threads):
    init_process(rank, world_size, init_file, threads=threads)
    partition = VocabPartition.balanced(vocab_size=97, world_size=world_size)
    assert partition.shard_sizes == (33, 32, 32)
    assert partition.shard_range(2) == (65, 97)

    gen = torch.Generator().manual_seed(7)
    num_rows = 64
    full_logits = torch.randn(num_rows, 97, dtype=torch.float64, generator=gen) * 2.0
    targets = torch.randint(0, 97, (num_rows,), generator=gen)
    targets[::5] = IGNORE
    weights = torch.rand(num_rows, dtype=torch.float64, generator=gen) + 0.5

    _check_case(
        rank,
        partition,
        full_logits,
        targets,
        weights,
        "mean",
        0.05,
        "balanced-97",
        atol=STRICT,
        check_unfused=True,
    )

    # Rare classes: force most targets onto class 0 and a single record onto
    # the last class of the final shard; both gradients/counts must be exact.
    rare_targets = torch.zeros(num_rows, dtype=torch.long)
    rare_targets[0] = 96
    rare_weights = torch.ones(num_rows, dtype=torch.float64)
    rare_weights[0] = 5.0
    _check_case(
        rank,
        partition,
        full_logits,
        rare_targets,
        rare_weights,
        "sum",
        0.1,
        "rare-classes",
        atol=STRICT,
        check_unfused=False,
    )
    destroy_process()


def test_uneven_shards_with_empty_shard_and_full_feature_matrix():
    run_distributed(4, _uneven_empty_shard_worker, threads=1)


def test_balanced_partition_with_rare_classes():
    run_distributed(3, _balanced_worker, threads=1)


def test_partition_validation():
    partition = VocabPartition.balanced(vocab_size=10, world_size=4)
    assert partition.shard_sizes == (3, 3, 2, 2)
    assert partition.shard_range(2) == (6, 8)

    for bad_sizes in ((5, 4), (11,), (6, -1, 5), ()):
        try:
            VocabPartition(vocab_size=10, shard_sizes=bad_sizes)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted invalid shard sizes {bad_sizes}")


def test_single_process_fallback():
    """Without torch.distributed the module runs the full vocabulary locally."""
    partition = VocabPartition(vocab_size=17, shard_sizes=(17,))
    module = FusedWeightedCrossEntropyLoss(
        partition, ignore_index=IGNORE, label_smoothing=0.1
    )
    gen = torch.Generator().manual_seed(2)
    logits = torch.randn(9, 17, dtype=torch.float64, generator=gen)
    targets = torch.randint(0, 17, (9,), generator=gen)
    targets[0] = IGNORE
    weights = torch.rand(9, dtype=torch.float64, generator=gen) + 0.1

    local = logits.clone().requires_grad_(True)
    loss, counts = module(local, targets, sample_weight=weights, return_counts=True)
    loss.backward()
    ref = single_machine_reference(logits, targets, weights, label_smoothing=0.1)
    assert abs(loss.item() - ref.loss.item()) <= ATOL
    assert (local.grad - ref.grad).abs().max().item() <= ATOL
    assert torch.equal(counts, ref.counts)
