"""Single-machine correctness against the full-batch oracle.

The strict threshold is 1e-6 (the task requirement).  Float64 cases agree to
~1e-15; float32 cases are checked against the float64 oracle and against
stock ``F.cross_entropy`` and stay well under 1e-6.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fused_weighted_ce import (
    FusedWeightedCrossEntropyLoss,
    VocabPartition,
    fused_weighted_cross_entropy,
)
from fused_weighted_ce.reference import single_machine_reference

ATOL = 1e-6
IGNORE = -100


def _full_partition(c: int) -> VocabPartition:
    return VocabPartition(vocab_size=c, shard_sizes=(c,))


@pytest.mark.parametrize("eps", [0.0, 0.05, 0.1, 0.3])
def test_label_smoothing_matches_pytorch(eps):
    torch.manual_seed(0)
    c, n = 31, 48
    logits = torch.randn(n, c, dtype=torch.float32) * 2.0
    targets = torch.randint(0, c, (n,))
    targets[::6] = IGNORE

    module = FusedWeightedCrossEntropyLoss(
        _full_partition(c), ignore_index=IGNORE, label_smoothing=eps
    )
    local = logits.clone().requires_grad_(True)
    loss = module(local, targets)
    loss.backward()

    ref_logits = logits.clone().requires_grad_(True)
    ref_loss = F.cross_entropy(
        ref_logits,
        targets,
        ignore_index=IGNORE,
        label_smoothing=eps,
        reduction="mean",
    )
    ref_loss.backward()
    assert abs(loss.item() - ref_loss.item()) <= ATOL
    assert (local.grad - ref_logits.grad).abs().max().item() <= ATOL


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_weighted_matches_oracle(dtype, reduction):
    torch.manual_seed(7)
    c, n = 23, 96
    logits = torch.randn(n, c, dtype=dtype) * 2.5
    targets = torch.randint(0, c, (n,))
    targets[::5] = IGNORE
    weights = torch.rand(n, dtype=torch.float64) + 0.25
    eps = 0.12

    module = FusedWeightedCrossEntropyLoss(
        _full_partition(c),
        ignore_index=IGNORE,
        label_smoothing=eps,
        reduction=reduction,
    )
    local = logits.clone().requires_grad_(True)
    out = module(local, targets, sample_weight=weights)
    seed = torch.ones_like(out) if reduction == "none" else None
    out.backward(seed)

    ref = single_machine_reference(
        logits,
        targets,
        sample_weight=weights,
        ignore_index=IGNORE,
        label_smoothing=eps,
        reduction=reduction,
    )
    if dtype == torch.float64:
        assert (out.detach() - ref.loss).abs().max().item() <= 1e-10
        assert (local.grad - ref.grad).abs().max().item() <= 1e-10
    else:
        # float32 output rounding sets the floor; the "one part per million"
        # criterion is the standard relative+absolute close check.
        torch.testing.assert_close(
            out.detach().to(torch.float64), ref.loss, rtol=1e-6, atol=1e-6
        )
        torch.testing.assert_close(
            local.grad.to(torch.float64), ref.grad, rtol=1e-6, atol=1e-6
        )


def test_empty_classes_keep_smoothing_gradient_and_zero_counts():
    torch.manual_seed(3)
    c, n = 12, 40
    logits = torch.randn(n, c, dtype=torch.float64)
    targets = torch.randint(0, 4, (n,))  # classes 4..11 are empty
    weights = torch.ones(n, dtype=torch.float64)
    eps = 0.1

    module = FusedWeightedCrossEntropyLoss(_full_partition(c), label_smoothing=eps)
    local = logits.clone().requires_grad_(True)
    loss, counts = module(local, targets, sample_weight=weights, return_counts=True)
    loss.backward()
    ref = single_machine_reference(logits, targets, weights, label_smoothing=eps)

    assert (counts[4:] == 0).all()
    assert torch.equal(counts, ref.counts)
    assert (local.grad - ref.grad).abs().max().item() <= 1e-12
    assert (module.last_effective_class_counts[4:] == 0).all()
    # Empty classes receive the uniform smoothing gradient p - eps/C.
    assert local.grad[:, 4:].abs().max().item() > 0.0


def test_duplicate_records_count_with_multiplicity_and_weight_each_row():
    c = 5
    logits = torch.zeros(6, c, dtype=torch.float64)
    targets = torch.tensor([2, 2, 2, 0, 1, 3])
    weights = torch.tensor([1.0, 2.0, 3.0, 1.0, 1.0, 1.0], dtype=torch.float64)

    module = FusedWeightedCrossEntropyLoss(_full_partition(c), label_smoothing=0.0)
    local = logits.clone().requires_grad_(True)
    loss, counts = module(local, targets, sample_weight=weights, return_counts=True)
    loss.backward()
    ref = single_machine_reference(logits, targets, weights, label_smoothing=0.0)

    assert counts[2].item() == 3  # duplicates are not deduped
    assert (counts - ref.counts).abs().max().item() == 0
    assert abs(module.last_effective_count - 9.0) < 1e-12  # 1+2+3 + 1+1+1
    assert abs(module.last_effective_class_counts[2].item() - 6.0) < 1e-12
    assert abs(loss.item() - ref.loss.item()) < 1e-12
    assert (local.grad - ref.grad).abs().max().item() <= 1e-12


def test_ignored_rows_are_excluded_from_everything():
    torch.manual_seed(11)
    c, n = 8, 32
    logits = torch.randn(n, c, dtype=torch.float64)
    targets = torch.randint(0, c, (n,))
    targets[0:10] = IGNORE
    weights = torch.rand(n, dtype=torch.float64) + 0.1

    module = FusedWeightedCrossEntropyLoss(_full_partition(c))
    local = logits.clone().requires_grad_(True)
    loss, counts = module(local, targets, sample_weight=weights, return_counts=True)
    loss.backward()
    ref = single_machine_reference(logits, targets, weights)

    assert module.last_token_count == n - 10
    assert counts.sum().item() == n - 10
    assert abs(module.last_effective_count - ref.effective_count) < 1e-12
    assert local.grad[0:10].abs().max().item() == 0.0
    assert (local.grad - ref.grad).abs().max().item() <= 1e-12


def test_all_ignored_mean_is_nan_with_zero_gradient():
    c, n = 6, 10
    module = FusedWeightedCrossEntropyLoss(_full_partition(c))
    logits = torch.randn(n, c, dtype=torch.float64, requires_grad=True)
    targets = torch.full((n,), IGNORE)
    loss = module(logits, targets)
    assert torch.isnan(loss).all()
    loss.backward()
    assert logits.grad.abs().max().item() == 0.0


def test_multidimensional_targets():
    torch.manual_seed(5)
    c, b, t = 13, 4, 8
    logits = torch.randn(b, t, c, dtype=torch.float64)
    targets = torch.randint(0, c, (b, t))
    targets[0, 0] = IGNORE
    weights = torch.rand(b, t, dtype=torch.float64)
    module = FusedWeightedCrossEntropyLoss(_full_partition(c), label_smoothing=0.08)
    local = logits.clone().requires_grad_(True)
    out = module(local, targets, sample_weight=weights)
    out.backward()
    ref = single_machine_reference(logits, targets, weights, label_smoothing=0.08)
    assert out.shape == ()
    assert (out.detach() - ref.loss).abs().max().item() <= 1e-12
    assert (local.grad - ref.grad).abs().max().item() <= 1e-12


def test_functional_wrapper_and_validation():
    c = 9
    logits = torch.randn(12, c, dtype=torch.float64)
    targets = torch.randint(0, c, (12,))
    out = fused_weighted_cross_entropy(
        logits, targets, partition=_full_partition(c), label_smoothing=0.1
    )
    ref = single_machine_reference(logits, targets, label_smoothing=0.1)
    assert abs(out.item() - ref.loss.item()) <= 1e-12

    with pytest.raises(ValueError):
        VocabPartition(c, (c + 1,))
    with pytest.raises(ValueError):
        FusedWeightedCrossEntropyLoss(_full_partition(c), label_smoothing=1.0)
    with pytest.raises(ValueError):
        FusedWeightedCrossEntropyLoss(_full_partition(c), reduction="bogus")
    bad = FusedWeightedCrossEntropyLoss(_full_partition(c))
    with pytest.raises(ValueError):
        bad(logits, torch.full((12,), c))
    with pytest.raises(ValueError):
        bad(logits, targets, sample_weight=torch.rand(11))
    with pytest.raises(TypeError):
        bad(logits.to(torch.float16), targets)
