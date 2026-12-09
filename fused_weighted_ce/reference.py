"""Single-machine full-vocabulary reference semantics.

This is the oracle every distributed/sharded implementation is checked
against.  The label-smoothing convention is the one used by
``torch.nn.functional.cross_entropy(label_smoothing=eps)``: the smoothed
target distribution puts ``eps / C`` mass on *every* class and the true class
additionally receives ``1 - eps`` (so its mass is ``1 - eps + eps / C``).
The formula was verified against PyTorch itself to machine precision.

Per-sample weights multiply each row's cross-entropy.  For ``mean``
reduction the denominator is the sum of weights over non-ignored rows (the
*effective count*), never the raw row count.  Ignored rows contribute zero to
the loss, the gradient and every count.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SingleMachineResult:
    """Everything the sharded loss must agree with."""

    loss: torch.Tensor
    """Scalar loss for ``mean``/``sum``, per-row loss for ``none`` (float64)."""
    grad: torch.Tensor
    """Gradient w.r.t. the full-vocabulary logits (float64, same shape)."""
    per_row: torch.Tensor
    """Unweighted per-row smoothed cross-entropy, zero on ignored rows."""
    counts: torch.Tensor
    """Raw per-class record counts ``[C]`` (int64); duplicates count with multiplicity."""
    effective_class_counts: torch.Tensor
    """Weighted per-class effective counts ``[C]`` (float64)."""
    valid_count: int
    """Number of non-ignored records."""
    effective_count: float
    """Sum of sample weights over non-ignored records (mean denominator)."""


def smoothed_targets(
    targets: torch.Tensor,
    vocab_size: int,
    label_smoothing: float,
    ignore_index: int = -100,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Build the PyTorch-style smoothed target distribution ``[N, C]``."""
    eps = float(label_smoothing)
    if not 0.0 <= eps < 1.0:
        raise ValueError("label_smoothing must be in [0, 1)")
    flat = targets.reshape(-1).to(torch.long)
    num_rows = flat.numel()
    q = torch.full(
        (num_rows, vocab_size),
        eps / vocab_size,
        dtype=dtype,
        device=targets.device,
    )
    # Ignored labels are clamped only so scatter stays in range; their rows
    # are masked out of the loss afterwards.
    safe_targets = flat.clamp(min=0, max=vocab_size - 1)
    q.scatter_(
        1,
        safe_targets.unsqueeze(1),
        1.0 - eps + eps / vocab_size,
    )
    return q.reshape(*targets.shape, vocab_size)


def _normalise_weights(
    sample_weight: Optional[torch.Tensor],
    targets: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    num_rows = targets.numel()
    if sample_weight is None:
        return torch.ones(num_rows, dtype=torch.float64, device=device)
    weight = sample_weight.to(device=device, dtype=torch.float64).reshape(-1)
    if weight.numel() != num_rows:
        raise ValueError(
            f"sample_weight has {weight.numel()} elements but targets have {num_rows}"
        )
    if not torch.isfinite(weight).all():
        raise ValueError("sample_weight must contain finite values")
    if (weight < 0).any():
        raise ValueError("sample_weight must be non-negative")
    return weight


def single_machine_reference(
    full_logits: torch.Tensor,
    targets: torch.Tensor,
    sample_weight: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
) -> SingleMachineResult:
    """Compute the exact single-machine full-batch loss, gradient and counts.

    The logits are promoted to float64 for the oracle math so agreement at
    the ``1e-6`` level is not limited by reference rounding.
    """
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"unsupported reduction: {reduction!r}")
    vocab_size = full_logits.shape[-1]
    device = full_logits.device

    flat_targets = targets.reshape(-1).to(device=device, dtype=torch.long)
    weight = _normalise_weights(sample_weight, targets, device)
    valid = flat_targets != ignore_index
    valid_count = int(valid.sum().item())
    effective_count = float((weight * valid.to(torch.float64)).sum().item())

    counts = torch.bincount(
        flat_targets[valid], minlength=vocab_size
    ).to(torch.int64)
    effective_class_counts = torch.bincount(
        flat_targets[valid],
        weights=weight[valid],
        minlength=vocab_size,
    ).to(torch.float64)

    logits = full_logits.detach().to(torch.float64).clone().requires_grad_(True)
    log_probs = F.log_softmax(logits.reshape(-1, vocab_size), dim=-1)
    q = smoothed_targets(
        flat_targets, vocab_size, label_smoothing, ignore_index
    ).reshape(-1, vocab_size)

    per_row = -(q * log_probs).sum(dim=-1)
    per_row = torch.where(valid, per_row, torch.zeros_like(per_row))
    weighted_row = per_row * weight

    if reduction == "none":
        objective = weighted_row
        objective.backward(torch.ones_like(objective))
        loss = objective.detach().reshape(targets.shape)
        grad = logits.grad
    elif reduction == "sum":
        objective = weighted_row.sum()
        objective.backward()
        loss = objective.detach()
        grad = logits.grad
    else:
        if effective_count == 0.0:
            # Match F.cross_entropy on an all-ignored batch: nan loss and
            # zero gradient (the ignore mask kills every row).
            loss = torch.full((), float("nan"), dtype=torch.float64, device=device)
            grad = torch.zeros_like(logits)
        else:
            objective = weighted_row.sum() / effective_count
            objective.backward()
            loss = objective.detach()
            grad = logits.grad
    grad = grad.reshape(full_logits.shape)
    per_row = per_row.detach().reshape(targets.shape)
    return SingleMachineResult(
        loss=loss,
        grad=grad,
        per_row=per_row,
        counts=counts,
        effective_class_counts=effective_class_counts,
        valid_count=valid_count,
        effective_count=effective_count,
    )


def pytorch_cross_entropy_per_row(
    full_logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Stock PyTorch per-row CE with smoothing (used for dtype cross-checks)."""
    return F.cross_entropy(
        full_logits,
        targets.to(torch.long),
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
        reduction="none",
    )
