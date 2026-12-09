"""Numerically stable, sum-reduced loss helpers.

All helpers compute in FP32 regardless of the autocast context, so huge
logits (e.g. magnitude 1e4, which overflows a naive fp16 softmax) stay
finite.  They return ``(loss_sum, item_count)`` pairs: the trainer
normalises by the *global* item count of the accumulation window, which
keeps a single full batch and N micro-batches exactly consistent even
when samples have wildly different lengths.

Sum reduction (never mean) is used so that empty / fully-masked targets
yield a finite zero contribution instead of ``0 / 0 = NaN``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def _fp32(t: torch.Tensor) -> torch.Tensor:
    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


def sum_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: Optional[int] = -100,
    weight: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, int]:
    """FP32 cross-entropy summed over every non-ignored position.

    Args:
        logits: ``(..., num_classes)``, any floating dtype.
        targets: ``(...)`` int64 class indices.
        ignore_index: target value excluded from both the sum and count;
            pass ``None`` when no position is masked (also avoids the
            device sync needed to count masked positions).
        weight: optional per-class weights (cast to FP32 like the logits).

    Returns:
        ``(loss_sum, count)`` where ``loss_sum`` is a scalar FP32 tensor
        and ``count`` the number of contributing positions (``0`` for an
        empty or fully-masked batch, in which case ``loss_sum == 0``).
    """
    if logits.numel() == 0 or targets.numel() == 0:
        zero = torch.zeros(
            (), dtype=torch.float32, device=logits.device,
            requires_grad=logits.requires_grad,
        )
        return zero, 0
    logits32 = _fp32(logits)
    w = _fp32(weight) if weight is not None else None
    flat_logits = logits32.reshape(-1, logits32.shape[-1])
    flat_targets = targets.reshape(-1)
    if ignore_index is None:
        loss_sum = F.cross_entropy(flat_logits, flat_targets,
                                   weight=w, reduction="sum")
        return loss_sum, flat_targets.numel()
    loss_sum = F.cross_entropy(
        flat_logits, flat_targets,
        weight=w, ignore_index=ignore_index, reduction="sum",
    )
    count = int((flat_targets != ignore_index).sum().item())
    if count == 0:
        # Fully masked: cross_entropy(sum) already returns 0, but make the
        # intent explicit and detach nothing -- gradient stays a true zero.
        loss_sum = loss_sum * 0.0
    return loss_sum, count


def mse_sum(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, int]:
    """FP32 half-MSE summed over all (optionally masked) elements.

    Returns ``(loss_sum, count)`` with the same empty-batch contract as
    :func:`sum_cross_entropy`.
    """
    preds32 = _fp32(predictions)
    targs32 = _fp32(targets)
    if preds32.numel() == 0:
        zero = torch.zeros(
            (), dtype=torch.float32, device=preds32.device,
            requires_grad=preds32.requires_grad,
        )
        return zero, 0
    sq = (preds32 - targs32) ** 2
    if mask is not None:
        mask = mask.to(dtype=torch.float32, device=sq.device)
        sq = sq * mask
        count = int(mask.sum().item())
    else:
        count = sq.numel()
    if count == 0:
        return sq.sum() * 0.0, 0
    return 0.5 * sq.sum(), count
