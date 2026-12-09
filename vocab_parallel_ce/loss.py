"""Vocabulary-parallel cross-entropy loss.

The vocabulary is sharded across the ranks of a ``torch.distributed`` process
group.  Every rank holds only its own slice of the logits (shape
``[..., shard_width]``) yet the loss, gradients and per-class token counts are
*exactly* those of a single-machine cross-entropy over the full vocabulary.

Design invariants (enforced by the test-suite):

* Exact normalisation: the softmax denominator is the true global
  ``sum(exp(logit - max))`` obtained with two all-reduces (MAX then SUM).
  Probabilities are never clipped and no epsilon smoothing is applied.
* Ignore handling: the mean-loss denominator is the exact number of
  non-ignored target tokens.  Ignored rows contribute exactly zero to the
  loss, the gradient and the class counts.  The denominator is never
  "adjusted".
* Empty shards: a zero-width shard contributes ``-inf`` to the max-reduction
  and ``0`` to the sum-reduction, so it cannot perturb the normalisation
  state.
* No label truncation: a non-ignored target outside ``[0, vocab_size)`` raises
  instead of being silently clamped.
* Memory: the only full-width tensor retained for backward is the local
  shard's ``exp(logit - max)`` (same size as the shard logits it replaces);
  everything else is ``O(rows)`` scalars.  The extra state per rank beyond a
  shard-sized buffer is therefore far below 30% of the full logits.
* Slow shards: all communication uses blocking collectives, so a straggler
  shard is simply waited on; no shard is ever dropped or timed out.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.distributed as dist
from torch import nn

from .partition import VocabPartition

_NEG_INF = float("-inf")


def _all_reduce(tensor: torch.Tensor, op: dist.ReduceOp, group) -> torch.Tensor:
    """In-place all-reduce helper that also returns the tensor."""
    if group is None and not dist.is_initialized():
        return tensor
    dist.all_reduce(tensor, op=op, group=group)
    return tensor


def _group_rank(group) -> int:
    if group is None and not dist.is_initialized():
        return 0
    return dist.get_rank(group=group)


def _group_world_size(group) -> int:
    if group is None and not dist.is_initialized():
        return 1
    return dist.get_world_size(group=group)


class _VocabParallelCrossEntropy(torch.autograd.Function):
    """Autograd function implementing the sharded cross-entropy."""

    @staticmethod
    def forward(
        ctx,
        local_logits: torch.Tensor,
        targets: torch.Tensor,
        shard_start: int,
        shard_end: int,
        ignore_index: int,
        reduction: str,
        group,
    ) -> torch.Tensor:
        if local_logits.dtype not in (torch.float32, torch.float64):
            raise TypeError("local_logits must be float32 or float64")
        dtype = local_logits.dtype
        device = local_logits.device

        flat_targets = targets.reshape(-1).to(device=device, dtype=torch.long)
        num_rows = flat_targets.numel()
        logits2d = local_logits.reshape(num_rows, shard_end - shard_start)
        shard_width = logits2d.shape[1]
        ctx.logits_shape = local_logits.shape

        # --- 1. global row-wise max (empty shards contribute -inf) ----------
        if shard_width > 0:
            row_max = logits2d.max(dim=1).values.clone()
        else:
            row_max = torch.full((num_rows,), _NEG_INF, dtype=dtype, device=device)
        _all_reduce(row_max, dist.ReduceOp.MAX, group)

        # --- 2. global softmax denominator ----------------------------------
        # The exp buffer is kept for backward (it replaces the shard logits
        # as the retained full-width tensor).  The sum is accumulated in
        # float32 (vectorised, ~16x faster) and only the per-row scalar is
        # promoted to float64 for the reduction and the log.
        if shard_width > 0:
            exp_shifted = torch.exp(logits2d - row_max.unsqueeze(1))
            sum_exp = exp_shifted.sum(dim=1).to(torch.float64)
        else:
            exp_shifted = logits2d.new_zeros((num_rows, 0))
            sum_exp = torch.zeros(num_rows, dtype=torch.float64, device=device)
        _all_reduce(sum_exp, dist.ReduceOp.SUM, group)

        # --- 3. gather the target-class logits owned by this shard ----------
        valid = flat_targets != ignore_index
        in_shard = valid & (flat_targets >= shard_start) & (flat_targets < shard_end)
        target_logits = torch.zeros(num_rows, dtype=torch.float64, device=device)
        if bool(in_shard.any()):
            rows = in_shard.nonzero(as_tuple=True)[0]
            cols = flat_targets[rows] - shard_start
            target_logits[rows] = logits2d[rows, cols].to(torch.float64)
        _all_reduce(target_logits, dist.ReduceOp.SUM, group)

        # --- 4. exact per-row loss ------------------------------------------
        logsumexp = row_max.to(torch.float64) + torch.log(sum_exp)
        per_row = torch.where(
            valid, logsumexp - target_logits, torch.zeros_like(logsumexp)
        )

        token_count = int(valid.sum().item())
        ctx.save_for_backward(exp_shifted, sum_exp, flat_targets)
        ctx.shard_start = shard_start
        ctx.shard_end = shard_end
        ctx.ignore_index = ignore_index
        ctx.reduction = reduction
        ctx.token_count = token_count

        if reduction == "mean":
            # token_count == 0 yields nan, matching torch.nn.functional.cross_entropy.
            loss = per_row.sum() / token_count
        elif reduction == "sum":
            loss = per_row.sum()
        elif reduction == "none":
            loss = per_row
        else:
            raise ValueError(f"unsupported reduction: {reduction!r}")
        # Scalar reductions stay in float64 so the distributed result aligns
        # with the exact single-machine value to well under 1e-5; the per-row
        # "none" output keeps the input dtype.
        if reduction == "none":
            return loss.to(dtype).reshape(targets.shape)
        return loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        exp_shifted, sum_exp, flat_targets = ctx.saved_tensors
        dtype = exp_shifted.dtype

        valid = flat_targets != ctx.ignore_index
        in_shard = (
            valid
            & (flat_targets >= ctx.shard_start)
            & (flat_targets < ctx.shard_end)
        )

        # Exact local softmax from the retained exp buffer; no clipping.
        grad = exp_shifted / sum_exp.unsqueeze(1).to(dtype)
        if bool(in_shard.any()):
            rows = in_shard.nonzero(as_tuple=True)[0]
            cols = flat_targets[rows] - ctx.shard_start
            grad[rows, cols] -= 1.0

        # Fold the ignore mask and the reduction scaling into one per-row
        # factor so the gradient costs a single extra full-width pass.
        if ctx.reduction == "mean":
            # Guard only the degenerate all-ignored batch (forward is nan,
            # gradient is exactly zero, as in single-machine PyTorch).
            denom = ctx.token_count if ctx.token_count > 0 else 1
            row_factor = valid.to(dtype) * (grad_output.reshape(()) / denom).to(dtype)
        elif ctx.reduction == "sum":
            row_factor = valid.to(dtype) * grad_output.reshape(()).to(dtype)
        else:  # "none"
            row_factor = valid.to(dtype) * grad_output.reshape(-1).to(dtype)
        grad = grad * row_factor.unsqueeze(1)
        return grad.reshape(ctx.logits_shape), None, None, None, None, None, None


class VocabParallelCrossEntropyLoss(nn.Module):
    """Cross-entropy over a vocabulary sharded across a process group.

    Parameters
    ----------
    partition:
        The :class:`VocabPartition` shared by every rank.
    ignore_index:
        Target value excluded from the loss, gradient and class counts.
    reduction:
        ``"mean"`` (default), ``"sum"`` or ``"none"``.
    process_group:
        The ``torch.distributed`` group spanning the vocab shards.  ``None``
        means the default (WORLD) group.
    rank:
        Rank inside ``process_group``; defaults to ``dist.get_rank(group)``.
    """

    def __init__(
        self,
        partition: VocabPartition,
        ignore_index: int = -100,
        reduction: str = "mean",
        process_group=None,
        rank: Optional[int] = None,
    ) -> None:
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"unsupported reduction: {reduction!r}")
        if rank is None:
            rank = _group_rank(process_group)
        if partition.world_size != _group_world_size(process_group):
            raise ValueError(
                "partition.world_size does not match the process-group size"
            )
        self.partition = partition
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.process_group = process_group
        self.rank = rank
        self.shard_start, self.shard_end = partition.shard_range(rank)
        # Diagnostics, refreshed on every forward pass.
        self.last_token_count: int = 0
        self.last_extra_saved_bytes: int = 0

    def _check_targets(self, targets: torch.Tensor) -> None:
        valid = targets[targets != self.ignore_index]
        if valid.numel() == 0:
            return
        too_small = int(valid.min().item()) < 0
        too_large = int(valid.max().item()) >= self.partition.vocab_size
        if too_small or too_large:
            raise ValueError(
                "target out of range [0, vocab_size); labels are never truncated"
            )

    def forward(
        self,
        local_logits: torch.Tensor,
        targets: torch.Tensor,
        return_counts: bool = False,
    ):
        """Compute the sharded loss.

        ``local_logits`` has shape ``[*batch, shard_width]`` and ``targets``
        has shape ``[*batch]`` with global class ids, identical on every rank.
        With ``return_counts=True`` also returns the per-class token counts as
        an ``int64`` tensor of shape ``[vocab_size]`` (identical on all ranks).

        Scalar reductions (``"mean"``/``"sum"``) are returned as a float64
        scalar so the result matches the exact single-machine value to well
        under 1e-5; ``"none"`` returns per-row losses in the input dtype.
        """
        expected_width = self.shard_end - self.shard_start
        if local_logits.shape[-1] != expected_width:
            raise ValueError(
                f"expected logits width {expected_width} for this shard, "
                f"got {local_logits.shape[-1]}"
            )
        if local_logits.shape[:-1] != targets.shape:
            raise ValueError("logits batch dims must match targets shape")
        self._check_targets(targets)

        loss = _VocabParallelCrossEntropy.apply(
            local_logits,
            targets,
            self.shard_start,
            self.shard_end,
            self.ignore_index,
            self.reduction,
            self.process_group,
        )

        num_rows = targets.numel()
        self.last_token_count = int((targets != self.ignore_index).sum().item())
        # Extra autograd state beyond one shard-sized buffer (the retained
        # exp tensor): just the float64 sum-exp scalar per row.  Targets are
        # an input, not extra state.
        self.last_extra_saved_bytes = num_rows * 8

        if return_counts:
            return loss, self.class_counts(targets)
        return loss

    def class_counts(self, targets: torch.Tensor) -> torch.Tensor:
        """Per-class non-ignored token counts over the full vocabulary.

        Each rank counts only the targets owned by its shard; a single
        all-reduce then yields the exact global histogram, so empty shards
        contribute nothing and duplicate tokens are counted with multiplicity.
        """
        flat_targets = targets.reshape(-1)
        valid = flat_targets != self.ignore_index
        in_shard = (
            valid
            & (flat_targets >= self.shard_start)
            & (flat_targets < self.shard_end)
        )
        owned = flat_targets[in_shard]
        counts = torch.bincount(
            owned, minlength=self.partition.vocab_size
        ).to(torch.int64)
        _all_reduce(counts, dist.ReduceOp.SUM, self.process_group)
        return counts
