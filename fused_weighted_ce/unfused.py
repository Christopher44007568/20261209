"""The "unfused version" baseline used for the speed/memory target.

This is the straightforward first implementation of the same distributed
weighted + smoothed + ignore-aware cross-entropy: each stage is a separate
eager op with its own materialised intermediate (row max, shifted logits,
exp, sum-exp, a dense global log-probability slice, a dense smoothed-target
slice, the per-shard partial CE), and three blocking collectives.  The
backward rebuilds the same stages one op at a time without fusing the
softmax derivative, mask and weighting.

It implements the *identical* mathematics as
:class:`~fused_weighted_ce.loss.FusedWeightedCrossEntropyLoss` and is checked
against the single-machine oracle in the test-suite, so the performance
comparison is between two correct implementations rather than a strawman.
"""

from __future__ import annotations
from typing import Optional

import torch
import torch.distributed as dist
from torch import nn

from .loss import _all_reduce, _group_rank, _group_world_size, _prepare_weight
from .partition import VocabPartition

_NEG_INF = float("-inf")


class _UnfusedWeightedCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        local_logits: torch.Tensor,
        targets: torch.Tensor,
        sample_weight: torch.Tensor,
        vocab_size: int,
        shard_start: int,
        shard_end: int,
        ignore_index: int,
        label_smoothing: float,
        reduction: str,
        group,
    ) -> torch.Tensor:
        dtype = local_logits.dtype
        device = local_logits.device
        logits_shape = local_logits.shape
        num_rows = targets.numel()
        shard_width = shard_end - shard_start

        flat_targets = targets.reshape(-1).to(device=device, dtype=torch.long)
        weight = sample_weight.reshape(-1).to(device=device, dtype=torch.float64)
        z = local_logits.reshape(num_rows, shard_width)
        eps = float(label_smoothing)

        valid = flat_targets != ignore_index
        in_shard = (
            valid
            & (flat_targets >= shard_start)
            & (flat_targets < shard_end)
        )

        # Stage 1: local row max, then a MAX all-reduce.
        if shard_width > 0:
            row_max = z.max(dim=1).values.clone()
        else:
            row_max = torch.full(
                (num_rows,), _NEG_INF, dtype=dtype, device=device
            )
        _all_reduce(row_max, dist.ReduceOp.MAX, group)

        # Stage 2: shift / exp / sum-exp as separate ops, then SUM reduce.
        shifted = z - row_max.unsqueeze(1)
        exp_values = torch.exp(shifted)
        sum_exp = exp_values.sum(dim=1).clone()
        _all_reduce(sum_exp, dist.ReduceOp.SUM, group)

        # Stage 3: materialise the global log-softmax slice and the dense
        # smoothed-target slice for this shard.
        logsumexp = row_max.to(torch.float64) + torch.log(
            sum_exp.to(torch.float64)
        )
        log_probs = (
            z.to(torch.float64) - logsumexp.unsqueeze(1)
        ).to(dtype)
        smooth_q = torch.full(
            (num_rows, shard_width),
            eps / vocab_size,
            dtype=dtype,
            device=device,
        )
        if bool(in_shard.any()):
            rows = in_shard.nonzero(as_tuple=True)[0]
            cols = flat_targets[rows] - shard_start
            smooth_q[rows, cols] = smooth_q[rows, cols] + (1.0 - eps)

        # Stage 4: per-shard partial cross-entropy, then SUM reduce across shards.
        q_times_logp = smooth_q * log_probs
        partial = -(q_times_logp.sum(dim=1))
        per_row_global = partial.to(torch.float64).clone()
        _all_reduce(per_row_global, dist.ReduceOp.SUM, group)
        per_row = torch.where(
            valid, per_row_global, torch.zeros_like(per_row_global)
        )

        valid_f64 = valid.to(torch.float64)
        total = (per_row * weight * valid_f64).sum()
        effective_count = float((weight * valid_f64).sum().item())

        ctx.save_for_backward(z, row_max, sum_exp, flat_targets, weight)
        ctx.vocab_size = int(vocab_size)
        ctx.shard_start = int(shard_start)
        ctx.shard_end = int(shard_end)
        ctx.ignore_index = int(ignore_index)
        ctx.label_smoothing = eps
        ctx.reduction = reduction
        ctx.effective_count = effective_count
        ctx.logits_shape = logits_shape

        if reduction == "mean":
            if effective_count == 0.0:
                return torch.full((), float("nan"), dtype=dtype, device=device)
            return (total / effective_count).to(dtype)
        if reduction == "sum":
            return total.to(dtype)
        return (per_row * weight).to(dtype).reshape(logits_shape[:-1])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        z, row_max, sum_exp, flat_targets, weight = ctx.saved_tensors
        dtype = z.dtype
        num_rows = z.shape[0]
        shard_width = z.shape[1]
        device = z.device

        valid = flat_targets != ctx.ignore_index
        in_shard = (
            valid
            & (flat_targets >= ctx.shard_start)
            & (flat_targets < ctx.shard_end)
        )

        # Rebuild softmax probabilities through separate stage ops.
        shifted = z - row_max.unsqueeze(1)
        exp_values = torch.exp(shifted)
        probs = exp_values / sum_exp.to(dtype).unsqueeze(1)

        smooth_q = torch.full(
            (num_rows, shard_width),
            ctx.label_smoothing / ctx.vocab_size,
            dtype=dtype,
            device=device,
        )
        if bool(in_shard.any()):
            rows = in_shard.nonzero(as_tuple=True)[0]
            cols = flat_targets[rows] - ctx.shard_start
            smooth_q[rows, cols] = smooth_q[rows, cols] + (
                1.0 - ctx.label_smoothing
            )

        grad = probs - smooth_q
        grad = grad * valid.unsqueeze(1).to(dtype)

        row_factor = weight.to(dtype).reshape(-1)
        if ctx.reduction == "mean":
            denom = ctx.effective_count if ctx.effective_count > 0.0 else 1.0
            upstream = grad_output.reshape(()).to(dtype)
            row_factor = row_factor * (
                upstream / torch.tensor(denom, dtype=dtype, device=device)
            )
        elif ctx.reduction == "sum":
            row_factor = row_factor * grad_output.reshape(()).to(dtype)
        else:
            row_factor = row_factor * grad_output.reshape(-1).to(dtype)

        grad = grad * row_factor.unsqueeze(1)
        return (
            grad.reshape(ctx.logits_shape),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class UnfusedWeightedCrossEntropyLoss(nn.Module):
    """Stage-by-stage unfused counterpart of
    :class:`FusedWeightedCrossEntropyLoss` with the same constructor and
    call convention (``return_counts`` is not implemented; use the fused
    module for counts)."""

    def __init__(
        self,
        partition: VocabPartition,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
        process_group=None,
        rank: Optional[int] = None,
    ) -> None:
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"unsupported reduction: {reduction!r}")
        eps = float(label_smoothing)
        if not 0.0 <= eps < 1.0:
            raise ValueError("label_smoothing must be in [0, 1)")
        resolved_rank = _group_rank(process_group) if rank is None else int(rank)
        world_size = _group_world_size(process_group)
        if partition.world_size != world_size:
            raise ValueError(
                f"partition has {partition.world_size} shards but the process "
                f"group has {world_size} ranks"
            )
        self.partition = partition
        self.ignore_index = ignore_index
        self.label_smoothing = eps
        self.reduction = reduction
        self.process_group = process_group
        self.rank = resolved_rank
        self.shard_start, self.shard_end = partition.shard_range(resolved_rank)
        self.vocab_size = partition.vocab_size

    def forward(
        self,
        local_logits: torch.Tensor,
        targets: torch.Tensor,
        sample_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        expected_width = self.shard_end - self.shard_start
        if local_logits.shape[-1] != expected_width:
            raise ValueError(
                f"expected logits width {expected_width} for this shard, got "
                f"{local_logits.shape[-1]}"
            )
        if local_logits.shape[:-1] != targets.shape:
            raise ValueError("logits batch dims must match targets shape")
        weight = _prepare_weight(
            sample_weight, targets.numel(), local_logits.device
        )
        return _UnfusedWeightedCrossEntropy.apply(
            local_logits,
            targets,
            weight,
            self.vocab_size,
            self.shard_start,
            self.shard_end,
            self.ignore_index,
            self.label_smoothing,
            self.reduction,
            self.process_group,
        )
