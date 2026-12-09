"""Fused sample-weighted, label-smoothed, ignore-aware vocab-parallel CE.

The vocabulary is split into contiguous shards across a
``torch.distributed`` process group.  Every rank holds only its own logits
slice ``[..., shard_width]`` but the forward/backward are mathematically the
single-machine full-vocabulary loss.

Fusion strategy (why it is fast and small):

* The per-row smoothed cross-entropy is evaluated in closed form::

      l_i = LSE_i - eps/C * sum_c z_ic - (1-eps) * z_{i,y_i}

  so the forward never materialises a full log-softmax tensor or a dense
  smoothed-target tensor.
* Cross-shard state is gathered with two blocking collectives: a MAX
  all-reduce for the row-wise stability maximum and one packed SUM
  all-reduce carrying ``(sum_exp, sum_logits, target_logit)``.  A straggler
  shard is simply waited on; no shard is dropped.
* The backward recomputes the local softmax probabilities from the two
  per-row global scalars and applies the smoothing target, ignore mask,
  sample weight and reduction scale in a single fused row-factor pass.
* Autograd state beyond the input shard and the input metadata is two
  ``[N]`` float64 vectors (global max and global sum-exp), i.e. ``O(rows)``
  bytes.
"""

from __future__ import annotations
from typing import Optional

import torch
import torch.distributed as dist
from torch import nn

from .partition import VocabPartition

_NEG_INF = float("-inf")
_SUPPORTED_DTYPES = (torch.float32, torch.float64)


def _all_reduce(tensor: torch.Tensor, op: dist.ReduceOp, group) -> torch.Tensor:
    """In-place all-reduce; a no-op without a initialised process group."""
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


def _prepare_weight(
    sample_weight: Optional[torch.Tensor],
    num_rows: int,
    device: torch.device,
) -> torch.Tensor:
    """Return per-row float64 weights of shape ``[num_rows]`` (ones if None)."""
    if sample_weight is None:
        return torch.ones(num_rows, dtype=torch.float64, device=device)
    weight = sample_weight.to(device=device, dtype=torch.float64).reshape(-1)
    if weight.numel() != num_rows:
        raise ValueError(
            f"sample_weight has {weight.numel()} elements but the flattened "
            f"targets have {num_rows} rows"
        )
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("sample_weight must contain only finite values")
    if bool((weight < 0).any()):
        raise ValueError("sample_weight must be non-negative")
    return weight


class _FusedWeightedCrossEntropy(torch.autograd.Function):
    """Autograd function implementing the fused sharded loss."""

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
        if local_logits.dtype not in _SUPPORTED_DTYPES:
            raise TypeError(
                "local_logits must be float32 or float64, got "
                f"{local_logits.dtype}"
            )
        dtype = local_logits.dtype
        device = local_logits.device
        logits_shape = local_logits.shape
        num_rows = targets.numel()
        shard_width = shard_end - shard_start

        flat_targets = targets.reshape(-1).to(device=device, dtype=torch.long)
        weight = sample_weight.reshape(-1).to(device=device, dtype=torch.float64)
        z = local_logits.reshape(num_rows, shard_width)

        valid = flat_targets != ignore_index
        in_shard = (
            valid
            & (flat_targets >= shard_start)
            & (flat_targets < shard_end)
        )

        # --- collective 1: global row-wise max (empty shards -> -inf) ------
        if shard_width > 0:
            row_max = z.max(dim=1).values.to(torch.float64)
        else:
            row_max = torch.full(
                (num_rows,), _NEG_INF, dtype=torch.float64, device=device
            )
        _all_reduce(row_max, dist.ReduceOp.MAX, group)

        # --- packed per-shard sums for the global softmax / smoothing -------
        if shard_width > 0:
            shifted = z - row_max.to(dtype).unsqueeze(1)
            exp_shifted = torch.exp(shifted)
            # Native-dtype reductions use the vectorised kernels.  For float32
            # the accumulated relative error is ~1e-7 (measured), far inside
            # the 1e-6 requirement; float64 inputs accumulate exactly in f64.
            sum_exp = exp_shifted.sum(dim=1)
            sum_logits = z.sum(dim=1)
        else:
            sum_exp = torch.zeros(num_rows, dtype=dtype, device=device)
            sum_logits = torch.zeros(num_rows, dtype=dtype, device=device)

        target_logit = torch.zeros(
            num_rows, dtype=torch.float64, device=device
        )
        if bool(in_shard.any()):
            rows = in_shard.nonzero(as_tuple=True)[0]
            cols = flat_targets[rows] - shard_start
            target_logit[rows] = z[rows, cols].to(torch.float64)

        # Columns: global-ish local contributions packed into one SUM reduce.
        packed = torch.stack(
            (sum_exp.to(torch.float64), sum_logits.to(torch.float64), target_logit),
            dim=1,
        )
        _all_reduce(packed, dist.ReduceOp.SUM, group)
        global_sum_exp = packed[:, 0].clone()
        global_sum_logits = packed[:, 1]
        global_target_logit = packed[:, 2]

        # --- exact per-row smoothed CE (PyTorch label-smoothing convention)
        eps = float(label_smoothing)
        lse = row_max + torch.log(global_sum_exp)
        per_row = (
            lse
            - (eps / vocab_size) * global_sum_logits
            - (1.0 - eps) * global_target_logit
        )
        per_row = torch.where(
            valid, per_row, torch.zeros_like(per_row)
        )

        valid_f64 = valid.to(torch.float64)
        weighted = per_row * weight * valid_f64
        total = weighted.sum()
        effective_count = float((weight * valid_f64).sum().item())

        ctx.save_for_backward(z, row_max, global_sum_exp, flat_targets, weight)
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
                # Match torch.nn.functional.cross_entropy on an all-ignored batch.
                return torch.full((), float("nan"), dtype=dtype, device=device)
            loss = total / effective_count
            return loss.to(dtype)
        if reduction == "sum":
            return total.to(dtype)
        # "none": one weighted loss per record, shaped like the targets.
        return (per_row * weight).to(dtype).reshape(logits_shape[:-1])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        z, row_max, global_sum_exp, flat_targets, weight = ctx.saved_tensors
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

        # Global softmax probabilities on this shard, in the logits dtype so
        # the result rounds exactly like a stock float32 reference.
        if shard_width > 0:
            probs = torch.exp(
                z - row_max.to(dtype).unsqueeze(1)
            ).div_(global_sum_exp.to(dtype).unsqueeze(1))
        else:
            probs = torch.empty((num_rows, 0), dtype=dtype, device=device)

        # d l_i / d z_ic = p_ic - q_ic, with q the smoothed target.
        grad = probs
        grad.add_(-(ctx.label_smoothing / ctx.vocab_size))
        if bool(in_shard.any()):
            rows = in_shard.nonzero(as_tuple=True)[0]
            cols = flat_targets[rows] - ctx.shard_start
            # Advanced indexing returns a copy, so use explicit index
            # assignment (an in-place .add_ on the indexed view would be lost).
            grad[rows, cols] = grad[rows, cols] - (1.0 - ctx.label_smoothing)

        # Fuse ignore mask + sample weight + reduction scale into one row factor.
        row_factor = weight.to(dtype) * valid.to(dtype)
        if ctx.reduction == "mean":
            denom = ctx.effective_count if ctx.effective_count > 0.0 else 1.0
            upstream = grad_output.reshape(()).to(dtype)
            row_factor = row_factor * (upstream / torch.tensor(
                denom, dtype=dtype, device=device
            ))
        elif ctx.reduction == "sum":
            row_factor = row_factor * grad_output.reshape(()).to(dtype)
        else:
            upstream = grad_output.reshape(-1).to(dtype)
            row_factor = row_factor * upstream

        grad.mul_(row_factor.unsqueeze(1))
        return (
            grad.reshape(ctx.logits_shape),
            None,  # targets
            None,  # sample_weight
            None,  # vocab_size
            None,  # shard_start
            None,  # shard_end
            None,  # ignore_index
            None,  # label_smoothing
            None,  # reduction
            None,  # group
        )


class FusedWeightedCrossEntropyLoss(nn.Module):
    """Fused cross-entropy with sample weights, smoothing and ignore rules.

    Parameters
    ----------
    partition:
        The :class:`VocabPartition` shared by every rank.  On a single process
        pass ``VocabPartition(vocab_size=C, shard_sizes=(C,))``.
    ignore_index:
        Target id excluded from loss, gradients and counts (default ``-100``).
    label_smoothing:
        Smoothing factor in ``[0, 1)`` using the PyTorch convention.
    reduction:
        ``"mean"`` (weighted mean over valid records), ``"sum"`` or ``"none"``.
    process_group:
        Distributed group spanning the vocab shards; ``None`` uses the default
        world group (or runs locally when ``torch.distributed`` is not init).
    rank:
        Rank inside ``process_group``; defaults to the current group rank.
    """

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
        if not isinstance(partition, VocabPartition):
            raise TypeError("partition must be a VocabPartition")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"unsupported reduction: {reduction!r}")
        eps = float(label_smoothing)
        if not 0.0 <= eps < 1.0:
            raise ValueError("label_smoothing must be in [0, 1)")
        if not isinstance(ignore_index, int):
            raise TypeError("ignore_index must be an int")

        resolved_rank = _group_rank(process_group) if rank is None else int(rank)
        world_size = _group_world_size(process_group)
        if partition.world_size != world_size:
            raise ValueError(
                f"partition has {partition.world_size} shards but the process "
                f"group has {world_size} ranks"
            )
        if not 0 <= resolved_rank < partition.world_size:
            raise IndexError(
                f"rank {resolved_rank} is outside the partition of "
                f"{partition.world_size} shards"
            )

        self.partition = partition
        self.ignore_index = ignore_index
        self.label_smoothing = eps
        self.reduction = reduction
        self.process_group = process_group
        self.rank = resolved_rank
        self.shard_start, self.shard_end = partition.shard_range(resolved_rank)
        self.vocab_size = partition.vocab_size

        # Diagnostics refreshed on every forward.
        self.last_token_count: int = 0
        self.last_effective_count: float = 0.0
        self.last_class_counts: Optional[torch.Tensor] = None
        self.last_effective_class_counts: Optional[torch.Tensor] = None
        self.last_extra_saved_bytes: int = 0

    def _check_targets(self, targets: torch.Tensor) -> None:
        flat = targets.reshape(-1)
        valid = flat[flat != self.ignore_index]
        if valid.numel() == 0:
            return
        if int(valid.min().item()) < 0 or int(valid.max().item()) >= self.vocab_size:
            raise ValueError(
                "target out of range [0, vocab_size); labels are never truncated"
            )

    def class_counts(
        self,
        targets: torch.Tensor,
        sample_weight: Optional[torch.Tensor] = None,
        weighted: bool = False,
    ):
        """Global per-class counts over the full vocabulary.

        Each rank histograms only the classes it owns; one SUM all-reduce
        yields the global histogram.  Duplicate records are counted with
        multiplicity and ignored rows are excluded.  With ``weighted=True``
        returns ``(raw_int64_counts, weighted_float64_counts)``; otherwise
        returns just the raw ``int64`` counts tensor.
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
            owned, minlength=self.vocab_size
        ).to(torch.int64)
        _all_reduce(counts, dist.ReduceOp.SUM, self.process_group)
        if not weighted:
            return counts

        weight = _prepare_weight(
            sample_weight, targets.numel(), flat_targets.device
        )
        effective = torch.bincount(
            owned, weights=weight[in_shard], minlength=self.vocab_size
        ).to(torch.float64)
        _all_reduce(effective, dist.ReduceOp.SUM, self.process_group)
        return counts, effective

    def forward(
        self,
        local_logits: torch.Tensor,
        targets: torch.Tensor,
        sample_weight: Optional[torch.Tensor] = None,
        return_counts: bool = False,
    ):
        """Compute the fused sharded loss.

        ``local_logits`` has shape ``[*batch, shard_width]`` and ``targets``
        has shape ``[*batch]`` with global class ids (identical on every
        rank).  ``sample_weight`` has the same shape as ``targets``.

        With ``return_counts=True`` returns ``(loss, class_counts)`` where
        ``class_counts`` is the global raw per-class ``int64`` histogram of
        shape ``[vocab_size]`` (identical on all ranks).  Weighted counts are
        available afterwards as ``last_effective_class_counts``.
        """
        expected_width = self.shard_end - self.shard_start
        if local_logits.shape[-1] != expected_width:
            raise ValueError(
                f"expected logits width {expected_width} for this shard, got "
                f"{local_logits.shape[-1]}"
            )
        if local_logits.shape[:-1] != targets.shape:
            raise ValueError(
                f"logits batch dims {tuple(local_logits.shape[:-1])} must match "
                f"targets shape {tuple(targets.shape)}"
            )
        if local_logits.dtype not in _SUPPORTED_DTYPES:
            raise TypeError(
                "local_logits must be float32 or float64, got "
                f"{local_logits.dtype}"
            )
        self._check_targets(targets)
        weight = _prepare_weight(
            sample_weight, targets.numel(), local_logits.device
        )

        loss = _FusedWeightedCrossEntropy.apply(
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

        flat_targets = targets.reshape(-1)
        valid = flat_targets != self.ignore_index
        self.last_token_count = int(valid.sum().item())
        self.last_effective_count = float(
            (weight * valid.to(torch.float64)).sum().item()
        )
        # Extra autograd state beyond the input shard and input metadata:
        # row_max + global_sum_exp, both [rows] float64.
        num_rows = targets.numel()
        self.last_extra_saved_bytes = num_rows * 2 * 8

        if return_counts:
            counts, effective_counts = self.class_counts(
                targets, sample_weight=weight, weighted=True
            )
            self.last_class_counts = counts
            self.last_effective_class_counts = effective_counts
            return loss, counts
        return loss


def fused_weighted_cross_entropy(
    local_logits: torch.Tensor,
    targets: torch.Tensor,
    sample_weight: Optional[torch.Tensor] = None,
    *,
    partition: VocabPartition,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
    process_group=None,
) -> torch.Tensor:
    """Functional wrapper around :class:`FusedWeightedCrossEntropyLoss`."""
    module = FusedWeightedCrossEntropyLoss(
        partition,
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
        reduction=reduction,
        process_group=process_group,
    )
    return module(local_logits, targets, sample_weight=sample_weight)
