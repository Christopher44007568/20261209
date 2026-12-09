"""Distributed BatchNorm with count-weighted statistics synchronization.

Statistics are exchanged with a single all-reduce of a (2*C + 1) float64
vector per layer per step, so communication and per-worker memory stay
constant regardless of the worker count.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import nn


class SyncBatchNorm(nn.Module):
    """BatchNorm whose running statistics are synchronized across workers.

    Args:
        num_features: channel count C.
        eps: numerical stability constant.
        momentum: EMA momentum for running stats. ``None`` selects a
            cumulative (Chan parallel-combine) estimator, which makes the
            final running statistics exactly invariant to how samples are
            partitioned into batches, including empty and short batches.
        ref_batch_size: when set, the effective momentum for a step is
            ``1 - (1 - momentum) ** (n / ref_batch_size)`` where ``n`` is the
            global sample count of the step, so short batches move the
            running statistics proportionally less and empty batches not at
            all. When unset, a fixed momentum is used every step.
        sync: when False, behave as a plain single-process BatchNorm
            (used as the unsynchronized baseline).
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float | None = 0.1,
        ref_batch_size: float | None = None,
        sync: bool = True,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.ref_batch_size = ref_batch_size
        self.sync = sync
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer(
            "running_mean", torch.zeros(num_features, dtype=torch.float64)
        )
        self.register_buffer(
            "running_var", torch.ones(num_features, dtype=torch.float64)
        )
        self.register_buffer(
            "num_samples_tracked", torch.zeros((), dtype=torch.float64)
        )
        self.register_buffer(
            "running_m2", torch.zeros(num_features, dtype=torch.float64)
        )

    def _world_size(self) -> int:
        if self.sync and dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
        return 1

    def _reduce_dims(self, x: torch.Tensor) -> tuple[int, ...]:
        return tuple(i for i in range(x.dim()) if i != 1)

    def _packed_local_stats(self, x: torch.Tensor) -> torch.Tensor:
        xd = x.detach().to(torch.float64)
        n = xd.numel() // self.num_features
        if n == 0:
            return torch.zeros(2 * self.num_features + 1, dtype=torch.float64)
        dims = self._reduce_dims(xd)
        s = xd.sum(dim=dims).reshape(-1)
        sq = xd.square().sum(dim=dims).reshape(-1)
        return torch.cat([s, sq, torch.tensor([float(n)], dtype=torch.float64)])

    def _effective_momentum(self, n: float) -> float:
        if self.ref_batch_size:
            return 1.0 - (1.0 - self.momentum) ** (n / self.ref_batch_size)
        return self.momentum

    def _update_running(self, mean: torch.Tensor, var_biased: torch.Tensor, n: float) -> None:
        if self.momentum is None:
            prev_n = self.num_samples_tracked.item()
            total = prev_n + n
            delta = mean - self.running_mean
            self.running_mean.add_(delta, alpha=n / total)
            self.running_m2.add_(var_biased * n + delta.square() * (prev_n * n / total))
            self.num_samples_tracked.fill_(total)
            denom = max(total - 1.0, 1.0)
            self.running_var.copy_(self.running_m2 / denom)
            return
        m = self._effective_momentum(n)
        if m <= 0.0:
            return
        var_unb = var_biased * (n / (n - 1.0)) if n > 1 else var_biased
        self.running_mean.mul_(1.0 - m).add_(mean, alpha=m)
        self.running_var.mul_(1.0 - m).add_(var_unb, alpha=m)
        self.num_samples_tracked.add_(n)

    def _normalize(self, x: torch.Tensor, mean: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
        shape = [1, self.num_features] + [1] * (x.dim() - 2)
        m = mean.to(x.dtype).view(shape)
        inv = torch.rsqrt(var.to(x.dtype).view(shape) + self.eps)
        return (x - m) * (inv * self.weight.view(shape)) + self.bias.view(shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return self._normalize(x, self.running_mean, self.running_var)

        buf = self._packed_local_stats(x)
        if self._world_size() > 1:
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)

        c = self.num_features
        total = buf[2 * c].item()
        if total <= 0.0:
            return self._normalize(x, self.running_mean, self.running_var)

        mean = buf[:c] / total
        var_biased = (buf[c : 2 * c] / total - mean.square()).clamp_(min=0.0)
        self._update_running(mean, var_biased, total)
        return self._normalize(x, mean, var_biased)

    def stats_buffer_bytes(self) -> int:
        return (2 * self.num_features + 1) * 8
