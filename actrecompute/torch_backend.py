"""Optional real-PyTorch adapter for the same segment plans.

The framework-free runtime in :mod:`actrecompute.trainer` is the default and
has no third-party dependency.  This module maps a :class:`~actrecompute.planning.RecomputePlan`
to ``torch.utils.checkpoint`` segments and provides an honest saved-tensor
byte meter for CPU/CUDA experiments.  It is imported only when PyTorch is
available.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .planning import RecomputePlan, uniform_plan


class SavedTensorPeakMeter:
    """Counts logical bytes in tensors packed by autograd for backward."""

    def __init__(self) -> None:
        self.live_bytes = 0
        self.peak_bytes = 0
        self.pack_count = 0
        self.unpack_count = 0

    def _pack(self, tensor: torch.Tensor) -> torch.Tensor:
        nbytes = tensor.numel() * tensor.element_size()
        self.live_bytes += nbytes
        self.peak_bytes = max(self.peak_bytes, self.live_bytes)
        self.pack_count += 1
        return tensor

    def _unpack(self, tensor: torch.Tensor) -> torch.Tensor:
        nbytes = tensor.numel() * tensor.element_size()
        self.live_bytes -= nbytes
        self.unpack_count += 1
        return tensor

    @contextmanager
    def measure(self) -> Iterator[None]:
        with torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack):
            yield


class TorchRecomputeMLP(nn.Module):
    """Width-constant tanh MLP whose layer intervals match RecomputePlan."""

    def __init__(self, width: int = 32, layers: int = 24, seed: int = 0) -> None:
        super().__init__()
        if width <= 0 or layers <= 0:
            raise ValueError("width and layers must be positive")
        torch.manual_seed(seed)
        self.width = width
        self.layers_count = layers
        self.linears = nn.ModuleList(
            [nn.Linear(width, width) for _ in range(layers)]
        )

    def _run_interval(self, hidden: torch.Tensor, start: int, end: int) -> torch.Tensor:
        for index in range(start, end):
            hidden = self.linears[index](hidden)
            if index < self.layers_count - 1:
                hidden = torch.tanh(hidden)
        return hidden

    def forward(
        self,
        hidden: torch.Tensor,
        plan: Optional[RecomputePlan] = None,
    ) -> torch.Tensor:
        if plan is None or not plan.replay_enabled:
            return self._run_interval(hidden, 0, self.layers_count)

        current = hidden
        for start, end in plan.segments:
            def segment(value: torch.Tensor, start: int = start, end: int = end) -> torch.Tensor:
                return self._run_interval(value, start, end)

            current = torch.utils.checkpoint.checkpoint(
                segment,
                current,
                use_reentrant=False,
            )
        return current


def deterministic_batch(
    batch_size: int,
    width: int,
    seed: int,
    step: int,
    device: Optional[torch.device | str] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(
        (seed * 1_000_003 + step * 97_471) % (2**63)
    )
    inputs = torch.randn(batch_size, width, generator=generator) * 0.35
    targets = torch.randn(batch_size, width, generator=generator) * 0.8
    if device is not None:
        inputs = inputs.to(device)
        targets = targets.to(device)
    return inputs, targets


def mse_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(prediction, target)


def compare_torch_modes(
    *,
    width: int = 8,
    layers: int = 6,
    batch_size: int = 4,
    seed: int = 123,
    window: int = 2,
    device: Optional[torch.device | str] = None,
) -> dict[str, Any]:
    """Compare one baseline and one checkpointed PyTorch step."""
    device = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    plan = uniform_plan(layers, window)
    x, y = deterministic_batch(batch_size, width, seed, 0, device=device)

    baseline = TorchRecomputeMLP(width, layers, seed=seed).to(device)
    recomputed = TorchRecomputeMLP(width, layers, seed=seed).to(device)
    baseline_meter = SavedTensorPeakMeter()
    recompute_meter = SavedTensorPeakMeter()

    with baseline_meter.measure():
        baseline_pred = baseline(x)
        baseline_loss = mse_loss(baseline_pred, y)
        baseline_grads = torch.autograd.grad(
            baseline_loss, list(baseline.parameters())
        )

    with recompute_meter.measure():
        recomputed_pred = recomputed(x, plan)
        recompute_loss = mse_loss(recomputed_pred, y)
        recompute_grads = torch.autograd.grad(
            recompute_loss, list(recomputed.parameters())
        )

    gradient_max_diff = max(
        float((left.detach() - right.detach()).abs().max().item())
        for left, right in zip(baseline_grads, recompute_grads)
    )
    parameter_max_diff = max(
        float((left.detach() - right.detach()).abs().max().item())
        for left, right in zip(baseline.parameters(), recomputed.parameters())
    )
    cuda_peak = None
    if device.type == "cuda":
        cuda_peak = {
            "baseline_bytes": torch.cuda.max_memory_allocated(device),
            "recompute_bytes": None,
        }

    return {
        "device": str(device),
        "loss_exact": bool(baseline_loss.item() == recompute_loss.item()),
        "baseline_loss": float(baseline_loss.item()),
        "recompute_loss": float(recompute_loss.item()),
        "gradient_max_abs_diff": gradient_max_diff,
        "parameter_max_abs_diff": parameter_max_diff,
        "saved_tensor_peak_bytes": {
            "baseline": baseline_meter.peak_bytes,
            "recompute": recompute_meter.peak_bytes,
            "reduction": 1.0
            - recompute_meter.peak_bytes / max(1, baseline_meter.peak_bytes),
        },
        "meter_pack_counts": {
            "baseline": baseline_meter.pack_count,
            "recompute": recompute_meter.pack_count,
        },
        "plan": plan.as_dict(),
        "cuda_peak": cuda_peak,
    }


def save_torch_checkpoint(
    path: str,
    model: TorchRecomputeMLP,
    optimizer: Optional[torch.optim.Optimizer] = None,
    step: int = 0,
    config: Optional[dict[str, Any]] = None,
) -> str:
    payload = {
        "format": "actrecompute-torch-checkpoint",
        "version": 1,
        "step": step,
        "config": config or {},
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
    }
    torch.save(payload, path)
    return path


def load_torch_checkpoint(
    path: str,
    model: TorchRecomputeMLP,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "actrecompute-torch-checkpoint":
        raise ValueError("invalid actrecompute PyTorch checkpoint")
    model.load_state_dict(payload["model"])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    return payload
