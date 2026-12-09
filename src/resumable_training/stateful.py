"""Stateful protocol and global RNG state handling."""

from __future__ import annotations

import random
from typing import Any, Protocol, runtime_checkable

import torch


@runtime_checkable
class Stateful(Protocol):
    """Protocol for any component whose state must survive a restart."""

    def state_dict(self) -> dict[str, Any]:
        """Return a picklable snapshot of the component state."""

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore the component from a snapshot produced by state_dict."""


def capture_rng_state() -> dict[str, Any]:
    """Capture every random generator that can affect a training step.

    Python's random module, PyTorch's global generator and, when present,
    every per-device CUDA generator are recorded so that a resumed run
    draws the identical random sequence as the uninterrupted reference.
    """
    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch_cpu": torch.random.get_rng_state(),
        "torch_cuda": {},
    }
    if torch.cuda.is_available():
        for device in range(torch.cuda.device_count()):
            state["torch_cuda"][str(device)] = torch.cuda.get_rng_state(device)
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore the generators captured by capture_rng_state."""
    random.setstate(state["python"])
    torch.random.set_rng_state(state["torch_cpu"])
    cuda_state = state.get("torch_cuda", {})
    if torch.cuda.is_available():
        for device, rng in cuda_state.items():
            torch.cuda.set_rng_state(rng, int(device))
