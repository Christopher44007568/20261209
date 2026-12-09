"""Stateful stochastic data augmentation.

Augmentations draw from a dedicated :class:`torch.Generator` instead of
the global RNG. The generator state is part of the checkpoint, so after a
resume the exact same augmentations are applied to the replayed samples.
"""

from __future__ import annotations

from typing import Any, Callable

import torch


Augmentation = Callable[[torch.Tensor, torch.Generator], torch.Tensor]


def random_flip(p: float) -> Augmentation:
    """Horizontal flip with probability ``p``, driven by the passed rng."""

    def _apply(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        if torch.rand((), generator=generator).item() < p:
            return torch.flip(x, dims=[-1])
        return x

    return _apply


def additive_noise(std: float) -> Augmentation:
    """Add Gaussian noise with standard deviation ``std``."""

    def _apply(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        noise = torch.randn(x.shape, generator=generator, dtype=x.dtype)
        return x + noise * std

    return _apply


class StatefulTransform:
    """Compose stochastic augmentations on a resumable private generator."""

    def __init__(
        self,
        transforms: list[Augmentation] | None = None,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.transforms: list[Augmentation] = list(transforms or [])
        self._device = torch.device(device)
        self.generator = torch.Generator(device=self._device)
        self.generator.manual_seed(seed)
        self._initial_seed = seed

    def register(self, transform: Augmentation) -> None:
        """Append an augmentation ``fn(tensor, generator) -> tensor``."""
        self.transforms.append(transform)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        for transform in self.transforms:
            tensor = transform(tensor, self.generator)
        return tensor

    def state_dict(self) -> dict[str, Any]:
        cpu_state = self.generator.get_state()
        if self._device.type != "cpu":
            cpu_state = cpu_state.cpu()
        return {
            "seed": self._initial_seed,
            "device": str(self._device),
            "generator": cpu_state,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._initial_seed = state["seed"]
        self._device = torch.device(state.get("device", "cpu"))
        self.generator = torch.Generator(device=self._device)
        self.generator.manual_seed(self._initial_seed)
        saved = state["generator"]
        if self._device.type != "cpu":
            saved = saved.to(self._device)
        self.generator.set_state(saved)
