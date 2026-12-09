"""Minimal trainer wiring all resumable components together."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.utils.data import Dataset

from .augmentation import StatefulTransform
from .checkpoint import CheckpointManager
from .sampler import ResumableSampler
from .stateful import capture_rng_state, restore_rng_state


class TensorDataset(Dataset):
    """Synthetic regression dataset stored in memory."""

    def __init__(self, num_samples: int, in_features: int, seed: int = 0) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.x = torch.randn(num_samples, in_features, generator=generator)
        true_weight = torch.randn(in_features, 1, generator=generator)
        self.y = self.x @ true_weight + 0.01 * torch.randn(
            num_samples, 1, generator=generator
        )

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index]


class TinyMLP(nn.Module):
    def __init__(self, in_features: int, hidden: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class TrainConfig:
    num_samples: int = 256
    in_features: int = 8
    batch_size: int = 16
    max_steps: int = 64
    seed: int = 42
    lr: float = 0.05
    momentum: float = 0.9
    checkpoint_every_steps: int = 1


class Trainer:
    """Reference training loop used to demonstrate and test recovery."""

    def __init__(
        self,
        config: TrainConfig,
        checkpoint_dir: str,
        max_replay_fraction: float = 0.10,
    ) -> None:
        self.config = config
        self.seed_all(config.seed)
        self.dataset = TensorDataset(
            config.num_samples, config.in_features, seed=config.seed
        )
        self.model = TinyMLP(config.in_features)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(), lr=config.lr, momentum=config.momentum
        )
        self.sampler = ResumableSampler(
            self.dataset, seed=config.seed, shuffle=True
        )
        self.transform = StatefulTransform(seed=config.seed + 1)
        self.loss_fn = nn.MSELoss()
        self.manager = CheckpointManager(
            checkpoint_dir,
            model=self.model,
            optimizer=self.optimizer,
            sampler=self.sampler,
            transform=self.transform,
            checkpoint_every_steps=config.checkpoint_every_steps,
            batch_size=config.batch_size,
            max_replay_fraction=max_replay_fraction,
        )
        self.global_step = 0

    def seed_all(self, seed: int) -> None:
        torch.manual_seed(seed)
        import random

        random.seed(seed)

    def resume(self) -> dict[str, Any] | None:
        """Load the checkpoint if one exists, otherwise seed a fresh run."""
        if self.manager.exists():
            info = self.manager.load()
            self.global_step = info["global_step"]
            return info
        return None

    def train(self, stop_after_step: int | None = None) -> list[float]:
        """Run training steps, optionally stopping early to simulate a crash.

        ``stop_after_step`` halts the loop *without* saving, modelling an
        unexpected failure between checkpoints.
        """
        losses: list[float] = []
        indices = iter(self.sampler)
        while self.global_step < self.config.max_steps:
            batch_indices = [next(indices) for _ in range(self.config.batch_size)]
            x = torch.stack(
                [self.transform(self.dataset[i][0]) for i in batch_indices]
            )
            y = torch.stack([self.dataset[i][1] for i in batch_indices])

            prediction = self.model(x)
            loss = self.loss_fn(prediction, y)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            losses.append(float(loss.item()))
            self.global_step += 1

            self.manager.maybe_save(self.global_step)
            if stop_after_step is not None and self.global_step >= stop_after_step:
                break
        return losses

    def current_rng_state(self) -> dict[str, Any]:
        return capture_rng_state()

    def restore_rng_state(self, state: dict[str, Any]) -> None:
        restore_rng_state(state)
