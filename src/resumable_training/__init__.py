"""Resumable training toolkit.

Checkpoint and resume components preserving the model, optimizer,
sampler, data-augmentation and random-generator state of a training run.
"""

from .augmentation import StatefulTransform
from .checkpoint import CheckpointManager, ReplayBudgetExceeded
from .sampler import ResumableSampler
from .stateful import Stateful, capture_rng_state, restore_rng_state
from .trainer import TensorDataset, TinyMLP, TrainConfig, Trainer

__all__ = [
    "Stateful",
    "capture_rng_state",
    "restore_rng_state",
    "ResumableSampler",
    "StatefulTransform",
    "CheckpointManager",
    "ReplayBudgetExceeded",
    "TensorDataset",
    "TinyMLP",
    "TrainConfig",
    "Trainer",
]
