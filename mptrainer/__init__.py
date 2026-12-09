"""Mixed-precision training component with gradient accumulation.

Public API:
    MixedPrecisionTrainer -- autocast + loss scaling + accumulation + resume.
    sum_cross_entropy     -- numerically stable FP32 sum-reduced CE helper.
    save_checkpoint / load_checkpoint -- full training-state persistence.
    EmptyWindowError, NonFiniteLossError -- explicit failure signals.
"""

from .trainer import MixedPrecisionTrainer
from .losses import sum_cross_entropy, mse_sum
from .checkpoint import save_checkpoint, load_checkpoint
from .errors import EmptyWindowError, NonFiniteLossError

__all__ = [
    "MixedPrecisionTrainer",
    "sum_cross_entropy",
    "mse_sum",
    "save_checkpoint",
    "load_checkpoint",
    "EmptyWindowError",
    "NonFiniteLossError",
]

__version__ = "0.1.0"
