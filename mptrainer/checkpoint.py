"""Checkpoint save/load covering trainer state and RNG state.

Restoring a checkpoint reproduces the exact training point: model and
optimizer FP32 state, GradScaler scale, accumulation-window progress
(including partial gradients) and every RNG stream, so an interrupted
run continues bit-identically.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch

from .trainer import MixedPrecisionTrainer

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


def capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "torch": torch.random.get_rng_state(),
    }
    if np is not None:
        state["numpy"] = np.random.get_state()
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "torch" in state:
        torch.random.set_rng_state(state["torch"])
    if np is not None and "numpy" in state:
        np.random.set_state(state["numpy"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(
    trainer: MixedPrecisionTrainer,
    path: Union[str, Path],
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Persist the full training state to ``path`` (atomically)."""
    payload = {
        "trainer": trainer.state_dict(),
        "rng": capture_rng_state(),
        "extra": extra or {},
        "format_version": 1,
    }
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(
    trainer: MixedPrecisionTrainer,
    path: Union[str, Path],
    *,
    map_location: Union[str, torch.device] = "cpu",
    restore_rng: bool = True,
) -> Dict[str, Any]:
    """Restore trainer (and RNG) state saved by :func:`save_checkpoint`.

    Returns the ``extra`` dict passed to :func:`save_checkpoint`.
    """
    payload = torch.load(path, map_location=map_location, weights_only=False)
    trainer.load_state_dict(payload["trainer"])
    if restore_rng and "rng" in payload:
        restore_rng_state(payload["rng"])
    return payload.get("extra", {})
