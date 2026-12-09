"""Atomic JSON checkpoints with a fixed-size scheduler/parameter state."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .events import ListEventSink
from .optimizer import SGDWeightDecay
from .scheduler import CancellationToken, StepScheduler


class CheckpointLoadError(RuntimeError):
    pass


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise


def save_training_checkpoint(path: str | os.PathLike[str], scheduler: StepScheduler) -> Path:
    """Save scheduler state and the deterministic reference parameters."""
    payload = {
        "format": "training-checkpoint",
        "version": 1,
        "scheduler": scheduler.state_dict(),
        "parameters": list(scheduler.optimizer.parameters),
    }
    target = Path(path)
    _atomic_write_json(target, payload)
    return target


def read_training_checkpoint(path: str | os.PathLike[str]) -> Dict[str, Any]:
    target = Path(path)
    try:
        with target.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointLoadError(f"cannot read checkpoint {target}: {exc}") from exc
    if payload.get("format") != "training-checkpoint" or int(payload.get("version", 0)) != 1:
        raise CheckpointLoadError("unsupported training checkpoint format")
    if "scheduler" not in payload or "parameters" not in payload:
        raise CheckpointLoadError("checkpoint is missing scheduler or parameters")
    return payload


def load_training_checkpoint(
    path: str | os.PathLike[str],
    event_sink: Optional[ListEventSink] = None,
    cancel_token: Optional[CancellationToken] = None,
) -> Tuple[Dict[str, Any], StepScheduler]:
    """Load a checkpoint and construct a restored scheduler.

    The returned scheduler does not replay any completed update.  Repeated
    loads from the same file therefore always resume at the same boundary.
    """
    payload = read_training_checkpoint(path)
    parameters = [float(value) for value in payload["parameters"]]
    optimizer = SGDWeightDecay(parameters)
    scheduler = StepScheduler.from_state(
        payload["scheduler"],
        optimizer=optimizer,
        event_sink=event_sink,
        cancel_token=cancel_token,
    )
    return payload, scheduler
