"""Atomic checkpoints and selective intermediate-result bundles."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from typing import Any, Optional

from .config import TrainConfig
from .errors import CheckpointIntegrityError
from .trainer import RecomputeTrainer

CHECKPOINT_FORMAT = "actrecompute-checkpoint"
INTERMEDIATE_FORMAT = "actrecompute-intermediate"
VERSION = 1


def canonical_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def checksum(payload: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_bytes(payload)).hexdigest()


def _atomic_write_json(path: str, envelope: dict[str, Any]) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".actrecompute-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(envelope, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _read_envelope(path: str, expected_format: str) -> dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            envelope = json.load(handle)
    except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
        raise CheckpointIntegrityError(f"cannot read checkpoint {path}: {exc}") from exc
    if not isinstance(envelope, dict) or "checksum" not in envelope or "payload" not in envelope:
        raise CheckpointIntegrityError(f"invalid checkpoint envelope: {path}")
    payload = envelope["payload"]
    if payload.get("format") != expected_format:
        raise CheckpointIntegrityError(
            f"expected {expected_format}, got {payload.get('format')!r}"
        )
    if envelope["checksum"] != checksum(payload):
        raise CheckpointIntegrityError(f"checksum mismatch for {path}")
    return payload


def save_checkpoint(
    trainer: RecomputeTrainer,
    path: str,
    extra: Optional[dict[str, Any]] = None,
) -> str:
    payload: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "version": VERSION,
        "created_at_unix": time.time(),
        "config": trainer.config.as_dict(),
        "step": trainer.step,
        "model": trainer.model.state_dict(),
        "optimizer": trainer.optimizer.state_dict(),
        "totals": dict(trainer.totals),
        "history_tail": trainer.history[-20:],
        "extra": extra or {},
    }
    _atomic_write_json(path, {"checksum": checksum(payload), "payload": payload})
    return path


def load_checkpoint(
    path: str,
    trainer: Optional[RecomputeTrainer] = None,
) -> tuple[RecomputeTrainer, dict[str, Any]]:
    payload = _read_envelope(path, CHECKPOINT_FORMAT)
    config = TrainConfig.from_dict(payload["config"])
    if trainer is None:
        trainer = RecomputeTrainer(config)
    elif trainer.model.config.as_dict() != config.model.as_dict():
        raise CheckpointIntegrityError(
            "checkpoint model configuration does not match target trainer"
        )
    trainer.model.load_state_dict(payload["model"])
    trainer.optimizer.load_state_dict(payload["optimizer"])
    trainer.step = int(payload["step"])
    totals = payload.get("totals") or {}
    for key, value in totals.items():
        trainer.totals[key] = value
    trainer.history = list(payload.get("history_tail") or [])
    return trainer, dict(payload.get("extra") or {})


def save_intermediate_bundle(
    path: str,
    *,
    step: int,
    plan: dict[str, Any],
    boundaries: dict[int, list[list[float]]],
    pending_gradient: Optional[list[list[float]]] = None,
    pending_segment: Optional[int] = None,
    loss: Optional[float] = None,
    extra: Optional[dict[str, Any]] = None,
) -> str:
    payload: dict[str, Any] = {
        "format": INTERMEDIATE_FORMAT,
        "version": VERSION,
        "created_at_unix": time.time(),
        "step": step,
        "plan": plan,
        "boundaries": {str(key): value for key, value in sorted(boundaries.items())},
        "pending_gradient": pending_gradient,
        "pending_segment": pending_segment,
        "loss": loss,
        "extra": extra or {},
    }
    _atomic_write_json(path, {"checksum": checksum(payload), "payload": payload})
    return path


def load_intermediate_bundle(path: str) -> dict[str, Any]:
    payload = _read_envelope(path, INTERMEDIATE_FORMAT)
    payload["boundaries"] = {int(key): value for key, value in payload["boundaries"].items()}
    return payload
