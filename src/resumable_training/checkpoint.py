"""Checkpoint manager covering model, optimizer, sampler and augmentation."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

from .stateful import Stateful, capture_rng_state, restore_rng_state


class CheckpointManager:
    """Save and load the full resumable state of a training run.

    A checkpoint bundle contains the model, optimizer, sampler and
    augmentation states, all global RNG states, the global step and an
    optional dictionary of extra stateful components. Writes are atomic:
    the target file is replaced only after a full ``fsync``, so a crash
    can never leave a half-written checkpoint behind.

    Parameters
    ----------
    checkpoint_dir:
        Directory in which ``ckpt.pt`` (and its temporary file) live.
    model, optimizer, sampler, transform:
        The four mandatory resumable components.
    extra:
        Additional objects implementing the :class:`Stateful` protocol,
        stored under the given key.
    checkpoint_every_steps:
        Optional expected save cadence. When given, it is validated
        against the epoch length and ``max_replay_fraction`` up front,
        and used by :meth:`maybe_save`.
    batch_size:
        Optional training batch size. When provided, replay fractions are
        computed in optimizer steps per epoch; otherwise in raw samples.
    max_replay_fraction:
        Hard ceiling on the fraction of one epoch that may be replayed
        after a crash. The worst-case replay equals the checkpoint
        cadence; loading a checkpoint whose cadence would exceed the
        budget raises :class:`ReplayBudgetExceeded`.
    """

    FILENAME = "ckpt.pt"

    def __init__(
        self,
        checkpoint_dir: str | os.PathLike[str],
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        sampler: Stateful,
        transform: Stateful,
        extra: dict[str, Stateful] | None = None,
        checkpoint_every_steps: int | None = None,
        batch_size: int | None = None,
        max_replay_fraction: float = 0.10,
    ) -> None:
        if not 0.0 < max_replay_fraction <= 1.0:
            raise ValueError("max_replay_fraction must be within (0, 1]")
        self.dir = Path(checkpoint_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / self.FILENAME
        self.model = model
        self.optimizer = optimizer
        self.sampler = sampler
        self.transform = transform
        self.extra = dict(extra or {})
        self.batch_size = int(batch_size) if batch_size is not None else None
        self.checkpoint_every_steps = (
            int(checkpoint_every_steps)
            if checkpoint_every_steps is not None
            else None
        )
        self.max_replay_fraction = float(max_replay_fraction)
        self.last_load_seconds: float | None = None
        self.last_replay_fraction: float | None = None
        self._last_saved_step: int | None = None
        self._cadence_steps: int | None = None
        if self.checkpoint_every_steps is not None:
            self._validate_cadence(self.checkpoint_every_steps)

    def _epoch_length(self) -> int:
        if self.batch_size is not None:
            step_progress = getattr(self.sampler, "step_progress", None)
            if step_progress is not None:
                _, steps_per_epoch = step_progress(self.batch_size)
                return steps_per_epoch
        progress = getattr(self.sampler, "progress", None)
        if progress is not None:
            _, epoch_length = progress()
            return epoch_length
        length = getattr(self.sampler, "num_samples", None)
        return int(length) if length is not None else 0

    def _validate_cadence(self, cadence: int) -> None:
        epoch_length = self._epoch_length()
        if epoch_length == 0:
            return
        fraction = cadence / epoch_length
        if fraction > self.max_replay_fraction:
            raise ReplayBudgetExceeded(fraction, self.max_replay_fraction)

    def worst_case_replay_fraction(self, cadence: int | None = None) -> float:
        """Upper bound on replayed samples as a fraction of one epoch."""
        epoch_length = self._epoch_length()
        if epoch_length == 0:
            return 0.0
        if cadence is None:
            cadence = (
                self._cadence_steps
                if self._cadence_steps is not None
                else (
                    self.checkpoint_every_steps
                    if self.checkpoint_every_steps is not None
                    else 0
                )
            )
        return int(cadence) / epoch_length

    def maybe_save(self, global_step: int) -> Path | None:
        """Save when ``global_step`` hits the configured cadence boundary."""
        if self.checkpoint_every_steps is None:
            raise ValueError("checkpoint_every_steps was not configured")
        if global_step > 0 and global_step % self.checkpoint_every_steps == 0:
            return self.save(global_step)
        return None

    def _bundle(self, global_step: int) -> dict[str, Any]:
        bundle = {
            "version": 1,
            "global_step": int(global_step),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "sampler": self.sampler.state_dict(),
            "transform": self.transform.state_dict(),
            "rng": capture_rng_state(),
            "extra": {key: obj.state_dict() for key, obj in self.extra.items()},
        }
        return bundle

    def save(self, global_step: int) -> Path:
        """Atomically write a checkpoint and return its path."""
        if self.checkpoint_every_steps is not None:
            self._cadence_steps = self.checkpoint_every_steps
        elif self._last_saved_step is None:
            self._cadence_steps = int(global_step)
        else:
            self._cadence_steps = int(global_step) - self._last_saved_step
        self._last_saved_step = int(global_step)
        self._validate_cadence(self._cadence_steps)
        bundle = self._bundle(global_step)
        bundle["cadence_steps"] = self._cadence_steps
        fd, tmp_name = tempfile.mkstemp(
            prefix=".ckpt-", suffix=".tmp", dir=str(self.dir)
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with open(tmp_path, "wb") as handle:
                torch.save(bundle, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.path)
            self._fsync_dir()
        finally:
            tmp_path.unlink(missing_ok=True)
        return self.path

    def _fsync_dir(self) -> None:
        try:
            fd = os.open(str(self.dir), os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def exists(self) -> bool:
        return self.path.is_file()

    def load(self, map_location: Any = "cpu") -> dict[str, Any]:
        """Restore every component and return checkpoint metadata.

        Returns a dict with ``global_step``, ``replay_fraction``,
        ``load_seconds`` and ``path``. Raises
        :class:`ReplayBudgetExceeded` when the checkpoint would force
        replaying more than ``max_replay_fraction`` of one epoch.
        """
        if not self.exists():
            raise FileNotFoundError(f"no checkpoint at {self.path}")
        start = time.perf_counter()
        bundle = torch.load(
            self.path, map_location=map_location, weights_only=False
        )
        self.model.load_state_dict(bundle["model"])
        self.optimizer.load_state_dict(bundle["optimizer"])
        self.sampler.load_state_dict(bundle["sampler"])
        self.transform.load_state_dict(bundle["transform"])
        restore_rng_state(bundle["rng"])
        for key, obj in self.extra.items():
            obj.load_state_dict(bundle["extra"][key])
        elapsed = time.perf_counter() - start

        replay_fraction = self._replay_fraction(bundle)
        if replay_fraction > self.max_replay_fraction:
            raise ReplayBudgetExceeded(
                replay_fraction, self.max_replay_fraction
            )
        self.last_load_seconds = elapsed
        self.last_replay_fraction = replay_fraction
        return {
            "global_step": bundle["global_step"],
            "replay_fraction": replay_fraction,
            "load_seconds": elapsed,
            "path": str(self.path),
        }

    def _replay_fraction(self, bundle: dict[str, Any]) -> float:
        """Worst-case fraction of an epoch replayed after a crash.

        A crash can only discard work done after the latest checkpoint,
        so at most one checkpoint cadence is redrawn. Exact sampler
        continuation means a clean resume itself redraws nothing.
        """
        epoch_length = self._epoch_length()
        if epoch_length == 0:
            return 0.0
        cadence = bundle.get("cadence_steps")
        if cadence is None:
            return 0.0
        return int(cadence) / epoch_length


class ReplayBudgetExceeded(RuntimeError):
    """Raised when a checkpoint requires more replay than the budget."""

    def __init__(self, actual: float, budget: float) -> None:
        super().__init__(
            f"replay fraction {actual:.4f} exceeds budget {budget:.4f}; "
            "checkpoint cadence must be increased"
        )
        self.actual = actual
        self.budget = budget
