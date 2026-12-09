"""The unified training-step scheduler state machine."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from .accumulation import AccumulationRule
from .events import ListEventSink, ScheduleEvent, StepEvent
from .schedule import ScheduleConfig
from .vectors import add_into, scaled


class TrainingCancelled(RuntimeError):
    """Raised when a cooperative cancellation is observed."""


class CancellationToken:
    """Thread-safe cooperative cancellation flag."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self.reason = ""

    def cancel(self, reason: str = "training cancelled") -> None:
        self.reason = reason
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise TrainingCancelled(self.reason or "training cancelled")


@dataclass(frozen=True)
class MicroBatchResult:
    """One completed dynamic micro-batch contribution.

    ``gradient`` is the *sum* of sample gradients in this micro-batch.  The
    scheduler normalizes the complete window by its total sample count once.
    """

    sequence_id: int
    sample_count: int
    gradient: Sequence[float]
    worker_id: Optional[int] = None


@dataclass(frozen=True)
class StepOutcome:
    stepped: bool
    update_number: Optional[int]
    tail: bool
    microbatches: int
    samples: int
    lr: Optional[float]
    weight_decay: Optional[float]
    schedule_events: tuple[ScheduleEvent, ...]
    empty_window: bool = False


class StepScheduler:
    """Owns accumulation boundaries and hyperparameter trigger points.

    The scheduler never merges two optimizer updates and never discards a
    non-empty final window.  Checkpoint state is O(parameter dimension plus a
    fixed number of counters); event history lives in the supplied sink.
    """

    def __init__(
        self,
        config: ScheduleConfig,
        rule: AccumulationRule,
        optimizer: Any,
        event_sink: Optional[ListEventSink] = None,
        cancel_token: Optional[CancellationToken] = None,
        time_fn: Any = time.perf_counter_ns,
    ) -> None:
        self.config = config
        self.rule = rule
        self.optimizer = optimizer
        self.event_sink = event_sink or ListEventSink()
        self.cancel_token = cancel_token or CancellationToken()
        self._time_ns = time_fn

        self.completed_updates = 0
        self.processed_microbatches = 0
        self.processed_samples = 0
        self.pending_microbatches = 0
        self.pending_samples = 0
        self.lr_cursor = 0
        self.wd_cursor = 0
        self.current_lr = config.initial_lr
        self.current_weight_decay = config.initial_weight_decay
        self.closed = False
        self.empty_windows = 0
        self._pending_grad: Optional[List[float]] = None
        self._bookkeeping_ns = 0

    @property
    def bookkeeping_seconds(self) -> float:
        return self._bookkeeping_ns / 1_000_000_000.0

    @contextmanager
    def _bookkeeping_scope(self):
        started = self._time_ns()
        try:
            yield
        finally:
            self._bookkeeping_ns += self._time_ns() - started

    def cancel(self, reason: str = "training cancelled") -> None:
        self.cancel_token.cancel(reason)

    def _vector_size(self) -> int:
        parameters = getattr(self.optimizer, "parameters", None)
        if parameters is None:
            raise TypeError("optimizer must expose a parameters list")
        return len(parameters)

    def _ensure_pending_vector(self, gradient_length: int) -> None:
        expected = self._vector_size()
        if gradient_length != expected:
            raise ValueError(
                f"gradient length {gradient_length} != parameter length {expected}"
            )
        if self._pending_grad is None:
            self._pending_grad = [0.0] * expected

    def _plan_schedule(self, next_update_number: int):
        lr_cursor = self.lr_cursor
        wd_cursor = self.wd_cursor
        events: List[ScheduleEvent] = []

        while (
            lr_cursor < len(self.config.lr_milestones)
            and self.config.lr_milestones[lr_cursor] <= next_update_number
        ):
            milestone = self.config.lr_milestones[lr_cursor]
            lr_cursor += 1
            new_lr = self.config.lr_at_update(next_update_number)
            events.append(
                ScheduleEvent(
                    kind="lr_decay",
                    update_number=next_update_number,
                    milestone=milestone,
                    old_value=self.current_lr,
                    new_value=new_lr,
                    trigger_count=lr_cursor,
                )
            )

        while (
            wd_cursor < len(self.config.wd_milestones)
            and self.config.wd_milestones[wd_cursor] <= next_update_number
        ):
            milestone = self.config.wd_milestones[wd_cursor]
            wd_cursor += 1
            new_wd = self.config.weight_decay_at_update(next_update_number)
            events.append(
                ScheduleEvent(
                    kind="wd_decay",
                    update_number=next_update_number,
                    milestone=milestone,
                    old_value=self.current_weight_decay,
                    new_value=new_wd,
                    trigger_count=wd_cursor,
                )
            )

        lr_value = self.config.lr_at_update(next_update_number)
        wd_value = self.config.weight_decay_at_update(next_update_number)
        return lr_cursor, wd_cursor, lr_value, wd_value, tuple(events)

    def record(self, batch: MicroBatchResult) -> StepOutcome:
        """Add one micro-batch and perform an update at a boundary."""
        self.cancel_token.raise_if_cancelled()
        if self.closed:
            raise RuntimeError("scheduler is closed; call a new scheduler for another run")

        sample_count = int(batch.sample_count)
        if sample_count < 0:
            raise ValueError("sample_count must be >= 0")
        self._ensure_pending_vector(len(batch.gradient))
        assert self._pending_grad is not None

        add_into(self._pending_grad, batch.gradient)
        self.pending_microbatches += 1
        self.pending_samples += sample_count
        self.processed_microbatches += 1
        self.processed_samples += sample_count

        with self._bookkeeping_scope():
            boundary = self.rule.is_boundary(
                self.pending_microbatches, self.pending_samples
            )

        if not boundary:
            return StepOutcome(
                stepped=False,
                update_number=None,
                tail=False,
                microbatches=self.pending_microbatches,
                samples=self.pending_samples,
                lr=self.current_lr,
                weight_decay=self.current_weight_decay,
                schedule_events=(),
            )

        if self.pending_samples == 0:
            self._reset_window()
            self.empty_windows += 1
            return StepOutcome(
                stepped=False,
                update_number=None,
                tail=False,
                microbatches=0,
                samples=0,
                lr=self.current_lr,
                weight_decay=self.current_weight_decay,
                schedule_events=(),
                empty_window=True,
            )

        return self._step_window(tail=False)

    def _reset_window(self) -> None:
        self.pending_microbatches = 0
        self.pending_samples = 0
        if self._pending_grad is not None:
            for index in range(len(self._pending_grad)):
                self._pending_grad[index] = 0.0

    def _step_window(self, tail: bool) -> StepOutcome:
        next_update_number = self.completed_updates + 1
        pending_microbatches = self.pending_microbatches
        pending_samples = self.pending_samples
        pending_gradient = self._pending_grad
        if pending_gradient is None or pending_samples <= 0:
            raise RuntimeError("cannot step an empty accumulation window")

        with self._bookkeeping_scope():
            (
                lr_cursor,
                wd_cursor,
                next_lr,
                next_wd,
                schedule_events,
            ) = self._plan_schedule(next_update_number)

        average_gradient = scaled(pending_gradient, 1.0 / pending_samples)
        context = {
            "update_number": next_update_number,
            "tail": tail,
            "microbatches": pending_microbatches,
            "samples": pending_samples,
        }
        self.optimizer.step(
            average_gradient,
            lr=next_lr,
            weight_decay=next_wd,
            update_number=next_update_number,
        )

        # Commit scheduler state only after the user update succeeds.
        self.completed_updates = next_update_number
        self.lr_cursor = lr_cursor
        self.wd_cursor = wd_cursor
        self.current_lr = next_lr
        self.current_weight_decay = next_wd
        self._reset_window()

        for event in schedule_events:
            self.event_sink.emit(event)
        self.event_sink.emit(
            StepEvent(
                update_number=next_update_number,
                lr=next_lr,
                weight_decay=next_wd,
                microbatches=pending_microbatches,
                samples=pending_samples,
                tail=tail,
            )
        )

        return StepOutcome(
            stepped=True,
            update_number=next_update_number,
            tail=tail,
            microbatches=pending_microbatches,
            samples=pending_samples,
            lr=next_lr,
            weight_decay=next_wd,
            schedule_events=schedule_events,
        )

    def finish(self) -> Optional[StepOutcome]:
        """Flush a non-empty incomplete final window exactly once."""
        if self.closed:
            return None
        if self.pending_microbatches == 0:
            self.closed = True
            return None
        if self.pending_samples == 0:
            self._reset_window()
            self.empty_windows += 1
            self.closed = True
            return None
        outcome = self._step_window(tail=True)
        self.closed = True
        return outcome

    def state_dict(self) -> Dict[str, Any]:
        return {
            "format": "step-scheduler-state",
            "version": 1,
            "config": {
                "initial_lr": self.config.initial_lr,
                "lr_milestones": list(self.config.lr_milestones),
                "lr_decay_factor": self.config.lr_decay_factor,
                "lr_min": self.config.lr_min,
                "initial_weight_decay": self.config.initial_weight_decay,
                "wd_milestones": list(self.config.wd_milestones),
                "wd_decay_factor": self.config.wd_decay_factor,
                "wd_min": self.config.wd_min,
            },
            "rule": {
                "mode": self.rule.mode,
                "limit": self.rule.limit,
            },
            "completed_updates": self.completed_updates,
            "processed_microbatches": self.processed_microbatches,
            "processed_samples": self.processed_samples,
            "pending_microbatches": self.pending_microbatches,
            "pending_samples": self.pending_samples,
            "lr_cursor": self.lr_cursor,
            "wd_cursor": self.wd_cursor,
            "current_lr": self.current_lr,
            "current_weight_decay": self.current_weight_decay,
            "closed": self.closed,
            "empty_windows": self.empty_windows,
            "pending_gradients": list(self._pending_grad or []),
            "bookkeeping_ns": self._bookkeeping_ns,
        }

    def restore_state(self, state: Dict[str, Any]) -> None:
        """Restore this scheduler from a state dictionary in place."""
        if state.get("format") != "step-scheduler-state":
            raise ValueError("invalid scheduler checkpoint format")
        if int(state.get("version", 0)) != 1:
            raise ValueError("unsupported scheduler checkpoint version")

        self.completed_updates = int(state["completed_updates"])
        self.processed_microbatches = int(state["processed_microbatches"])
        self.processed_samples = int(state["processed_samples"])
        self.pending_microbatches = int(state["pending_microbatches"])
        self.pending_samples = int(state["pending_samples"])
        self.lr_cursor = int(state["lr_cursor"])
        self.wd_cursor = int(state["wd_cursor"])
        self.current_lr = float(state["current_lr"])
        self.current_weight_decay = float(state["current_weight_decay"])
        self.closed = bool(state["closed"])
        self.empty_windows = int(state.get("empty_windows", 0))
        self._bookkeeping_ns = int(state.get("bookkeeping_ns", 0))
        pending = [float(value) for value in state.get("pending_gradients", [])]
        expected = self._vector_size()
        if pending and len(pending) != expected:
            raise ValueError("checkpoint pending gradient length does not match parameters")
        if not pending:
            pending = [0.0] * expected
        self._pending_grad = pending

    @classmethod
    def from_state(
        cls,
        state: Dict[str, Any],
        optimizer: Any,
        event_sink: Optional[ListEventSink] = None,
        cancel_token: Optional[CancellationToken] = None,
    ) -> "StepScheduler":
        if state.get("format") != "step-scheduler-state":
            raise ValueError("invalid scheduler checkpoint format")
        config = ScheduleConfig(**state["config"])
        rule = AccumulationRule(**state["rule"])
        scheduler = cls(
            config=config,
            rule=rule,
            optimizer=optimizer,
            event_sink=event_sink,
            cancel_token=cancel_token,
        )
        scheduler.restore_state(state)
        return scheduler
