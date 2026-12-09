"""Exact recomputation accounting.

Two quantities are kept separate:

* ``segment_replays_completed`` counts checkpoint intervals fully replayed;
* ``layer_replays_completed`` counts individual layer forwards actually rerun.

Planned values are never substituted for executed values.  A cancellation
inside a segment leaves that segment marked started-but-incomplete and only
counts layers that were already executed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .errors import CancellationRequested


@dataclass
class CancellationToken:
    """Cooperative cancellation token safe to share with a runner."""

    _requested: bool = False

    def request(self) -> None:
        self._requested = True

    @property
    def requested(self) -> bool:
        return self._requested

    def check(self, message: str = "training step cancelled") -> None:
        if self._requested:
            raise CancellationRequested(message)


def as_cancel_callable(cancel: Any | None) -> Any:
    if cancel is None:
        return None
    if isinstance(cancel, CancellationToken):
        return cancel.requested
    if callable(cancel):
        return cancel
    raise TypeError("cancel must be a callable or CancellationToken")


@dataclass
class RecomputeCounters:
    """Per-step and cumulative recomputation ledger."""

    step: int = 0
    mode: str = "save_all"
    window_size: int = 1
    layers: int = 0
    planned_segments: int = 0
    planned_layer_replays: int = 0
    saved_boundaries: int = 0
    segment_replays_started: int = 0
    segment_replays_completed: int = 0
    layer_replays_completed: int = 0
    boundary_checkpoints_used: int = 0
    cancellation_requests: int = 0
    canceled: bool = False
    canceled_after_segment: int | None = None
    canceled_after_layer: int | None = None
    events: list[dict[str, Any]] = field(default_factory=list)

    def record_plan(self, plan: Any, step: int) -> None:
        self.step = step
        self.mode = plan.mode
        self.window_size = plan.window
        self.layers = plan.layers
        self.planned_segments = len(plan.segments)
        self.planned_layer_replays = plan.planned_layer_replays
        self.saved_boundaries = len(plan.boundaries)
        self.boundary_checkpoints_used = len(plan.boundaries)
        self.events.append(
            {
                "type": "plan",
                "step": step,
                "mode": plan.mode,
                "window": plan.window,
                "boundaries": list(plan.boundaries),
                "segments": [list(segment) for segment in plan.segments],
            }
        )

    def start_segment(self, index: int, start: int, end: int) -> None:
        self.segment_replays_started += 1
        self.events.append(
            {"type": "segment_start", "index": index, "start": start, "end": end}
        )

    def complete_layer(self, layer_index: int) -> None:
        self.layer_replays_completed += 1
        self.events.append({"type": "layer_replayed", "layer": layer_index})

    def complete_segment(self, index: int, start: int, end: int) -> None:
        self.segment_replays_completed += 1
        self.events.append(
            {
                "type": "segment_complete",
                "index": index,
                "start": start,
                "end": end,
                "layers": end - start,
            }
        )

    def mark_canceled(self, segment_index: int | None, layer_index: int | None) -> None:
        self.canceled = True
        self.cancellation_requests += 1
        self.canceled_after_segment = segment_index
        self.canceled_after_layer = layer_index
        self.events.append(
            {
                "type": "cancel",
                "segment": segment_index,
                "layer": layer_index,
                "completed_segments": self.segment_replays_completed,
                "completed_layers": self.layer_replays_completed,
            }
        )

    def summary(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "mode": self.mode,
            "window_size": self.window_size,
            "layers": self.layers,
            "planned_segments": self.planned_segments,
            "planned_layer_replays": self.planned_layer_replays,
            "saved_boundaries": self.saved_boundaries,
            "segment_replays_started": self.segment_replays_started,
            "segment_replays_completed": self.segment_replays_completed,
            "layer_replays_completed": self.layer_replays_completed,
            "boundary_checkpoints_used": self.boundary_checkpoints_used,
            "cancellation_requests": self.cancellation_requests,
            "canceled": self.canceled,
            "canceled_after_segment": self.canceled_after_segment,
            "canceled_after_layer": self.canceled_after_layer,
        }

    def cumulative_summary(self) -> dict[str, int | bool]:
        return {
            "steps": 1 if self.events else 0,
            "segment_replays_started": self.segment_replays_started,
            "segment_replays_completed": self.segment_replays_completed,
            "layer_replays_completed": self.layer_replays_completed,
            "cancellation_requests": self.cancellation_requests,
        }
