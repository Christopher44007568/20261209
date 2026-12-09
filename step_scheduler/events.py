"""Typed events used to verify decay and update ordering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Protocol


@dataclass(frozen=True)
class ScheduleEvent:
    """A learning-rate or weight-decay milestone crossed before an update."""

    kind: str
    update_number: int
    milestone: int
    old_value: float
    new_value: float
    trigger_count: int


@dataclass(frozen=True)
class StepEvent:
    """One executed optimizer update and the boundary it closed."""

    update_number: int
    lr: float
    weight_decay: float
    microbatches: int
    samples: int
    tail: bool


class EventSink(Protocol):
    def emit(self, event: object) -> None: ...


class ListEventSink:
    """Collects events without making scheduler state grow with history."""

    def __init__(self) -> None:
        self.events: List[object] = []

    def emit(self, event: object) -> None:
        self.events.append(event)

    def schedule_events(self, kind: str | None = None) -> List[ScheduleEvent]:
        return [
            event
            for event in self.events
            if isinstance(event, ScheduleEvent)
            and (kind is None or event.kind == kind)
        ]

    def step_events(self) -> List[StepEvent]:
        return [event for event in self.events if isinstance(event, StepEvent)]

    def decay_points(self) -> List[tuple[str, int, int, float]]:
        return [
            (event.kind, event.update_number, event.milestone, event.new_value)
            for event in self.schedule_events()
        ]
