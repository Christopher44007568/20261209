"""Deterministic interleaved workload used by tests and the benchmark."""

from __future__ import annotations

import json
import random
from collections import deque
from dataclasses import dataclass
from typing import Any, Hashable

from toolstream import Fragment


Finish = tuple[str, Hashable]


@dataclass(frozen=True, slots=True)
class CallSpec:
    slot: int
    id: str
    name: str
    arguments: dict[str, Any]


def make_calls(count: int, generation: int = 0) -> list[CallSpec]:
    """Create calls whose ids and payloads cannot be confused with each other."""
    calls = []
    for slot in range(count):
        marker = generation * 10_000 + slot
        calls.append(
            CallSpec(
                slot=slot,
                id=f"call_{generation:03d}_{slot:02d}",
                name=("lookup_weather" if slot % 2 else "translate_text"),
                arguments={
                    "marker": marker,
                    "text": f"值-{marker}-😀",
                    "options": {"limit": slot + 1, "exact": True},
                },
            )
        )
    return calls


def make_events(
    calls: list[CallSpec], *, seed: int = 0
) -> list[Fragment | Finish]:
    """Split every field at every character while preserving each stream's order."""
    rng = random.Random(seed)
    queues: dict[Hashable, deque[Fragment]] = {}
    for call in calls:
        fragments: deque[Fragment] = deque()
        for field in ("id", "name", "arguments"):
            value: str
            if field == "arguments":
                value = json.dumps(
                    call.arguments, ensure_ascii=False, separators=(",", ":")
                )
            else:
                value = getattr(call, field)
            fragments.extend(Fragment(call.slot, field, char) for char in value)
        queues[call.slot] = fragments

    events: list[Fragment | Finish] = []
    active_slots = list(queues)
    while active_slots:
        slot = rng.choice(active_slots)
        queue = queues[slot]
        events.append(queue.popleft())
        if not queue:
            events.append(("finish", slot))
            active_slots.remove(slot)
    return events
