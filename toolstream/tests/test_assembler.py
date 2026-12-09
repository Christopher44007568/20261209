from __future__ import annotations

import gc
import json
import random
import tracemalloc
import unittest
from typing import Any

from toolstream import (
    ArgumentsError,
    AssemblyError,
    Fragment,
    IncompleteCallError,
    InvalidFragmentError,
    ToolCallAssembler,
    UnknownSlotError,
)


def _fragment_events(call: dict[str, Any], rng: random.Random) -> list[Fragment]:
    events: list[Fragment] = []
    for field in ("id", "name", "arguments"):
        value = call[field]
        if field == "arguments":
            value = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        offset = 0
        while offset < len(value):
            size = rng.randint(1, 4)
            events.append(Fragment(call["slot"], field, value[offset : offset + size]))
            offset += size
    return events


def _events_with_earliest_finishes(
    calls: list[dict[str, Any]], rng: random.Random
) -> list[Fragment | tuple[str, Any]]:
    events: list[Fragment | tuple[str, Any]] = []
    queues = {call["slot"]: _fragment_events(call, rng) for call in calls}
    active_slots = list(queues)
    while active_slots:
        slot = rng.choice(active_slots)
        events.append(queues[slot].pop(0))
        if not queues[slot]:
            events.append(("finish", slot))
            active_slots.remove(slot)
    return events


class AssemblerTests(unittest.TestCase):
    def test_interleaved_fragments_are_routed_by_slot(self) -> None:
        assembler = ToolCallAssembler()
        fragments = [
            Fragment(3, "arguments", '{"lang":"zh'),
            Fragment(1, "id", "call_"),
            Fragment(3, "name", "trans"),
            Fragment(1, "arguments", '{"q":"'),
            Fragment(3, "id", "c_3"),
            Fragment(1, "name", "search"),
            Fragment(3, "arguments", '-CN"}'),
            Fragment(1, "arguments", 'abc"}'),
            Fragment(1, "id", "one"),
        ]
        for fragment in fragments:
            assembler.feed_fragment(fragment)

        calls = assembler.finish_all()
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            {call.id: (call.name, call.arguments) for call in calls},
            {
                "call_one": ("search", {"q": "abc"}),
                "c_3": ("trans", {"lang": "zh-CN"}),
            },
        )
        self.assertEqual(len(assembler), 0)

    def test_random_character_splits_never_mix_calls(self) -> None:
        for seed in range(40):
            rng = random.Random(seed)
            slots = list(range(20))
            calls = [
                {
                    "slot": slot,
                    "id": f"call_{seed:02d}_{slot:02d}",
                    "name": ("get_weather" if slot % 2 else "translate_text"),
                    "arguments": {
                        "slot": slot,
                        "text": f"值-{slot}-😀-\\\"",
                        "nested": {"ok": True, "items": [slot, slot + 1]},
                    },
                }
                for slot in slots
            ]
            events = _events_with_earliest_finishes(calls, rng)
            assembler = ToolCallAssembler()
            completed: dict[Any, Any] = {}

            for event in events:
                if isinstance(event, Fragment):
                    assembler.feed_fragment(event)
                else:
                    _, slot = event
                    call = assembler.finish(slot)
                    completed[call.slot] = call

            self.assertEqual(len(assembler), 0)
            self.assertEqual(set(completed), set(slots))
            for expected in calls:
                actual = completed[expected["slot"]]
                self.assertEqual(actual.id, expected["id"])
                self.assertEqual(actual.name, expected["name"])
                self.assertEqual(actual.arguments, expected["arguments"])

    def test_arguments_may_arrive_before_id_and_name(self) -> None:
        assembler = ToolCallAssembler()
        assembler.feed("s", "arguments", '{"x":1}')
        assembler.feed("s", "name", "f")
        assembler.feed("s", "id", "i")
        call = assembler.finish("s")
        self.assertEqual((call.id, call.name, call.arguments), ("i", "f", {"x": 1}))
        self.assertEqual(call.arguments_text, '{"x":1}')

    def test_empty_fragments_and_empty_text_are_allowed(self) -> None:
        assembler = ToolCallAssembler()
        assembler.feed(0, "id", "")
        assembler.feed(0, "id", "call_a")
        assembler.feed(0, "name", "")
        assembler.feed(0, "name", "ping")
        assembler.feed(0, "arguments", "")
        call = assembler.finish(0)
        self.assertEqual(call.arguments, {})

    def test_invalid_json_keeps_the_call_active_for_retry(self) -> None:
        assembler = ToolCallAssembler()
        assembler.feed(7, "id", "call_7")
        assembler.feed(7, "name", "f")
        assembler.feed(7, "arguments", '{"x":')
        with self.assertRaises(ArgumentsError):
            assembler.finish(7)
        self.assertIn(7, assembler.active_slots)
        assembler.feed(7, "arguments", "2}")
        self.assertEqual(assembler.finish(7).arguments, {"x": 2})

    def test_incomplete_calls_are_rejected_without_losing_other_calls(self) -> None:
        assembler = ToolCallAssembler()
        assembler.feed(1, "id", "one")
        assembler.feed(1, "name", "f")
        assembler.feed(2, "name", "g")
        with self.assertRaises(IncompleteCallError):
            assembler.finish_all()
        self.assertEqual(assembler.active_slots, (1, 2))
        assembler.feed(2, "id", "two")
        self.assertEqual(len(assembler.finish_all()), 2)

    def test_invalid_fragments_and_slots_are_clear_errors(self) -> None:
        assembler = ToolCallAssembler()
        with self.assertRaises(InvalidFragmentError):
            assembler.feed(0, "unknown", "x")
        with self.assertRaises(InvalidFragmentError):
            assembler.feed(0, "id", b"x")  # type: ignore[arg-type]
        with self.assertRaises(InvalidFragmentError):
            assembler.feed([], "id", "x")
        with self.assertRaises(UnknownSlotError):
            assembler.finish(42)
        with self.assertRaises(UnknownSlotError):
            assembler.discard(42)

    def test_discard_and_lifecycle_release_all_buffers(self) -> None:
        assembler = ToolCallAssembler()
        assembler.feed(0, "arguments", "{" * 100)
        assembler.feed(1, "arguments", "{" * 100)
        assembler.discard(0)
        assembler.discard_all()
        self.assertEqual(len(assembler), 0)

        with assembler:
            assembler.feed(0, "id", "id")
            assembler.feed(0, "name", "name")
        self.assertTrue(assembler.closed)
        self.assertEqual(assembler.active_slots, ())
        with self.assertRaises(AssemblyError):
            assembler.feed(0, "id", "late")

    def test_completed_buffers_do_not_accumulate(self) -> None:
        assembler = ToolCallAssembler()
        for slot in range(1000):
            assembler.feed(slot, "id", f"id_{slot}")
            assembler.feed(slot, "name", "noop")
            assembler.feed(slot, "arguments", "{}")
            call = assembler.finish(slot)
            self.assertEqual(call.slot, slot)
            self.assertEqual(len(assembler), 0)

    def test_completed_history_does_not_retain_memory(self) -> None:
        assembler = ToolCallAssembler()
        for slot in range(100):
            assembler.feed(slot, "id", f"id_{slot}")
            assembler.feed(slot, "name", "noop")
            assembler.feed(slot, "arguments", "{}")
            assembler.finish(slot)

        gc.collect()
        tracemalloc.start()
        try:
            for slot in range(2000):
                assembler.feed(slot, "id", f"id_{slot}")
                assembler.feed(slot, "name", "noop")
                assembler.feed(slot, "arguments", "{}")
                assembler.finish(slot)
            gc.collect()
            current, _ = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        self.assertEqual(len(assembler), 0)
        self.assertLess(current, 64 * 1024)


if __name__ == "__main__":
    unittest.main()
