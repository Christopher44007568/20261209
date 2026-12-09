"""Recursive runtime byte accounting for the standard-library-only implementation."""

from __future__ import annotations

import sys
from array import array
from collections.abc import Mapping
from typing import Any

_SCALAR_TYPES = (int, float, bool, type(None))


def deep_bytes(value: Any, seen: set[int] | None = None) -> int:
    """Return an approximate live footprint, including Python scalar objects.

    ``array.array`` buffers already include their packed numeric storage in
    ``sys.getsizeof``.  Nested Python lists contain distinct float objects, so
    those scalar objects are traversed explicitly.
    """

    if seen is None:
        seen = set()
    value_id = id(value)
    if value_id in seen:
        return 0
    seen.add(value_id)

    if isinstance(value, array):
        return sys.getsizeof(value)
    if isinstance(value, (str, bytes, bytearray, memoryview)):
        return sys.getsizeof(value)
    if isinstance(value, _SCALAR_TYPES):
        return sys.getsizeof(value)
    if isinstance(value, Mapping):
        total = sys.getsizeof(value)
        for item in value.values():
            total += deep_bytes(item, seen)
        return total
    if isinstance(value, (list, tuple, set, frozenset)):
        total = sys.getsizeof(value)
        for item in value:
            total += deep_bytes(item, seen)
        return total

    total = sys.getsizeof(value)
    slots = getattr(type(value), "__slots__", ())
    if isinstance(slots, str):
        slots = (slots,)
    for slot_name in slots:
        if hasattr(value, slot_name):
            total += deep_bytes(getattr(value, slot_name), seen)
    instance_dict = getattr(value, "__dict__", None)
    if isinstance(instance_dict, dict):
        total += deep_bytes(instance_dict, seen)
    return total
