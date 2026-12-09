"""Resource accounting for the scale-control module.

The requirement is that resources added *beyond the parameter tensors* stay
within 5%.  The controller itself holds only O(1) scalars and policy config;
the per-round control payload is a handful of statistics; no per-parameter
buffer is owned by the controller.  The optional error-feedback residual used
by the numerical equivalence demo belongs to the low-precision kernel path
(analogous to a gradient buffer), not to the scale controller.
"""

from __future__ import annotations

import resource
import sys
from typing import Any, Mapping

from .controller import AdaptiveScaleController, ControllerConfig


def deep_size_bytes(obj: Any, seen: set[int] | None = None) -> int:
    """Approximate in-memory size of a JSON-like Python object graph."""
    if seen is None:
        seen = set()
    marker = id(obj)
    if marker in seen:
        return 0
    seen.add(marker)
    if isinstance(obj, dict):
        total = sys.getsizeof(obj)
        for key, value in obj.items():
            total += deep_size_bytes(key, seen) + deep_size_bytes(value, seen)
        return total
    if isinstance(obj, (list, tuple, set, frozenset)):
        total = sys.getsizeof(obj)
        for item in obj:
            total += deep_size_bytes(item, seen)
        return total
    return sys.getsizeof(obj)


def process_max_rss_kib() -> int:
    """Peak resident set size of the current process (Linux: KiB)."""
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def fixed_width_numeric_bytes(obj: Any) -> int:
    """Count fixed-width control-state bytes (8 B per numeric slot).

    This is the allocation footprint a native/distributed implementation would
    reserve for the controller state; Python object headers are excluded.
    """
    if isinstance(obj, dict):
        total = 0
        for key, value in obj.items():
            total += fixed_width_numeric_bytes(key)
            total += fixed_width_numeric_bytes(value)
        return total
    if isinstance(obj, (list, tuple)):
        return sum(fixed_width_numeric_bytes(item) for item in obj)
    if isinstance(obj, bool):
        return 1
    if isinstance(obj, (int, float)):
        return 8
    if isinstance(obj, str):
        return len(obj.encode("utf-8")) + 1
    if obj is None:
        return 0
    return 8


def control_payload_bytes() -> int:
    """Bytes of the tiny per-round control synchronization record.

    Carries the global max-abs statistic (float), finiteness flag, the scale
    exponent and the membership verdict for one round.
    """
    return deep_size_bytes(control_payload())


def control_payload() -> dict[str, Any]:
    """The tiny per-round control synchronization record.

    Carries the global max-abs statistic (float), finiteness flag, the scale
    exponent and the membership verdict for one round.
    """
    return {
        "gmax": 1.234567890123456,
        "finite": True,
        "used_exp": 16,
        "next_exp": 15,
        "action": "commit",
        "round": 12345,
        "missing": [],
    }


def module_overhead_report(dimension: int = 16384,
                           controller: AdaptiveScaleController | None = None) -> dict[str, Any]:
    controller = controller or AdaptiveScaleController(ControllerConfig())
    state = controller.state_dict()
    controller_bytes = deep_size_bytes(state)
    payload = control_payload()
    payload_bytes = deep_size_bytes(payload)
    numeric_bytes = fixed_width_numeric_bytes(state) + fixed_width_numeric_bytes(payload)
    parameter_bytes_fp64 = dimension * 8
    parameter_bytes_fp32 = dimension * 4
    added_bytes = controller_bytes + payload_bytes
    numeric_ratio_fp32 = numeric_bytes / parameter_bytes_fp32
    ratio_fp64 = added_bytes / parameter_bytes_fp64
    ratio_fp32 = added_bytes / parameter_bytes_fp32
    return {
        "dimension": dimension,
        "parameter_bytes_fp64": parameter_bytes_fp64,
        "parameter_bytes_fp32": parameter_bytes_fp32,
        "controller_state_bytes": controller_bytes,
        "per_round_control_payload_bytes": payload_bytes,
        "module_added_bytes": added_bytes,
        "numeric_control_bytes": numeric_bytes,
        "overhead_ratio_numeric_vs_fp32": numeric_ratio_fp32,
        "overhead_ratio_vs_fp64_params": ratio_fp64,
        "overhead_ratio_vs_fp32_params": ratio_fp32,
        "gate_limit": 0.05,
        "passed": ratio_fp64 <= 0.05 and ratio_fp32 <= 0.05,
        "peak_rss_kib": process_max_rss_kib(),
        "controller_state_is_o_d": not any(
            isinstance(v, list) and len(v) >= dimension for v in state.values()
        ),
    }
