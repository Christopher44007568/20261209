"""Exact global gradient clipping for disjoint parameter shards."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, MutableSequence, Sequence


@dataclass(frozen=True, slots=True)
class ClipResult:
    """Values produced by one worker's clipping step."""

    local_squared_norm: float
    global_norm: float
    scale: float
    clipped: bool
    elements: int


def squared_norm(values: Sequence[float]) -> float:
    """Return a compensated sum of squares."""
    return math.fsum(value * value for value in values)


def _scale_for(global_norm: float, max_norm: float) -> float:
    if not math.isfinite(max_norm) or max_norm <= 0.0:
        raise ValueError("max_norm must be finite and greater than zero")
    if not math.isfinite(global_norm):
        raise ValueError("gradient norm must be finite")
    if global_norm <= max_norm:
        return 1.0
    return max_norm / global_norm


def clip_local_shard(
    shard: MutableSequence[float],
    max_norm: float,
    all_reduce_sum: Callable[[float], float],
    *,
    inplace: bool = True,
) -> ClipResult:
    """Clip one disjoint gradient shard using its exact global norm.

    Only one scalar per worker crosses the network. The callback must return
    the same sum-of-squares value to every worker, as a scalar all-reduce does.

    Args:
        shard: This worker's disjoint portion of the global gradient.
        max_norm: Global L2 clipping threshold.
        all_reduce_sum: Collective that sums one scalar across all workers.
        inplace: Scale ``shard`` directly. The default avoids a full shard copy.
    """
    local_squared = squared_norm(shard)
    global_squared = all_reduce_sum(local_squared)
    if not math.isfinite(global_squared) or global_squared < 0.0:
        raise ValueError("invalid global squared norm from collective")

    global_norm = math.sqrt(global_squared)
    scale = _scale_for(global_norm, max_norm)
    target = shard if inplace else [float(value) for value in shard]
    if scale != 1.0:
        for index, value in enumerate(target):
            target[index] = value * scale

    return ClipResult(
        local_squared_norm=local_squared,
        global_norm=global_norm,
        scale=scale,
        clipped=scale != 1.0,
        elements=len(shard),
    )


def dense_reference_clip(
    shards: Sequence[Sequence[float]], max_norm: float
) -> tuple[list[float], float, float]:
    """Single-machine result used as the numerical oracle.

    Returns the concatenated clipped gradient, its original global norm, and
    the scale that was applied.
    """
    if not shards:
        raise ValueError("at least one shard is required")
    global_squared = math.fsum(squared_norm(shard) for shard in shards)
    global_norm = math.sqrt(global_squared)
    scale = _scale_for(global_norm, max_norm)
    output = [value * scale for shard in shards for value in shard]
    return output, global_norm, scale
