"""Selective activation checkpoint plans.

A boundary ``p`` denotes activation ``h_p``, which is the input of layer
``p`` (and the output after the first ``p`` layers).  A segment
``[start, end)`` contains layers ``start ... end-1``.  Sparse boundaries are
the selectively saved intermediate results; the missing interior activations
are regenerated during the complete backward pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from .errors import ConfigurationError

SAVE_ALL = "save_all"
UNIFORM = "uniform"
SELECTIVE = "selective"
MODES = (SAVE_ALL, UNIFORM, SELECTIVE)


@dataclass(frozen=True)
class RecomputePlan:
    mode: str
    layers: int
    boundaries: tuple[int, ...]
    segments: tuple[tuple[int, int], ...]
    requested_window: int
    save_budget: int = 0
    replay_enabled: bool = True
    layer_costs: tuple[float, ...] = ()

    @property
    def window(self) -> int:
        return max(end - start for start, end in self.segments)

    @property
    def segment_count(self) -> int:
        return len(self.segments)

    @property
    def planned_layer_replays(self) -> int:
        if not self.replay_enabled:
            return 0
        return sum(end - start for start, end in self.segments)

    def as_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "layers": self.layers,
            "requested_window": self.requested_window,
            "save_budget": self.save_budget,
            "window": self.window,
            "boundaries": list(self.boundaries),
            "segments": [list(segment) for segment in self.segments],
            "replay_enabled": self.replay_enabled,
            "planned_segments": self.segment_count,
            "planned_layer_replays": self.planned_layer_replays,
        }


def _validate_layers(layers: int) -> int:
    if not isinstance(layers, int) or layers <= 0:
        raise ConfigurationError("layers must be a positive integer")
    return layers


def _plan_from_boundaries(
    mode: str,
    layers: int,
    boundaries: Sequence[int],
    requested_window: int,
    *,
    save_budget: int = 0,
    replay_enabled: bool = True,
    layer_costs: Sequence[float] = (),
) -> RecomputePlan:
    ordered = tuple(sorted(set(int(p) for p in boundaries)))
    if ordered[0] != 0 or ordered[-1] != layers:
        raise ConfigurationError("plan boundaries must include 0 and layers")
    if any(p < 0 or p > layers for p in ordered):
        raise ConfigurationError("plan boundary outside [0, layers]")
    segments = tuple(zip(ordered[:-1], ordered[1:]))
    if any(end <= start for start, end in segments):
        raise ConfigurationError("plan segments must be non-empty")
    return RecomputePlan(
        mode=mode,
        layers=layers,
        boundaries=ordered,
        segments=segments,
        requested_window=int(requested_window),
        save_budget=int(save_budget),
        replay_enabled=replay_enabled,
        layer_costs=tuple(float(c) for c in layer_costs),
    )


def all_save_plan(layers: int) -> RecomputePlan:
    """Original/no-recompute reference: every activation boundary is saved."""
    layers = _validate_layers(layers)
    return _plan_from_boundaries(
        SAVE_ALL,
        layers,
        range(layers + 1),
        requested_window=1,
        replay_enabled=False,
    )


def uniform_plan(layers: int, window: int = 4) -> RecomputePlan:
    """Save one boundary every ``window`` layers, plus the final output."""
    layers = _validate_layers(layers)
    if not isinstance(window, int) or window <= 0:
        raise ConfigurationError("window must be a positive integer")
    boundaries = list(range(0, layers, window))
    if boundaries[-1] != layers:
        boundaries.append(layers)
    return _plan_from_boundaries(
        UNIFORM,
        layers,
        boundaries,
        requested_window=window,
    )


def selective_plan(
    layers: int,
    save_budget: int = 4,
    costs: Optional[Sequence[float]] = None,
) -> RecomputePlan:
    """Choose ``save_budget`` interior boundaries with minimax segment cost.

    With unit costs this is an evenly spaced partition.  With positive layer
    costs (for example measured activation bytes or replay latency), the
    dynamic program minimizes the largest segment cost, which controls the
    peak replay working set.
    """
    layers = _validate_layers(layers)
    if not isinstance(save_budget, int) or save_budget < 0:
        raise ConfigurationError("save_budget must be a non-negative integer")
    if costs is None:
        layer_costs = [1.0] * layers
    else:
        layer_costs = [float(c) for c in costs]
        if len(layer_costs) != layers or any(c < 0 for c in layer_costs):
            raise ConfigurationError("costs must contain one non-negative value per layer")

    interior = min(save_budget, layers - 1)
    segment_count = interior + 1
    inf = float("inf")
    dp = [[inf] * (layers + 1) for _ in range(segment_count + 1)]
    parent = [[-1] * (layers + 1) for _ in range(segment_count + 1)]
    dp[0][0] = 0.0

    prefix = [0.0]
    for cost in layer_costs:
        prefix.append(prefix[-1] + cost)

    def segment_cost(start: int, end: int) -> float:
        return prefix[end] - prefix[start]

    for segments_used in range(1, segment_count + 1):
        for end in range(segments_used, layers + 1):
            best = inf
            best_start = -1
            for start in range(segments_used - 1, end):
                if dp[segments_used - 1][start] == inf:
                    continue
                candidate = max(dp[segments_used - 1][start], segment_cost(start, end))
                if candidate < best:
                    best = candidate
                    best_start = start
            dp[segments_used][end] = best
            parent[segments_used][end] = best_start

    if dp[segment_count][layers] == inf:
        raise ConfigurationError("could not construct selective plan")

    boundaries_reversed: list[int] = []
    end = layers
    for segments_used in range(segment_count, 0, -1):
        start = parent[segments_used][end]
        if start < 0:
            raise ConfigurationError("selective plan reconstruction failed")
        boundaries_reversed.append(end)
        end = start
    boundaries_reversed.append(0)
    boundaries = tuple(reversed(boundaries_reversed))
    return _plan_from_boundaries(
        SELECTIVE,
        layers,
        boundaries,
        requested_window=max(end - start for start, end in zip(boundaries[:-1], boundaries[1:])),
        save_budget=save_budget,
        layer_costs=layer_costs,
    )


def build_plan(mode: str, layers: int, window: int = 4, save_budget: int = 4,
               costs: Optional[Sequence[float]] = None) -> RecomputePlan:
    if mode == SAVE_ALL:
        return all_save_plan(layers)
    if mode == UNIFORM:
        return uniform_plan(layers, window)
    if mode == SELECTIVE:
        return selective_plan(layers, save_budget, costs)
    raise ConfigurationError(f"unknown recomputation mode: {mode!r}")
