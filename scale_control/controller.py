"""Deterministic scale-control policies for low-precision training.

The controller is the only component that owns the scale.  Its decision for a
round is a *pure function of the globally reduced observation* (the global
maximum absolute gradient and its finiteness).  Every node runs an identical
replica with identical initial state, so 2/4/8-node runs produce the same
advance/skip trace and the same optimizer snapshots.

Policy summary (adaptive):

* Scale is a power of two ``2**exp``; multiplying/dividing by it is exact in
  IEEE float for in-range values, which keeps the high-precision reference
  path bit-stable across scale changes.
* Overflow of the reduced scaled gradient -> skip the optimizer step and
  halve the scale (``exp -= backoff_shift``).  This is the only downward move.
* Clean rounds grow the scale by one exponent step per ``growth_interval``
  clean rounds, but only while the norm-derived ceiling keeps the maximum
  scaled magnitude at or below ``target_ceiling`` (half the FP16 max), leaving
  a 2x overflow margin.  Recovery after a backoff therefore takes one clean
  round per exponent step instead of thousands of rounds: the scale is never
  kept artificially low and effective tiny steps are not erased.
* Exactly-zero gradients are valid commits and carry no magnitude
  information, so they neither raise nor lower the scale.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

from .dtypes import FP16, LowPrecisionSpec, exponent_for_ceiling, scaled_overflow

ACTION_COMMIT = "commit"
ACTION_SKIP_OVERFLOW = "skip_overflow"
ACTION_SKIP_DROPOUT = "skip_dropout"


@dataclass(frozen=True)
class Verdict:
    """Decision for one data round.

    ``used_exp`` / ``scale`` describe the scale applied to the round that was
    just evaluated; ``next_exp`` is the scale the controller will use for the
    following round after its state transition.
    """

    round_index: int
    action: str
    used_exp: int
    scale: float
    next_exp: int
    gmax: float
    zero: bool
    tiny: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round_index,
            "action": self.action,
            "used_exp": self.used_exp,
            "scale": self.scale,
            "next_exp": self.next_exp,
            "gmax": self.gmax,
            "zero": self.zero,
            "tiny": self.tiny,
            "reason": self.reason,
        }


@dataclass
class ControllerConfig:
    init_exp: int = 16
    min_exp: int = -20
    max_exp: int = 18
    target_ceiling: float = 2.0 ** 15  # 32768: half of FP16 max finite
    backoff_shift: int = 1
    growth_interval: int = 1
    growth_shift: int = 1
    tiny_threshold: float = 1e-6
    envelope_decay: float = 0.9
    dtype: LowPrecisionSpec = FP16

    def to_dict(self) -> dict[str, Any]:
        return {
            "init_exp": self.init_exp,
            "min_exp": self.min_exp,
            "max_exp": self.max_exp,
            "target_ceiling": self.target_ceiling,
            "backoff_shift": self.backoff_shift,
            "growth_interval": self.growth_interval,
            "growth_shift": self.growth_shift,
            "tiny_threshold": self.tiny_threshold,
            "envelope_decay": self.envelope_decay,
            "dtype": self.dtype.name,
        }


class ScaleController:
    """Common interface for scale policies."""

    kind = "base"

    def __init__(self, config: ControllerConfig | None = None) -> None:
        self.config = config or ControllerConfig()
        self.exp = self.config.init_exp
        self.good_streak = 0
        self.commit_count = 0
        self.overflow_count = 0
        self.rounds_seen = 0
        # Decaying maximum of *meaningful* (non-tiny) global norms.  It is the
        # robust envelope used to guard growth: zero/tiny rounds carry no
        # magnitude information and must not ratchet the scale upward.
        self.envelope: float | None = None

    @property
    def scale(self) -> float:
        return 2.0 ** self.exp

    def observe(self, gmax: float, finite: bool = True,
                round_index: int | None = None) -> Verdict:
        raise NotImplementedError

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "exp": self.exp,
            "good_streak": self.good_streak,
            "commit_count": self.commit_count,
            "overflow_count": self.overflow_count,
            "rounds_seen": self.rounds_seen,
            "envelope": self.envelope,
            "config": self.config.to_dict(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.exp = int(state["exp"])
        self.good_streak = int(state["good_streak"])
        self.commit_count = int(state["commit_count"])
        self.overflow_count = int(state["overflow_count"])
        self.rounds_seen = int(state["rounds_seen"])
        envelope = state.get("envelope")
        self.envelope = None if envelope is None else float(envelope)

    def clone(self) -> "ScaleController":
        raise NotImplementedError

    def _make_verdict(self, round_index: int, action: str, used_exp: int,
                      next_exp: int, gmax: float, reason: str) -> Verdict:
        zero = gmax == 0.0
        tiny = (not zero) and math.isfinite(gmax) and gmax <= self.config.tiny_threshold
        return Verdict(
            round_index=round_index,
            action=action,
            used_exp=used_exp,
            scale=2.0 ** used_exp,
            next_exp=next_exp,
            gmax=gmax,
            zero=zero,
            tiny=tiny,
            reason=reason,
        )


class AdaptiveScaleController(ScaleController):
    """Norm-guarded fast-recovery dynamic scale controller."""

    kind = "adaptive"

    def observe(self, gmax: float, finite: bool = True,
                round_index: int | None = None) -> Verdict:
        if round_index is None:
            round_index = self.rounds_seen
        self.rounds_seen += 1
        cfg = self.config
        used_exp = self.exp

        overflow = (not finite) or scaled_overflow(gmax, 2.0 ** used_exp, cfg.dtype)
        if overflow:
            self.overflow_count += 1
            self.good_streak = 0
            next_exp = max(cfg.min_exp, used_exp - cfg.backoff_shift)
            self.exp = next_exp
            reason = "scaled gradient exceeds low-precision range" if finite \
                else "non-finite globally reduced gradient"
            return self._make_verdict(
                round_index, ACTION_SKIP_OVERFLOW, used_exp, next_exp,
                float(gmax) if math.isfinite(gmax) else math.inf, reason,
            )

        self.commit_count += 1
        if gmax == 0.0:
            # A whole-batch zero gradient is a valid no-gradient step; it
            # carries no magnitude signal, so the scale is left untouched.
            self.good_streak += 1
            return self._make_verdict(
                round_index, ACTION_COMMIT, used_exp, used_exp, 0.0,
                "whole-batch zero gradient; scale held",
            )

        is_meaningful = gmax > cfg.tiny_threshold
        if is_meaningful:
            if self.envelope is None:
                self.envelope = gmax
            else:
                self.envelope = max(gmax, self.envelope * cfg.envelope_decay)
        envelope = self.envelope if self.envelope is not None else gmax
        ceiling_exp = exponent_for_ceiling(
            envelope, cfg.target_ceiling, cfg.min_exp, cfg.max_exp,
        )
        self.good_streak += 1
        next_exp = used_exp
        if used_exp < ceiling_exp and self.good_streak >= cfg.growth_interval:
            next_exp = min(cfg.max_exp, used_exp + cfg.growth_shift)
            self.exp = next_exp
            self.good_streak = 0
            reason = "clean round; envelope-guarded growth raised scale"
        elif used_exp >= ceiling_exp:
            # At/above the norm ceiling: hold.  Downward moves are reserved
            # for actual overflow backoffs to avoid scale chatter.
            reason = "clean round; scale at envelope ceiling"
        else:
            reason = "clean round; waiting for growth interval"
        return self._make_verdict(
            round_index, ACTION_COMMIT, used_exp, next_exp, float(gmax), reason,
        )

    def clone(self) -> "AdaptiveScaleController":
        copy = AdaptiveScaleController(self.config)
        copy.load_state_dict(self.state_dict())
        return copy


class FixedScaleController(ScaleController):
    """Baseline: one immutable scale for the whole run.

    It still evaluates the global overflow predicate so the runner can skip
    invalid rounds; the scale never adapts.  The default ``init_exp=16`` is the
    classic fixed loss scale (65536) used by naive low-precision deployments.
    """

    kind = "fixed"

    def observe(self, gmax: float, finite: bool = True,
                round_index: int | None = None) -> Verdict:
        if round_index is None:
            round_index = self.rounds_seen
        self.rounds_seen += 1
        cfg = self.config
        used_exp = self.exp
        overflow = (not finite) or scaled_overflow(gmax, 2.0 ** used_exp, cfg.dtype)
        if overflow:
            self.overflow_count += 1
            return self._make_verdict(
                round_index, ACTION_SKIP_OVERFLOW, used_exp, used_exp,
                float(gmax) if math.isfinite(gmax) else math.inf,
                "fixed scale overflow; round skipped (scale unchanged)",
            )
        self.commit_count += 1
        return self._make_verdict(
            round_index, ACTION_COMMIT, used_exp, used_exp, float(gmax),
            "fixed scale; round committed",
        )

    def clone(self) -> "FixedScaleController":
        copy = FixedScaleController(self.config)
        copy.load_state_dict(self.state_dict())
        return copy


def build_controller(policy: str, config: ControllerConfig | None = None) -> ScaleController:
    """Factory used by the benchmark / CLI."""
    if policy == "adaptive":
        return AdaptiveScaleController(config)
    if policy == "fixed":
        return FixedScaleController(config)
    raise ValueError(f"unknown scale policy: {policy!r} (expected 'adaptive' or 'fixed')")
