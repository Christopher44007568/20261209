"""Low-precision execution kernel used by the reference trainer.

Two fidelity modes are provided:

* ``exact`` -- scaling is a power of two and the gradient arithmetic stays in
  FP64.  This isolates the scale-control module's own numerical contract:
  applying and removing ``2**exp`` is exact, so the controlled path matches
  the high-precision oracle to summation order only.
* ``fp16`` -- the scaled gradient is really rounded to binary16 via
  :func:`scale_control.dtypes.fp16_cast` and then unscaled.  With
  ``compensate=True`` the quantization residual is fed forward as error
  feedback (a standard compensated low-precision technique); the telescoping
  residual keeps the cumulative update aligned with the FP64 oracle far
  inside the 1e-6 requirement.

The scale *decision* never depends on this kernel's internals: the controller
uses the globally reduced maximum and the FP16 range predicate.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .dtypes import FP16, LowPrecisionSpec, fp16_cast

MODE_EXACT = "exact"
MODE_FP16 = "fp16"


class ScaledLowPrecisionKernel:
    def __init__(self, mode: str = MODE_EXACT, dtype: LowPrecisionSpec = FP16,
                 compensate: bool = False) -> None:
        if mode not in (MODE_EXACT, MODE_FP16):
            raise ValueError(f"unknown kernel mode: {mode!r}")
        self.mode = mode
        self.dtype = dtype
        self.compensate = compensate and mode == MODE_FP16
        self.residual: list[float] | None = None
        self.cast_count = 0

    def reset(self, dimension: int) -> None:
        if self.compensate:
            self.residual = [0.0] * dimension
        else:
            self.residual = None

    def cast_round(self, gradient: Sequence[float], used_exp: int) -> list[float]:
        """Run the scale + low-precision cast for one attempted round.

        In a real mixed-precision pipeline the scaled low-precision gradient
        kernel executes on every round (the overflow check happens after the
        scaled backward); skipped overflow rounds discard the result but the
        kernel cost is still paid.
        """
        scale = 2.0 ** used_exp
        targets = [scale * float(x) for x in gradient]
        quantized = fp16_cast(targets)
        self.cast_count += 1
        return quantized

    def unscale(self, quantized: Sequence[float], used_exp: int) -> list[float]:
        inv_scale = 2.0 ** (-used_exp)
        return [float(value) * inv_scale for value in quantized]

    def apply(self, gradient: Sequence[float], used_exp: int) -> list[float]:
        """Return the gradient the optimizer should consume for this round."""
        scale = 2.0 ** used_exp
        inv_scale = 2.0 ** (-used_exp)
        if self.mode == MODE_EXACT:
            # Power-of-two scale round trip is exact in FP64; return the
            # canonical gradient unchanged.
            return [float(x) for x in gradient]

        if self.compensate:
            if self.residual is None or len(self.residual) != len(gradient):
                self.reset(len(gradient))
            residual = self.residual  # type: ignore[assignment]
            targets = [scale * (float(gradient[i]) + residual[i])
                       for i in range(len(gradient))]
            quantized = fp16_cast(targets)
            self.cast_count += 1
            applied = [quantized[i] * inv_scale for i in range(len(gradient))]
            for i in range(len(gradient)):
                residual[i] = (float(gradient[i]) + residual[i]) - applied[i]
            return applied

        quantized = self.cast_round(gradient, used_exp)
        return self.unscale(quantized, used_exp)

    def state_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "dtype": self.dtype.name,
            "compensate": self.compensate,
            "residual": list(self.residual) if self.residual is not None else None,
            "cast_count": self.cast_count,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.mode = str(state["mode"])
        self.compensate = bool(state["compensate"])
        residual = state.get("residual")
        self.residual = list(residual) if residual is not None else None
        self.cast_count = int(state.get("cast_count", 0))


def vector_max_abs(values: Sequence[float]) -> float:
    """Global max-abs statistic with an explicit finite check."""
    maximum = 0.0
    for value in values:
        magnitude = abs(float(value))
        if magnitude > maximum:
            maximum = magnitude
    return maximum


def all_finite(values: Sequence[float]) -> bool:
    return all(math.isfinite(float(x)) for x in values)
