"""Low-precision floating-point boundary constants and FP16 helpers.

The scale controller itself is dtype-agnostic: it only needs the overflow
boundary of the target low-precision format and a way to cast vectors.
The reference simulation uses IEEE-754 binary16 (``struct`` format ``"e"``)
so overflow / underflow behaviour matches real FP16 hardware instead of being
modelled by hand-written heuristics.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Iterable, Sequence

# IEEE-754 binary16 limits.
FP16_MAX_FINITE = 65504.0          # 0x7BFF
FP16_INF_ROUND_BOUNDARY = 65520.0  # rounding boundary between max finite and inf
FP16_MIN_NORMAL = 6.103515625e-5   # 2**-14
FP16_MIN_SUBNORMAL = 5.960464477539063e-8  # 2**-24
FP16_MANTISSA_BITS = 10


@dataclass(frozen=True)
class LowPrecisionSpec:
    """Range / precision description of a low-precision format."""

    name: str
    max_finite: float
    inf_boundary: float
    min_normal: float
    min_subnormal: float
    mantissa_bits: int


FP16 = LowPrecisionSpec(
    name="fp16",
    max_finite=FP16_MAX_FINITE,
    inf_boundary=FP16_INF_ROUND_BOUNDARY,
    min_normal=FP16_MIN_NORMAL,
    min_subnormal=FP16_MIN_SUBNORMAL,
    mantissa_bits=FP16_MANTISSA_BITS,
)


def fp16_scalar_round(value: float) -> float:
    """Round one Python float to binary16, mapping overflow to +/-inf."""
    if math.isnan(value):
        return float("nan")
    if value > FP16_INF_ROUND_BOUNDARY:
        return float("inf")
    if value < -FP16_INF_ROUND_BOUNDARY:
        return float("-inf")
    return struct.unpack("<e", struct.pack("<e", value))[0]


def fp16_cast(values: Sequence[float], chunk_size: int = 4096) -> list[float]:
    """Bulk cast a vector to FP16 and back to Python float.

    Values known to be within the finite range are packed with ``struct`` in
    C-level batches.  Out-of-range values are mapped to inf explicitly so a
    single overflowing element can never abort a whole vector cast.
    """
    result: list[float] = []
    n = len(values)
    for start in range(0, n, chunk_size):
        chunk = list(values[start:start + chunk_size])
        safe: list[float] = []
        overflow = False
        for value in chunk:
            if math.isnan(value):
                safe.append(0.0)
                overflow = True  # NaN is non-finite; caller checks separately
            elif value > FP16_INF_ROUND_BOUNDARY:
                safe.append(FP16_MAX_FINITE)
                overflow = True
            elif value < -FP16_INF_ROUND_BOUNDARY:
                safe.append(-FP16_MAX_FINITE)
                overflow = True
            else:
                safe.append(value)
        packed = struct.pack("<%de" % len(safe), *safe)
        rounded = list(struct.unpack("<%de" % len(safe), packed))
        if overflow:
            # Re-mark the positions that crossed the boundary.
            for j, value in enumerate(chunk):
                if math.isnan(value):
                    rounded[j] = float("nan")
                elif value > FP16_INF_ROUND_BOUNDARY:
                    rounded[j] = float("inf")
                elif value < -FP16_INF_ROUND_BOUNDARY:
                    rounded[j] = float("-inf")
        result.extend(rounded)
    return result


def scaled_overflow(gmax: float, scale: float, spec: LowPrecisionSpec = FP16) -> bool:
    """Overflow predicate for a scaled gradient vector.

    For an element-wise scale the largest scaled magnitude is
    ``gmax * scale``; overflow is therefore a scalar comparison on the
    globally reduced maximum, which is exactly the statistic every node can
    derive from the all-reduced gradient.
    """
    if not math.isfinite(gmax):
        return True
    return gmax * scale > spec.max_finite


def representable_normal(magnitude: float, scale: float,
                          spec: LowPrecisionSpec = FP16) -> bool:
    """True when ``magnitude * scale`` lands in the normal FP range."""
    scaled = abs(magnitude) * scale
    return scaled >= spec.min_normal and math.isfinite(scaled)


def exponent_for_ceiling(gmax: float, ceiling: float,
                         min_exp: int, max_exp: int) -> int:
    """Largest power-of-two exponent ``e`` with ``2**e * gmax <= ceiling``."""
    if gmax <= 0.0 or not math.isfinite(gmax):
        return max_exp
    target = int(math.floor(math.log2(ceiling / gmax)))
    return max(min_exp, min(max_exp, target))
