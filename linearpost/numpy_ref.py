"""NumPy vectorized reference for the fused bias + activation op.

This is the idiomatic Python/NumPy baseline (``np.maximum(x + bias, 0)`` for
ReLU). It is only imported when NumPy is available; the package itself has no
hard NumPy dependency. Semantics and extreme-value handling match the C++
kernel and :mod:`linearpost.reference`.
"""

from __future__ import annotations

import math

import numpy as np

from .reference import (
    GELU,
    IDENTITY,
    LEAKY_RELU,
    RELU,
    SIGMOID,
    TANH,
    normalize_activation,
)


def _erf_array(values: np.ndarray) -> np.ndarray:
    # NumPy has no erf ufunc; math.erf over the (small) parity-test arrays is
    # adequate and keeps this module dependency-free beyond NumPy.
    return np.array([math.erf(float(v)) for v in values.reshape(-1)],
                    dtype=values.dtype).reshape(values.shape)


def numpy_postprocess(x: np.ndarray, bias: np.ndarray,
                      activation: str = RELU, alpha: float = 0.01) -> np.ndarray:
    """Return ``activation(x + bias)`` using vectorized NumPy semantics."""
    act = normalize_activation(activation)
    x = np.asarray(x)
    bias = np.asarray(bias)
    z = x + bias  # dtype follows x (float32/float64), one IEEE rounding per add

    if act == IDENTITY:
        return z
    if act == RELU:
        # np.maximum propagates NaN, matching the native kernel.
        return np.maximum(z, np.zeros_like(z))
    if act == LEAKY_RELU:
        slope = np.float32(alpha) if z.dtype == np.float32 else alpha
        return np.where(z >= 0, z, slope * z)
    if act == SIGMOID:
        out = np.empty_like(z)
        pos = z >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        neg = ~pos
        e = np.exp(z[neg])
        out[neg] = e / (1.0 + e)
        return out
    if act == TANH:
        return np.tanh(z)
    if act == GELU:
        result = (0.5 * z) * (1.0 + _erf_array(z * (1.0 / math.sqrt(2.0))))
        # Match the kernel's well-defined infinite-input behavior.
        result = np.where(np.isposinf(z), z, result)
        result = np.where(np.isneginf(z), np.zeros_like(result), result)
        return result
    raise ValueError(f"unsupported activation {activation!r}")
