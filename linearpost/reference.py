"""Pure-Python reference semantics for fused bias + activation.

This module uses only the Python standard library so the ground-truth
implementation and the throughput baseline run in any environment, including
one without NumPy. For ``float32`` inputs every intermediate result is rounded
back to binary32 with :func:`struct` exactly the way the C++ kernel's IEEE
``addps``/scalar ``float`` operations do (the build uses
``-ffp-contract=off``), which makes the bias+ReLU/identity/leaky path
bit-identical to the native kernel. Transcendental activations are compared
with a floating-point tolerance in the test suite.
"""

from __future__ import annotations

import array
import math
import struct
from collections.abc import Sequence

IDENTITY = "identity"
RELU = "relu"
LEAKY_RELU = "leaky_relu"
SIGMOID = "sigmoid"
TANH = "tanh"
GELU = "gelu"

ACTIVATIONS = (IDENTITY, RELU, LEAKY_RELU, SIGMOID, TANH, GELU)

_NAME_ALIASES = {
    "none": IDENTITY,
    "linear": IDENTITY,
    "leakyrelu": LEAKY_RELU,
    "gelu_exact": GELU,
}


def normalize_activation(activation: str) -> str:
    key = str(activation).strip().lower().replace("-", "_")
    key = _NAME_ALIASES.get(key, key)
    if key not in ACTIVATIONS:
        raise ValueError(
            f"unknown activation {activation!r}; supported: {', '.join(ACTIVATIONS)}"
        )
    return key


def f32_round(value: float) -> float:
    """Round a Python float (binary64) to the nearest binary32 value."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def activate_scalar(z: float, activation: str, alpha: float,
                    f32: bool) -> float:
    """Reference activation on one already bias-added value ``z``."""
    act = normalize_activation(activation)
    if f32:
        alpha = f32_round(alpha)

    if act == IDENTITY:
        return z
    if act == RELU:
        if math.isnan(z):
            return z
        return z if z >= 0.0 else 0.0
    if act == LEAKY_RELU:
        value = z if z >= 0.0 else alpha * z
        return f32_round(value) if f32 else value
    if act == SIGMOID:
        # Branch-stable form, identical in spirit to the C++ kernel.
        if z >= 0.0:
            value = 1.0 / (1.0 + math.exp(-z))
        else:
            e = math.exp(z)
            value = e / (1.0 + e)
        return f32_round(value) if f32 else value
    if act == TANH:
        value = math.tanh(z)
        return f32_round(value) if f32 else value
    if act == GELU:
        if math.isinf(z):
            return z if z > 0.0 else 0.0
        c = 0.70710678118654752440084436210484903928483593768847
        value = (0.5 * z) * (1.0 + math.erf(z * c))
        return f32_round(value) if f32 else value
    raise ValueError(f"unsupported activation {activation!r}")


def reference_flat(xs: Sequence[float], bias: Sequence[float], n: int, k: int,
                   activation: str = RELU, alpha: float = 0.01,
                   dtype: str = "float32") -> array.array:
    """Reference fused op on flat row-major buffers.

    Parameters
    ----------
    xs:
        Flat input of length ``n * k`` (``array.array``, list, tuple or any
        buffer-protocol sequence).
    bias:
        Bias vector of length ``k``.
    n, k:
        Row count and feature width.
    dtype:
        ``"float32"`` (default) or ``"float64"``.

    Returns an ``array.array`` with typecode ``'f'`` or ``'d'``.
    """
    if n < 0 or k < 0:
        raise ValueError("n and k must be non-negative")
    if len(xs) != n * k:
        raise ValueError(f"x length {len(xs)} != n*k = {n * k}")
    if len(bias) != k:
        raise ValueError(f"bias length {len(bias)} != k = {k}")
    f32 = dtype == "float32"
    if dtype not in ("float32", "float64"):
        raise ValueError("dtype must be 'float32' or 'float64'")
    act = normalize_activation(activation)
    code = "f" if f32 else "d"
    out = array.array(code)
    append = out.append
    bias_list = list(bias)
    xs_list = xs if isinstance(xs, (list, tuple, array.array)) else list(xs)

    for row in range(n):
        base = row * k
        for j in range(k):
            if f32:
                z = f32_round(xs_list[base + j] + bias_list[j])
                # Exact sum of two binary32 values is exactly representable in
                # binary64; rounding here reproduces the f32 hardware add.
            else:
                z = xs_list[base + j] + bias_list[j]
            append(activate_scalar(z, act, alpha, f32=f32))
    return out


def reference_postprocess(x, bias, activation: str = RELU, alpha: float = 0.01,
                         shape=None, dtype: str | None = None):
    """High-level reference accepting NumPy arrays or flat buffers.

    For NumPy ndarrays (duck-typed via ``shape``/``dtype``) the input is a
    2-D ``(n, k)`` or 1-D ``(k,)`` array and a NumPy array of the same dtype
    is returned. For ``array.array``/lists the buffer is flat and ``shape``
    must be ``(n, k)``; an ``array.array`` is returned.
    """
    if hasattr(x, "shape") and hasattr(x, "dtype"):
        import numpy as np  # optional: reference stays importable without it

        arr = np.asarray(x)
        if arr.ndim == 1:
            n, k = 1, int(arr.shape[0])
            squeezed = True
        elif arr.ndim == 2:
            n, k = (int(v) for v in arr.shape)
            squeezed = False
        else:
            raise ValueError("reference expects a 1-D or 2-D tensor")
        if arr.dtype == np.float32:
            dt = "float32"
        elif arr.dtype == np.float64:
            dt = "float64"
        else:
            raise TypeError(f"unsupported numpy dtype {arr.dtype}; use float32/float64")
        flat = reference_flat(arr.reshape(-1), list(np.asarray(bias).reshape(-1)),
                              n, k, activation, alpha, dt)
        result = np.frombuffer(flat, dtype=np.float32 if dt == "float32" else np.float64)
        result = result.reshape((k,) if squeezed else (n, k)).copy()
        return result

    if shape is None:
        raise ValueError("flat buffer input requires shape=(n, k)")
    n, k = (int(v) for v in shape)
    if dtype is None:
        typecode = getattr(x, "typecode", None)
        dtype = "float32" if typecode == "f" else "float64" if typecode == "d" else "float32"
    return reference_flat(x, bias, n, k, activation, alpha, dtype)
