"""Public batch API for the fused C++ bias + activation kernel.

Two input styles are supported:

* **NumPy** (recommended for Python batch use): ``x`` is a ``float32`` or
  ``float64`` ``ndarray`` of shape ``(N, K)`` (or ``(K,)`` for one row),
  ``bias`` has shape ``(K,)``. The result is a new ndarray of the same dtype.
* **Stdlib buffers** (no NumPy required): ``x`` is a flat ``array.array``
  (``'f'``/``'d'``), ``memoryview`` or sequence of length ``N*K`` and
  ``shape=(N, K)`` is supplied; the result is an ``array.array``.

The native kernel is stateless: every call is independent, writes exactly the
``N*K`` logical elements (masked by construction through a scalar tail),
allocates no scratch, and therefore cannot leak data between batches.
"""

from __future__ import annotations

import array
import ctypes
from collections.abc import Sequence
from typing import Any

from ._native import (
    DTYPE_F32,
    DTYPE_F64,
    _lib,
    activation_id,
    check_status,
    scratch_bytes as _scratch_bytes,
    version as _version,
)

__all__ = [
    "postprocess",
    "postprocess_inplace",
    "postprocess_batch",
    "apply_flat",
    "linear_postprocess",
    "library_version",
    "kernel_scratch_bytes",
    "ACTIVATIONS",
]

ACTIVATIONS = (
    "identity",
    "relu",
    "leaky_relu",
    "sigmoid",
    "tanh",
    "gelu",
)

_ARRAY_CODE_TO_DTYPE = {"f": DTYPE_F32, "d": DTYPE_F64}
_DTYPE_TO_ARRAY_CODE = {DTYPE_F32: "f", DTYPE_F64: "d"}


def library_version() -> str:
    return _version()


def kernel_scratch_bytes() -> int:
    """Native engine scratch per call; always 0 for this stateless kernel."""
    return _scratch_bytes()


def _call_native(x_addr: int, n: int, k: int, bias_addr: int, y_addr: int,
                 dtype_code: int, act_id: int, alpha: float,
                 ldx: int, ldy: int) -> None:
    status = _lib.linearpost_apply(
        ctypes.c_void_p(x_addr) if x_addr else None,
        n, k,
        ctypes.c_void_p(bias_addr) if bias_addr else None,
        ctypes.c_void_p(y_addr) if y_addr else None,
        dtype_code, act_id, float(alpha), ldx, ldy,
    )
    check_status(status)


def _as_array_buffer(value: Any, dtype_hint: str | None, name: str) -> array.array:
    """Normalize a buffer/sequence into a contiguous array.array."""
    if isinstance(value, array.array):
        buf = value
        if dtype_hint == "float32" and buf.typecode != "f":
            raise TypeError(f"{name}: expected array('f') for float32, got {buf.typecode!r}")
        if dtype_hint == "float64" and buf.typecode != "d":
            raise TypeError(f"{name}: expected array('d') for float64, got {buf.typecode!r}")
        if buf.typecode not in ("f", "d"):
            raise TypeError(f"{name}: array typecode must be 'f' (float32) or 'd' (float64)")
        return buf
    if isinstance(value, memoryview):
        view = value
        if not view.contiguous or view.format not in ("f", "d"):
            raise TypeError(
                f"{name}: memoryview must be contiguous with format 'f' or 'd', "
                f"got format={view.format!r} contiguous={view.contiguous}"
            )
        code = view.format
        if dtype_hint == "float32" and code != "f":
            raise TypeError(f"{name}: dtype hint float32 but memoryview format is {code!r}")
        if dtype_hint == "float64" and code != "d":
            raise TypeError(f"{name}: dtype hint float64 but memoryview format is {code!r}")
        buf = array.array(code)
        buf.frombytes(view.tobytes())
        return buf
    if isinstance(value, Sequence) or hasattr(value, "__iter__"):
        code = "f" if dtype_hint in (None, "float32") else "d"
        try:
            return array.array(code, value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError(f"{name}: values must be float-compatible") from exc
    raise TypeError(f"{name}: unsupported buffer type {type(value).__name__}")


def _dtype_code_for_array(buf: array.array) -> int:
    return _ARRAY_CODE_TO_DTYPE[buf.typecode]


def apply_flat(x_flat, bias, n: int, k: int, activation: str | int = "relu",
               alpha: float = 0.01, dtype: str | None = None,
               out: array.array | None = None) -> array.array:
    """Fused op on flat row-major ``array`` buffers; see module docstring."""
    if not isinstance(n, int) or not isinstance(k, int) or n < 0 or k < 0:
        raise ValueError("n and k must be non-negative integers")
    act_id = activation_id(activation)
    x_buf = _as_array_buffer(x_flat, dtype, "x")
    bias_buf = _as_array_buffer(bias, dtype, "bias")
    dtype_code = _dtype_code_for_array(x_buf)
    code = _DTYPE_TO_ARRAY_CODE[dtype_code]
    if bias_buf.typecode != code:
        raise TypeError(f"bias dtype {bias_buf.typecode!r} must match x typecode {code!r}")
    if len(x_buf) != n * k:
        raise ValueError(f"x length {len(x_buf)} != n*k = {n * k}")
    if len(bias_buf) != k:
        raise ValueError(f"bias length {len(bias_buf)} != k = {k}")

    if out is None:
        y_buf = array.array(code, [0.0]) * (n * k)
    else:
        if not isinstance(out, array.array) or out.typecode != code:
            raise TypeError(f"out must be an array.array with typecode {code!r}")
        if len(out) != n * k:
            raise ValueError(f"out length {len(out)} != n*k = {n * k}")
        y_buf = out

    x_addr = x_buf.buffer_info()[0] if len(x_buf) else 0
    b_addr = bias_buf.buffer_info()[0] if len(bias_buf) else 0
    y_addr = y_buf.buffer_info()[0] if len(y_buf) else 0
    _call_native(x_addr, n, k, b_addr, y_addr, dtype_code, act_id, alpha, k, k)
    return y_buf


def _postprocess_numpy(x, bias, activation, alpha, out):
    import numpy as np

    act_id = activation_id(activation)
    if not isinstance(x, np.ndarray):
        raise TypeError("x must be a numpy.ndarray")
    if x.dtype == np.float32:
        dtype_code = DTYPE_F32
    elif x.dtype == np.float64:
        dtype_code = DTYPE_F64
    else:
        raise TypeError(f"unsupported x dtype {x.dtype}; use float32 or float64")
    if x.ndim == 1:
        n, k = 1, int(x.shape[0])
    elif x.ndim == 2:
        n, k = int(x.shape[0]), int(x.shape[1])
    else:
        raise ValueError("x must be a 1-D (K,) or 2-D (N, K) tensor")

    bias_arr = np.asarray(bias, dtype=x.dtype)
    if bias_arr.ndim != 1 or int(bias_arr.shape[0]) != k:
        raise ValueError(f"bias must be 1-D with length {k}; got shape {bias_arr.shape}")

    x_c = np.ascontiguousarray(x)
    b_c = np.ascontiguousarray(bias_arr)

    if out is None:
        y = np.empty(x.shape, dtype=x.dtype)
    else:
        if not isinstance(out, np.ndarray):
            raise TypeError("out must be a numpy.ndarray")
        if out.shape != x.shape or out.dtype != x.dtype:
            raise ValueError(f"out must have shape {x.shape} and dtype {x.dtype}")
        if not out.flags.c_contiguous:
            raise ValueError("out must be C-contiguous")
        y = out

    _call_native(
        int(x_c.ctypes.data), n, k, int(b_c.ctypes.data), int(y.ctypes.data),
        dtype_code, act_id, alpha, k, k,
    )
    return y


def postprocess(x, bias, activation: str | int = "relu", *,
                alpha: float = 0.01, out=None, shape=None):
    """Fused ``activation(x + bias)`` in one native pass.

    Parameters
    ----------
    x:
        NumPy ``float32/float64`` array of shape ``(N, K)`` or ``(K,)``; or a
        flat ``array.array``/buffer/sequence of length ``N*K`` (then pass
        ``shape=(N, K)``).
    bias:
        Bias of length ``K`` (NumPy array, array.array or sequence).
    activation:
        One of ``"identity"``, ``"relu"`` (default), ``"leaky_relu"``,
        ``"sigmoid"``, ``"tanh"``, ``"gelu"``, or the numeric id.
    alpha:
        Negative slope for leaky ReLU (default ``0.01``).
    out:
        Optional pre-allocated output of the same type/shape/dtype. The kernel
        writes every logical element into it; no extra buffer is allocated.
    shape:
        ``(N, K)`` required for flat stdlib-buffer inputs.

    Returns the output container (new array or ``out``).
    """
    if hasattr(x, "dtype") and type(x).__module__.startswith("numpy"):
        return _postprocess_numpy(x, bias, activation, alpha, out)
    if shape is None:
        raise ValueError(
            "for non-NumPy flat buffers pass shape=(n, k); "
            "NumPy ndarrays infer the shape automatically"
        )
    n, k = (int(v) for v in shape)
    return apply_flat(x, bias, n, k, activation=activation, alpha=alpha, out=out)


def postprocess_inplace(x, bias, activation: str | int = "relu", *,
                        alpha: float = 0.01):
    """Apply the fused op directly into ``x`` and return it.

    This is the minimum-memory entry point: the component allocates no output
    buffer and no scratch. NumPy inputs must be C-contiguous float32/float64;
    ``array.array('f'/'d')`` is supported as well.
    """
    if hasattr(x, "dtype") and type(x).__module__.startswith("numpy"):
        import numpy as np

        act_id = activation_id(activation)
        if not isinstance(x, np.ndarray):
            raise TypeError("x must be a numpy.ndarray")
        if x.dtype not in (np.float32, np.float64):
            raise TypeError(f"unsupported x dtype {x.dtype}")
        if not x.flags.c_contiguous:
            raise ValueError("in-place requires a C-contiguous array; use postprocess()")
        if x.ndim == 1:
            n, k = 1, int(x.shape[0])
        elif x.ndim == 2:
            n, k = int(x.shape[0]), int(x.shape[1])
        else:
            raise ValueError("x must be 1-D or 2-D")
        bias_arr = np.ascontiguousarray(np.asarray(bias, dtype=x.dtype))
        if bias_arr.ndim != 1 or int(bias_arr.shape[0]) != k:
            raise ValueError(f"bias must be 1-D with length {k}")
        dtype_code = DTYPE_F32 if x.dtype == np.float32 else DTYPE_F64
        _call_native(int(x.ctypes.data), n, k, int(bias_arr.ctypes.data),
                     int(x.ctypes.data), dtype_code, act_id, alpha, k, k)
        return x

    if isinstance(x, array.array):
        if x.typecode not in ("f", "d"):
            raise TypeError("in-place array must be array('f') or array('d')")
        # Flat array: caller encodes the width via the bias length and an
        # explicit n is not available; treat the buffer as n rows of k where
        # k == len(bias). This keeps the in-place stdlib path explicit.
        k = len(bias)
        if k == 0 or len(x) % k != 0:
            raise ValueError("flat in-place array length must be a multiple of len(bias)")
        n = len(x) // k
        return apply_flat(x, bias, n, k, activation=activation, alpha=alpha, out=x)
    raise TypeError("postprocess_inplace supports NumPy ndarrays or array.array('f'/'d')")


def postprocess_batch(batches, bias, activation: str | int = "relu", *,
                      alpha: float = 0.01):
    """Apply the same bias/activation to a sequence of batches.

    ``batches`` may be a 3-D NumPy array of shape ``(B, N, K)`` or a sequence
    of 2-D NumPy arrays / flat buffers (for flat buffers use
    ``(buffer, (n, k))`` tuples). Each batch is an independent stateless native
    call, so adjacent batches with different widths never share tail state.
    Returns a list of outputs.
    """
    if hasattr(batches, "ndim") and getattr(batches, "ndim", None) == 3:
        return [postprocess(batches[i], bias, activation, alpha=alpha)
                for i in range(int(batches.shape[0]))]

    results = []
    for item in batches:
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], tuple):
            buf, shape = item
            results.append(postprocess(buf, bias, activation, alpha=alpha, shape=shape))
        else:
            results.append(postprocess(item, bias, activation, alpha=alpha))
    return results


# Descriptive alias matching the component name in the task brief.
linear_postprocess = postprocess
