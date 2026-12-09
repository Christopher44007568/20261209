"""NumPy vectorized resize sharing the exact coordinate semantics."""

from __future__ import annotations

import math

import numpy as np

from .reference import axis_contributions


def resize_numpy(src, out_shape):
    if src.ndim == 2:
        src_h, src_w = src.shape
        channels = 1
        squeezed = True
    elif src.ndim == 3:
        src_h, src_w, channels = src.shape
        squeezed = False
    else:
        raise ValueError("image must be 2-D (H, W) or 3-D (H, W, C)")
    if src_h == 0 or src_w == 0 or channels == 0:
        raise ValueError("empty source image is not resizable")
    if len(out_shape) != src.ndim:
        raise ValueError("out_shape must match input dimensionality")
    dst_h, dst_w = out_shape[:2]
    if dst_h < 0 or dst_w < 0:
        raise ValueError("negative output dimensions")
    if dst_h == 0 or dst_w == 0:
        shape = (dst_h, dst_w) if squeezed else (dst_h, dst_w, channels)
        return np.empty(shape, dtype=src.dtype)

    rows = axis_contributions(src_h, dst_h)
    cols = axis_contributions(src_w, dst_w)
    y0 = np.array([e[0] for e in rows], dtype=np.intp)
    y1 = np.array([e[1] for e in rows], dtype=np.intp)
    x0 = np.array([e[0] for e in cols], dtype=np.intp)
    x1 = np.array([e[1] for e in cols], dtype=np.intp)
    wy0 = np.array([e[2] for e in rows], dtype=np.float64)
    wy1 = np.array([e[3] for e in rows], dtype=np.float64)
    wx0 = np.array([e[2] for e in cols], dtype=np.float64)
    wx1 = np.array([e[3] for e in cols], dtype=np.float64)

    work = src.reshape(src_h, src_w, channels).astype(np.float64, copy=False)
    top = work[np.ix_(y0, x0, np.arange(channels))] * wx0[None, :, None]
    top += work[np.ix_(y0, x1, np.arange(channels))] * wx1[None, :, None]
    bot = work[np.ix_(y1, x0, np.arange(channels))] * wx0[None, :, None]
    bot += work[np.ix_(y1, x1, np.arange(channels))] * wx1[None, :, None]
    result = top * wy0[:, None, None] + bot * wy1[:, None, None]

    if src.dtype == np.uint8:
        result = np.floor(result + 0.5)
        np.clip(result, 0, 255, out=result)
        result = result.astype(np.uint8)
    elif src.dtype == np.float32:
        result = result.astype(np.float32)
    else:
        raise TypeError("unsupported dtype; expected uint8 or float32")

    if squeezed:
        return result.reshape(dst_h, dst_w)
    return result
