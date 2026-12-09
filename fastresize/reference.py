"""Pure-Python reference resize.

Coordinate convention (must match the C++ kernel exactly):

* half-pixel centers: scale = src / dst,
  center_i = (i + 0.5) * scale - 0.5
* centers are clamped into [0, src_len - 1]
* bilinear weights are computed before clamping the right neighbor;
  when the right neighbor would leave the image it is folded onto the
  last valid index with weight 0 (edge extension, never out of bounds)
* uint8 output uses floor(v + 0.5) rounding
"""

from __future__ import annotations

import math


def axis_contributions(src_len, dst_len):
    if src_len <= 0:
        raise ValueError("source axis must be non-empty")
    if dst_len < 0:
        raise ValueError("destination axis must not be negative")
    scale = src_len / dst_len if dst_len else 0.0
    last = src_len - 1
    out = []
    for i in range(dst_len):
        center = (i + 0.5) * scale - 0.5
        if center < 0.0:
            center = 0.0
        if center > last:
            center = float(last)
        i0 = math.floor(center)
        i0 = max(0, min(last, i0))
        i1 = i0 + 1
        w1 = center - i0
        if i1 > last:
            i1 = last
            w1 = 0.0
        w0 = 1.0 - w1
        out.append((i0, i1, w0, w1))
    return out


def _round_u8(value):
    value = math.floor(value + 0.5)
    if value < 0:
        value = 0
    elif value > 255:
        value = 255
    return value


def resize_py(src, out_shape):
    """Reference bilinear resize using plain Python loops."""
    import numpy as np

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
    shape = (dst_h, dst_w) if squeezed else (dst_h, dst_w, channels)
    dst = np.empty(shape, dtype=src.dtype)

    is_u8 = src.dtype == np.uint8
    flat_src = src.reshape(src_h, src_w, channels)
    flat_dst = dst.reshape(dst_h, dst_w, channels)
    for oy, (y0, y1, wy0, wy1) in enumerate(rows):
        for ox, (x0, x1, wx0, wx1) in enumerate(cols):
            for c in range(channels):
                top = float(flat_src[y0, x0, c]) * wx0 + float(
                    flat_src[y0, x1, c]
                ) * wx1
                bot = float(flat_src[y1, x0, c]) * wx0 + float(
                    flat_src[y1, x1, c]
                ) * wx1
                value = top * wy0 + bot * wy1
                if is_u8:
                    flat_dst[oy, ox, c] = _round_u8(value)
                else:
                    flat_dst[oy, ox, c] = value
    return dst
