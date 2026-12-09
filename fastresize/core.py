"""Public resize API: C++ kernel with a NumPy fallback."""

from __future__ import annotations

import numpy as np

from ._native import native_resize
from .numpy_impl import resize_numpy
from .reference import resize_py

_SUPPORTED = (np.uint8, np.float32)


def _normalize_shape(src, out_shape):
    if src.ndim == 2:
        if len(out_shape) != 2:
            raise ValueError("2-D image needs an (H, W) out_shape")
        return int(out_shape[0]), int(out_shape[1]), src.shape[1]
    if src.ndim == 3:
        if len(out_shape) not in (2, 3):
            raise ValueError("3-D image needs an (H, W) or (H, W, C) out_shape")
        dst_h, dst_w = int(out_shape[0]), int(out_shape[1])
        channels = src.shape[2]
        if len(out_shape) == 3 and int(out_shape[2]) != channels:
            raise ValueError("channel count cannot change during resize")
        return dst_h, dst_w, channels
    raise ValueError("image must be 2-D (H, W) or 3-D (H, W, C)")


def _validate(src):
    if not isinstance(src, np.ndarray):
        raise TypeError("src must be a numpy.ndarray")
    if src.dtype not in _SUPPORTED:
        raise TypeError(f"unsupported dtype {src.dtype}; use uint8 or float32")
    if src.ndim not in (2, 3):
        raise ValueError("image must be 2-D (H, W) or 3-D (H, W, C)")
    if src.size == 0:
        raise ValueError("empty source image is not resizable")
    if src.ndim == 3 and src.shape[2] <= 0:
        raise ValueError("image must have at least one channel")


def resize(src, out_shape, backend="native"):
    """Resize a single image with bilinear interpolation.

    Parameters
    ----------
    src: np.ndarray
        uint8/float32 array of shape (H, W) or (H, W, C), C-contiguous.
    out_shape: tuple
        (new_h, new_w) or (new_h, new_w, C). Dimensions must be positive.
    backend: {"native", "numpy", "python"}
        "native" uses the C++ shared library (default).
    """
    _validate(src)
    dst_h, dst_w, channels = _normalize_shape(src, out_shape)
    if dst_h <= 0 or dst_w <= 0:
        raise ValueError("output dimensions must be positive")

    if backend == "python":
        shape = (dst_h, dst_w) if src.ndim == 2 else (dst_h, dst_w, channels)
        return resize_py(np.ascontiguousarray(src), shape)
    if backend == "numpy":
        shape = (dst_h, dst_w) if src.ndim == 2 else (dst_h, dst_w, channels)
        return resize_numpy(np.ascontiguousarray(src), shape)
    if backend != "native":
        raise ValueError("backend must be one of: native, numpy, python")

    src_c = np.ascontiguousarray(src)
    out_shape_full = (
        (dst_h, dst_w) if src_c.ndim == 2 else (dst_h, dst_w, channels)
    )
    dst = np.empty(out_shape_full, dtype=src_c.dtype)
    return native_resize(src_c, dst)


def resize_batch(images, out_shapes, backend="native"):
    """Resize a batch of images in one call.

    Parameters
    ----------
    images: sequence of np.ndarray
        Images may have differing sizes, dtypes and channel counts; each is
        validated independently.
    out_shapes: sequence of tuples
        One output shape per image.
    backend: {"native", "numpy", "python"}
        Kernel used for every image in the batch.
    """
    if len(images) != len(out_shapes):
        raise ValueError("images and out_shapes must have equal length")
    return [resize(img, shape, backend=backend)
            for img, shape in zip(images, out_shapes)]
