"""layoutconv: fast, exact C++ NCHW <-> NHWC 4D tensor layout conversion.

Quick start::

    import numpy as np
    import layoutconv as lc

    nchw = np.random.randn(8, 32, 56, 56).astype(np.float32)
    nhwc = lc.nchw_to_nhwc(nchw)          # shape (8, 56, 56, 32)
    back = lc.nhwc_to_nchw(nhwc)         # shape (8, 32, 56, 56)
    assert np.array_equal(back, nchw)

Non-contiguous slices and dimension-one axes follow the source strides exactly;
the input array is never modified.
"""

from __future__ import annotations

from ._native import native_default_threads, native_version
from .core import (
    NHWC,
    NCHW,
    LAYOUTS,
    Layout,
    LayoutConvError,
    convert,
    convert_layout,
    default_threads,
    nhwc_to_nchw,
    nchw_to_nhwc,
    permute,
    version,
)

__version__ = "1.0.0"

__all__ = [
    "NHWC",
    "NCHW",
    "LAYOUTS",
    "Layout",
    "LayoutConvError",
    "__version__",
    "convert",
    "convert_layout",
    "default_threads",
    "nhwc_to_nchw",
    "nchw_to_nhwc",
    "permute",
    "version",
    "native_version",
    "native_default_threads",
]
