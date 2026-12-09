"""Basic NCHW <-> NHWC usage for layoutconv.

Run:  python examples/basic_usage.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import layoutconv as lc


def main() -> None:
    rng = np.random.default_rng(0)

    # A typical PyTorch-style NCHW activation: (batch, channels, height, width).
    nchw = rng.standard_normal((2, 32, 56, 56)).astype(np.float32)
    print("input NCHW shape:", nchw.shape, "contiguous:", nchw.flags.c_contiguous)

    # Convert to TensorFlow-style NHWC. The result is a new C-contiguous array;
    # the input is never modified.
    nhwc = lc.nchw_to_nhwc(nchw)
    print("output NHWC shape:", nhwc.shape, "contiguous:", nhwc.flags.c_contiguous)

    # Exact round trip.
    restored = lc.nhwc_to_nchw(nhwc)
    print("round-trip exact:", np.array_equal(restored, nchw))

    # Non-contiguous slice: every stride is honoured, no copy of the view needed
    # on the Python side.
    sliced = nchw[:, :, ::2, ::2]
    sliced_nhwc = lc.nchw_to_nhwc(sliced)
    reference = np.transpose(sliced, (0, 2, 3, 1))
    print("sliced view conversion exact:", np.array_equal(sliced_nhwc, reference))

    # Dimension-one axes and empty tensors are first-class.
    one = np.ones((1, 3, 1, 1), dtype=np.float32)
    print("dim-1 conversion:", lc.nchw_to_nhwc(one).shape)
    empty = np.empty((0, 3, 8, 8), dtype=np.float32)
    print("empty conversion shape:", lc.nchw_to_nhwc(empty).shape)

    # Generic permutation API (same convention as numpy.transpose).
    permuted = lc.permute(nchw, (0, 2, 3, 1))
    print("generic permute matches:", np.array_equal(permuted, nhwc))

    print(f"layoutconv {lc.__version__} / native {lc.version()}")


if __name__ == "__main__":
    main()
