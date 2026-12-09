"""Quick start for linearpost.

Run from the repository root:
    python3 examples/quickstart.py

Uses NumPy when available; otherwise falls back to the stdlib ``array`` API so
the demo runs in a minimal environment too.
"""

from __future__ import annotations

import array
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import linearpost as lp


def demo_numpy() -> None:
    import numpy as np

    rng = np.random.default_rng(7)
    # K=9 deliberately leaves a one-lane tail after the AVX2 blocks.
    x = rng.standard_normal((4, 9)).astype(np.float32)
    bias = rng.standard_normal(9).astype(np.float32)

    y = lp.postprocess(x, bias, activation="relu")
    expected = np.maximum(x + bias, 0.0)
    assert np.array_equal(y, expected), "numpy parity check failed"

    # Pre-allocated output: zero extra component allocations.
    out = np.empty_like(y)
    lp.postprocess(x, bias, activation="relu", out=out)
    assert np.array_equal(out, expected)

    # In-place variant keeps peak memory at one input buffer.
    x_inplace = x.copy()
    lp.postprocess_inplace(x_inplace, bias, "relu")
    assert np.array_equal(x_inplace, expected)

    print("[numpy] fused bias+ReLU (4x9, tail=1) matches np.maximum(x+b, 0)")
    print("        sample row:", np.round(y[0], 4).tolist())


def demo_stdlib() -> None:
    x = array.array("f", [1.0, -2.0, 3.0, -4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    bias = array.array("f", [0.5] * 9)
    y = lp.apply_flat(x, bias, 1, 9, activation="relu")
    assert list(y) == [1.5, 0.0, 3.5, 0.0, 5.5, 6.5, 7.5, 8.5, 9.5]
    print("[stdlib] array('f') fused bias+ReLU:", list(y))


def main() -> int:
    print(f"linearpost {lp.library_version()}, scratch={lp.kernel_scratch_bytes()} bytes")
    try:
        import numpy  # noqa: F401
    except ImportError:
        demo_stdlib()
    else:
        demo_numpy()
    print("quickstart OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
