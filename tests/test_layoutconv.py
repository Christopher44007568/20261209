"""Correctness contract tests for the layoutconv Python package.

Runs under pytest (``pytest tests -q``) and also as a plain script::

    python tests/test_layoutconv.py

All reference values use NumPy's own transpose, which defines the same
NCHW/NHWC element mapping.
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import layoutconv as lc  # noqa: E402


def _assert_equal(got: np.ndarray, want: np.ndarray) -> None:
    assert got.shape == want.shape, (got.shape, want.shape)
    assert got.dtype == want.dtype, (got.dtype, want.dtype)
    assert np.array_equal(got, want, equal_nan=True), "element mismatch"


def test_version_and_threads() -> None:
    assert lc.version() == "1.0.0"
    assert isinstance(lc.default_threads(), int) and lc.default_threads() >= 1
    assert lc.__version__ == "1.0.0"


def test_known_mapping_exact() -> None:
    x = np.arange(2 * 3 * 2 * 3, dtype=np.float32).reshape(2, 3, 2, 3)
    y = lc.nchw_to_nhwc(x)
    _assert_equal(y, np.transpose(x, (0, 2, 3, 1)))
    # Explicit spot checks of the interleaved channel axis.
    assert y[0, 0, 0, :].tolist() == [0.0, 6.0, 12.0]
    assert y[1, 1, 2, :].tolist() == [23.0, 29.0, 35.0]
    back = lc.nhwc_to_nchw(y)
    _assert_equal(back, x)


SHAPES = [
    (1, 1, 1, 1),
    (1, 3, 1, 1),
    (1, 1, 2, 3),
    (2, 3, 4, 5),
    (3, 1, 7, 11),
    (1, 64, 8, 8),
    (4, 3, 32, 32),
    (2, 256, 7, 7),
    (1, 3, 224, 224),
]
DTYPES = [np.float32, np.float64, np.int32, np.int64, np.uint8, np.int8,
          np.uint16, np.float16, np.complex64]


def _make(shape, dtype, rng):
    if dtype == np.complex64:
        return (rng.random(shape) + 1j * rng.random(shape)).astype(dtype)
    if dtype == np.float16:
        return rng.standard_normal(shape).astype(dtype)
    if np.issubdtype(dtype, np.integer):
        return rng.integers(-1000, 1000, size=shape, dtype=np.int64).astype(dtype)
    return rng.standard_normal(shape).astype(dtype)


def test_all_shapes_and_dtypes() -> None:
    rng = np.random.default_rng(20261209)
    for shape in SHAPES:
        for dtype in DTYPES:
            x = _make(shape, dtype, rng)
            x_before = x.copy()
            y = lc.nchw_to_nhwc(x)
            _assert_equal(y, np.transpose(x, (0, 2, 3, 1)))
            z = lc.nhwc_to_nchw(y)
            _assert_equal(z, x)
            _assert_equal(x, x_before)  # input untouched


def test_dimension_one_axes() -> None:
    for shape in [(1, 1, 1, 1), (1, 3, 1, 1), (2, 1, 16, 16),
                  (1, 128, 1, 1), (4, 1, 3, 1)]:
        x = np.random.default_rng(1).integers(0, 256, shape, dtype=np.uint8)
        y = lc.nchw_to_nhwc(x)
        _assert_equal(y, np.transpose(x, (0, 2, 3, 1)))
        _assert_equal(lc.nhwc_to_nchw(y), x)


def test_empty_tensors() -> None:
    for shape in [(0, 3, 4, 5), (2, 0, 4, 5), (2, 3, 0, 5),
                  (2, 3, 4, 0), (0, 0, 0, 0)]:
        x = np.empty(shape, dtype=np.float32)
        y = lc.nchw_to_nhwc(x)
        _assert_equal(y, np.transpose(x, (0, 2, 3, 1)))
        assert y.flags.c_contiguous
        _assert_equal(lc.nhwc_to_nchw(y), x)


STRIDED_VIEWS = [
    lambda b: b[:, :, ::2, :],
    lambda b: b[:, :, :, ::3],
    lambda b: b[:, ::2, :, :],
    lambda b: b[::2, :, 1::2, 2::2],
    lambda b: b[:, :, ::-1, :],
    lambda b: b[:, :, :, ::-1],
    lambda b: b[0:4:2, 1:8:3, 2:16:5, 3:16:4],
    lambda b: np.transpose(b, (0, 3, 1, 2)),
    lambda b: b[:, :, 0:1, :],
    lambda b: b[:, :, :, 5:6],
    lambda b: b[:, 0:1, :, :],
]


def test_non_contiguous_slices() -> None:
    base = np.random.default_rng(7).standard_normal((4, 8, 16, 16)).astype(
        np.float32)
    for index, make_view in enumerate(STRIDED_VIEWS):
        view = make_view(base)
        snapshot = np.ascontiguousarray(view)
        assert not view.flags.c_contiguous or view.shape in [(4, 8, 16, 16)]

        got_n = lc.nchw_to_nhwc(view)
        _assert_equal(got_n, np.transpose(view, (0, 2, 3, 1)))
        back_n = lc.nhwc_to_nchw(got_n)
        _assert_equal(back_n, snapshot)

        got_h = lc.nhwc_to_nchw(view)
        _assert_equal(got_h, np.transpose(view, (0, 3, 1, 2)))
        back_h = lc.nchw_to_nhwc(got_h)
        _assert_equal(back_h, snapshot)


def test_input_not_mutated_under_repeated_calls() -> None:
    rng = np.random.default_rng(11)
    x = rng.standard_normal((2, 16, 32, 32)).astype(np.float32)
    original = x.copy()
    checksum_before = x.tobytes()
    cur = x
    for _ in range(30):
        cur = lc.nchw_to_nhwc(cur) if _ % 2 == 0 else lc.nhwc_to_nchw(cur)
    # 30 alternating conversions: even count ends back in NCHW.
    _assert_equal(cur, original)
    assert x.tobytes() == checksum_before
    _assert_equal(x, original)


def test_repeated_same_conversion_identical() -> None:
    x = np.random.default_rng(3).standard_normal((2, 5, 9, 7)).astype(
        np.float64)
    first = lc.nchw_to_nhwc(x)
    for _ in range(20):
        again = lc.nchw_to_nhwc(x)
        _assert_equal(again, first)


def test_all_permutations() -> None:
    x = np.random.default_rng(5).standard_normal((2, 3, 4, 5)).astype(
        np.float64)
    for axes in itertools.permutations(range(4)):
        got = lc.permute(x, axes)
        _assert_equal(got, np.transpose(x, axes))


def test_same_layout_returns_copy() -> None:
    x = np.random.default_rng(9).integers(0, 100, (2, 3, 4, 5), dtype=np.int32)
    y = lc.convert(x, "NCHW", "NCHW")
    _assert_equal(y, x)
    assert y is not x
    y[0, 0, 0, 0] = -1
    assert x[0, 0, 0, 0] != -1


def test_thread_counts_agree() -> None:
    x = np.random.default_rng(13).standard_normal((1, 8, 32, 32)).astype(
        np.float32)
    reference = np.transpose(x, (0, 2, 3, 1))
    for threads in (1, 2, 4, 8, 0):
        _assert_equal(lc.nchw_to_nhwc(x, threads=threads), reference)


def test_out_parameter() -> None:
    x = np.random.default_rng(17).standard_normal((2, 3, 8, 8)).astype(
        np.float32)
    expected_shape = (2, 8, 8, 3)
    out = np.empty(expected_shape, dtype=np.float32)
    result = lc.nchw_to_nhwc(x, out=out)
    assert result is out
    _assert_equal(out, np.transpose(x, (0, 2, 3, 1)))


def test_layout_name_case_insensitive() -> None:
    x = np.zeros((1, 3, 2, 2), dtype=np.float32)
    y1 = lc.convert(x, "nchw", "Nhwc")
    y2 = lc.convert(x, "N-CHW", "NH_WC")
    _assert_equal(y1, y2)


def test_invalid_arguments() -> None:
    x = np.zeros((3, 4), dtype=np.float32)
    try:
        lc.nchw_to_nhwc(x)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for ndim=2")

    x4 = np.zeros((1, 3, 2, 2), dtype=np.float32)
    for bad in ("NCH", "HWC", "NCWH", ""):
        try:
            lc.convert(x4, bad, "NHWC")
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"expected error for layout {bad!r}")

    try:
        lc.permute(x4, (0, 1, 2, 2))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for bad permutation")

    bad_out = np.empty((1, 2, 2, 4), dtype=np.float32)
    try:
        lc.nchw_to_nhwc(x4, out=bad_out)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for mismatched out shape")


def test_nan_inf_bit_patterns_preserved() -> None:
    x = np.array([[[[np.nan, np.inf], [-np.inf, 1.5]]]], dtype=np.float32)
    y = lc.nchw_to_nhwc(x)
    want = np.transpose(x, (0, 2, 3, 1))
    assert np.isnan(y).tobytes() == np.isnan(want).tobytes()
    assert np.array_equal(y, want, equal_nan=True)
    assert y.dtype == np.float32


def _run_all() -> int:
    tests = [(name, obj) for name, obj in sorted(globals().items())
             if name.startswith("test_") and callable(obj)]
    passed = 0
    for name, fn in tests:
        fn()
        print(f"  [ok] {name}")
        passed += 1
    print(f"{passed} test functions passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
