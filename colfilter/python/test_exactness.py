"""Exactness tests: hit rows must be precise across selectivities,
empty columns, nulls, dtypes and operators. Reference: numpy."""

import os
import tempfile

import numpy as np

import colfilter

RNG = np.random.default_rng(20261209)
OPS = ["==", "!=", "<", "<=", ">", ">="]


def reference(data, op, value, valid=None):
    if op == "==":
        mask = data == value
    elif op == "!=":
        mask = data != value
    elif op == "<":
        mask = data < value
    elif op == "<=":
        mask = data <= value
    elif op == ">":
        mask = data > value
    elif op == ">=":
        mask = data >= value
    if valid is not None:
        mask &= valid
    return np.flatnonzero(mask)


def indices(path, col, op, value):
    raw = colfilter.scan_indices(path, col, op, value)
    return np.frombuffer(raw, dtype=np.uint64)


def check(path, col, data, op, value, valid=None):
    got = indices(path, col, op, value)
    want = reference(data, op, value, valid)
    assert got.shape == want.shape and (got == want).all(), (
        f"MISMATCH col={col} op={op} value={value}: "
        f"got {got.shape} want {want.shape}"
    )
    cnt = colfilter.scan_count(path, col, op, value)
    assert cnt == want.shape[0], f"count mismatch: {cnt} vs {want.shape[0]}"
    # Zero-copy path must agree exactly.
    buf = np.empty(max(want.shape[0], 1), dtype=np.uint64)
    n = colfilter.scan_indices_into(path, col, op, value, buf)
    assert n == want.shape[0]
    assert (buf[:n] == want).all(), f"scan_indices_into mismatch col={col}"


def test_selectivities():
    n = 1_000_003  # odd size, crosses chunk boundaries
    with tempfile.TemporaryDirectory() as d:
        for dtype in (np.int64, np.int32, np.uint8, np.float64):
            col = f"c_{np.dtype(dtype).name}"
            for sel in (0.0, 0.001, 0.01, 0.5, 0.99, 1.0):
                if dtype == np.float64:
                    data = RNG.random(n)
                    k = int(sel * n)
                    data[:k] = 0.25  # only these match < 0.5
                    RNG.shuffle(data)
                    value = 0.5
                else:
                    lo, hi = (0, 100) if dtype != np.uint8 else (0, 255)
                    data = RNG.integers(lo, hi + 1, size=n, dtype=dtype)
                    keep = np.zeros(n, dtype=bool)
                    keep[: int(sel * n)] = True
                    RNG.shuffle(keep)
                    # Force exact selectivity: matching rows get 10, others 90.
                    data = np.where(keep, 10, 90).astype(dtype)
                    value = 50
                path = os.path.join(d, "t.colf")
                colfilter.write_file(path, [(col, data)])
                for op in OPS:
                    check(path, col, data, op, value)


def test_empty_columns():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "empty.colf")
        e64 = np.array([], dtype=np.int64)
        ef = np.array([], dtype=np.float64)
        colfilter.write_file(path, [("a", e64), ("b", ef)])
        meta = colfilter.info(path)
        assert meta["rows"] == 0
        for col in ("a", "b"):
            for op in OPS:
                assert colfilter.scan_count(path, col, op, 1.0) == 0
                assert indices(path, col, op, 1.0).size == 0
        # Zero rows alongside zero-byte validity bitmap.
        path2 = os.path.join(d, "empty_valid.colf")
        colfilter.write_file(path2, [("a", e64, np.array([], dtype=bool))])
        assert colfilter.scan_count(path2, "a", ">", 0) == 0


def test_nulls():
    n = 500_001
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "nulls.colf")
        data = RNG.integers(0, 1000, size=n, dtype=np.int64)
        valid = RNG.random(n) > 0.3
        valid[0] = False
        valid[-1] = False
        colfilter.write_file(path, [("x", data, valid)])
        for op in OPS:
            for value in (0, 500, 999, 1000, -1):
                check(path, "x", data, op, value, valid)


def test_threshold_edge_cases():
    n = 100_000
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "edge.colf")
        data = RNG.integers(-(2**62), 2**62, size=n, dtype=np.int64)
        data[0] = np.iinfo(np.int64).max
        data[1] = np.iinfo(np.int64).min
        colfilter.write_file(path, [("big", data)])
        values = [
            0, 1, -1, 2**62, -(2**62), 2**63 - 1, -(2**63),
            0.5, -0.5, 3.5, 1e30, -1e30, float("inf"), float("-inf"),
        ]
        for op in OPS:
            for value in values:
                check(path, "big", data, op, value)
        # Fractional thresholds on small ints.
        small = RNG.integers(0, 10, size=n, dtype=np.int32)
        colfilter.write_file(path, [("s", small)])
        for op in OPS:
            for value in (2.5, -0.5, 9.5, 10.0, 3.0):
                check(path, "s", small, op, value)
        # NaN: nothing matches except !=.
        fdata = RNG.random(n)
        fdata[:100] = np.nan
        colfilter.write_file(path, [("f", fdata)])
        for op in OPS:
            check(path, "f", fdata, op, float("nan"))


def test_multi_column_file():
    n = 250_000
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "multi.colf")
        a = RNG.integers(0, 50, size=n, dtype=np.int64)
        b = RNG.random(n)
        c = RNG.integers(0, 255, size=n, dtype=np.uint8)
        e = np.array([], dtype=np.int64)
        colfilter.write_file(path, [("a", a), ("b", b), ("c", c), ("empty", e)])
        meta = colfilter.info(path)
        assert meta["rows"] == n
        assert [c_["name"] for c_ in meta["columns"]] == ["a", "b", "c", "empty"]
        for op in OPS:
            check(path, "a", a, op, 25)
            check(path, "b", b, op, 0.5)
            check(path, "c", c, op, 128)
            assert colfilter.scan_count(path, "empty", op, 1) == 0


def test_missing_column_raises():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "x.colf")
        colfilter.write_file(path, [("a", np.arange(10, dtype=np.int64))])
        try:
            colfilter.scan_count(path, "nope", "==", 1)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for missing column")


if __name__ == "__main__":
    test_selectivities()
    print("selectivities OK")
    test_empty_columns()
    print("empty columns OK")
    test_nulls()
    print("nulls OK")
    test_threshold_edge_cases()
    print("threshold edges OK")
    test_multi_column_file()
    print("multi-column OK")
    test_missing_column_raises()
    print("missing column OK")
    print("ALL EXACTNESS TESTS PASSED")
