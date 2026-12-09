"""Throughput benchmark: online updates versus the naive refit baseline.

The baseline stores every row and performs a full O(n d^2) refit after each
update, so its per-update cost grows with the number of observations.  The
online model only maintains fixed-size sufficient statistics per update and
defers the O(d^3) solve until the coefficients are requested.

Run with ``python3 benchmark.py``.
"""

from __future__ import annotations

import random
import time

from online_lr import NaiveRefitRegressor, OnlineLinearRegression, batch_linear_regression


def build_rows(n_samples, dimension, seed=99):
    rng = random.Random(seed)
    rows = []
    for _ in range(n_samples):
        features = [rng.gauss(0.0, rng.uniform(0.1, 10.0)) for _ in range(dimension)]
        target = (
            1.2
            + sum((j + 1) * 0.1 * features[j] for j in range(dimension))
            + rng.gauss(0.0, 0.05)
        )
        rows.append((features, target))
    return rows


def time_online(rows, dimension):
    model = OnlineLinearRegression(dimension)
    start = time.perf_counter()
    for index, (features, target) in enumerate(rows):
        model.update(index, features, target)
    coefficients, intercept = model.coefficients()
    elapsed = time.perf_counter() - start
    return elapsed, (coefficients, intercept)


def time_naive_refit(rows, dimension):
    baseline = NaiveRefitRegressor(dimension)
    start = time.perf_counter()
    for features, target in rows:
        baseline.update(features, target)
        baseline.fit()
    coefficients, intercept = baseline.fit()
    elapsed = time.perf_counter() - start
    return elapsed, (coefficients, intercept)


def main():
    dimension = 8
    n_samples = 220
    rows = build_rows(n_samples, dimension)

    online_elapsed, online_result = time_online(rows, dimension)
    naive_elapsed, naive_result = time_naive_refit(rows, dimension)
    batch_result = batch_linear_regression(rows, dimension)

    online_rate = n_samples / online_elapsed
    naive_rate = n_samples / naive_elapsed
    speedup = online_rate / naive_rate

    gap = max(
        abs(a - b) / max(1.0, abs(b))
        for a, b in zip(online_result[0], batch_result[0])
    )
    gap = max(
        gap,
        abs(online_result[1] - batch_result[1])
        / max(1.0, abs(batch_result[1])),
    )

    print(f"samples={n_samples} dimension={dimension}")
    print(f"online updates : {online_elapsed:8.4f}s  {online_rate:10.1f} rows/s")
    print(f"naive refit    : {naive_elapsed:8.4f}s  {naive_rate:10.1f} rows/s")
    print(f"speedup        : {speedup:8.2f}x (target >= 1.5x)")
    print(f"batch gap      : {gap:.3e} (limit 1e-8)")

    assert gap <= 1e-8, "accuracy gate failed; throughput result is invalid"
    assert speedup >= 1.5, "throughput target not reached"
    print("benchmark PASS")


if __name__ == "__main__":
    main()
