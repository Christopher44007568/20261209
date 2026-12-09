"""Latency and numerical-stability benchmarks.

Run:  python3 benchmarks/benchmark.py
"""

import math
import random
import statistics
import time

from online_cov import CovarianceAccumulator


def build_accumulator(rows, k):
    return CovarianceAccumulator(k).update_many(rows)


def make_rows(n, k, missing_frac, offset, scale, seed):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        shared = rng.gauss(0.0, 1.0)
        row = []
        for j in range(k):
            if rng.random() < missing_frac:
                row.append(None)
            else:
                row.append(offset + scale * (shared + 0.5 * rng.gauss(0, 1)))
        rows.append(row)
    return rows


def bench_merge_latency(k, n_per_side=2000, repeats=200):
    rows_a = make_rows(n_per_side, k, 0.3, 1e6, 3.0, seed=70)
    rows_b = make_rows(n_per_side, k, 0.3, -1e6, 3.0, seed=71)
    left = build_accumulator(rows_a, k)
    right = build_accumulator(rows_b, k)
    # Warm-up
    for _ in range(10):
        left.merge(right)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        left.merge(right)
        samples.append((time.perf_counter() - start) * 1000.0)
    return samples


def order_independence(k=6, n=2000, missing_frac=0.3):
    rows = make_rows(n, k, missing_frac, 1e9, 4.0, seed=80)
    rng = random.Random(81)
    blocks = []
    start = 0
    while start < n:
        size = rng.choice([10, 20, 35, 50, 80])
        blocks.append(build_accumulator(rows[start:start + size], k))
        start += size

    def left_fold():
        acc = blocks[0]
        for block in blocks[1:]:
            acc = acc.merge(block)
        return acc

    def right_fold():
        acc = blocks[-1]
        for block in blocks[-2::-1]:
            acc = block.merge(acc)
        return acc

    def tree_fold(items):
        if len(items) == 1:
            return items[0]
        mid = len(items) // 2
        return tree_fold(items[:mid]).merge(tree_fold(items[mid:]))

    shuffled = list(blocks)
    rng.shuffle(shuffled)
    results = [left_fold(), right_fold(), tree_fold(blocks),
               tree_fold(shuffled)]
    max_dev = 0.0
    base = results[0].covariance_matrix()
    for other in results[1:]:
        matrix = other.covariance_matrix()
        for i in range(k):
            for j in range(k):
                if not math.isnan(base[i][j]):
                    max_dev = max(max_dev, abs(base[i][j] - matrix[i][j]))
    return max_dev


def missing_rate_stability():
    rows = make_rows(3000, 5, 0.30, 1e6, 2.0, seed=90)
    acc = build_accumulator(rows, 5)
    finite_cells = sum(1 for row in rows for value in row if value is not None)
    return acc, finite_cells / (3000 * 5)


def main():
    print("=== merge latency (30% missing, +/-1e6 offset) ===")
    for k in (2, 6, 12):
        samples = bench_merge_latency(k)
        print(f"k={k:2d}  p50={statistics.median(samples):8.3f} ms  "
              f"p95={statistics.quantiles(samples, n=20)[18]:8.3f} ms  "
              f"max={max(samples):8.3f} ms")

    dev = order_independence()
    print("\n=== order independence ===")
    print(f"max abs covariance diff across 4 merge orders: {dev:.3e} "
          f"(budget 1e-8)")

    acc, observed_fraction = missing_rate_stability()
    print("\n=== 30% missing stability ===")
    print(f"observed fraction: {observed_fraction:.3f}")
    print(f"all means finite: {all(math.isfinite(acc.mean(i)) for i in range(5))}")
    print(f"all cov entries finite: "
          f"{all(math.isfinite(v) for row in acc.covariance_matrix() for v in row)}")


if __name__ == "__main__":
    main()

