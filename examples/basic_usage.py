"""Quick tour of the online covariance API."""

import math

from online_cov import CovarianceAccumulator, merge

# Three variables; None / NaN mark missing readings.
rows = [
    [1.0, 2.0, 3.0],
    [2.0, None, 6.0],
    [3.0, 6.0, math.nan],
    [4.0, 8.0, 12.0],
]

acc = CovarianceAccumulator(k=3, nan_policy="pairwise").update_many(rows)
print("means:", [round(v, 3) for v in acc.means()])
print("variance of x0:", round(acc.variance(0), 3))
print("covariance(x0, x1):", round(acc.covariance(0, 1), 3))
print("correlation(x0, x1):", round(acc.correlation(0, 1), 3))
print("pair count x0/x1:", acc.pair_count(0, 1))

# Merge partial accumulators from distributed workers in any order.
worker_a = CovarianceAccumulator(3).update_many(rows[:2])
worker_b = CovarianceAccumulator(3).update_many(rows[2:])
combined = merge(worker_a, worker_b)
print("merged covariance matrix:")
for line in combined.covariance_matrix():
    print("  ", [round(v, 3) for v in line])

# Snapshot state for checkpointing / network transfer.
snapshot = acc.to_dict()
restored = CovarianceAccumulator.from_dict(snapshot)
assert restored.covariance(0, 1) == acc.covariance(0, 1)
print("serialization round-trip OK")

