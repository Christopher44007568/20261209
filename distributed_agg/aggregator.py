"""Sample-count-weighted aggregation of worker losses and gradients.

Workers report *sums* over their shard (loss sum, gradient-of-sum,
sample count). Aggregation sums those across workers and normalizes
by the global sample count, so the result equals the full-batch
computation no matter how uneven the shards are. Averaging
per-worker means instead would bias the update toward small shards.
"""

from __future__ import annotations

import numpy as np


def aggregate_loss(loss_sums, counts):
    total = int(np.sum(counts))
    if total <= 0:
        raise ValueError("total sample count must be positive")
    return float(np.sum(loss_sums)) / total


def aggregate_grads(grad_sums_list, counts):
    total = int(np.sum(counts))
    if total <= 0:
        raise ValueError("total sample count must be positive")
    out = {}
    for name in grad_sums_list[0]:
        acc = np.zeros_like(grad_sums_list[0][name], dtype=np.float64)
        for grad_sums in grad_sums_list:
            acc += grad_sums[name]
        out[name] = acc / total
    return out


def aggregate(worker_results):
    """Aggregate [(loss_sum, grad_sums, count), ...] -> (loss, grads)."""
    loss_sums = [r[0] for r in worker_results]
    grad_sums_list = [r[1] for r in worker_results]
    counts = [r[2] for r in worker_results]
    return aggregate_loss(loss_sums, counts), aggregate_grads(grad_sums_list, counts)
