import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import unittest

import numpy as np

from distributed_agg import model, SingleProcessTrainer, MultiWorkerTrainer
from distributed_agg.aggregator import aggregate
from distributed_agg.partition import uneven_shard_sizes

TOL = 1e-5
N_STEPS = 5


def make_data(seed=42, n=6000, d=40, h=32, o=3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    Y = rng.normal(size=(n, o))
    params = model.init_params(d, h, o, seed=7)
    return X, Y, params


def max_rel_err(a_params, b_params):
    worst = 0.0
    for name in a_params:
        ref = b_params[name]
        denom = np.maximum(np.abs(ref), 1e-12)
        worst = max(worst, float(np.max(np.abs(a_params[name] - ref) / denom)))
    return worst


class TestUnevenShardAggregation(unittest.TestCase):
    def test_weighted_aggregation_matches_full_batch(self):
        X, Y, params = make_data()
        loss_sum, grad_sums = model.loss_and_grad_sum(params, X, Y)
        n = X.shape[0]
        sizes = uneven_shard_sizes(n, 4, seed=1)
        results = []
        start = 0
        for size in sizes:
            sl = slice(start, start + size)
            ls, gs = model.loss_and_grad_sum(params, X[sl], Y[sl])
            results.append((ls, gs, size))
            start += size
        loss, grads = aggregate(results)
        self.assertAlmostEqual(loss, loss_sum / n, places=12)
        for name in grads:
            np.testing.assert_allclose(grads[name], grad_sums[name] / n,
                                       rtol=1e-12, atol=1e-12)

    def test_naive_mean_of_means_would_be_wrong(self):
        # Guard: with uneven shards, mean-of-means differs from the
        # correct weighted result, proving the test setup exercises
        # the uneven-shard code path.
        X, Y, params = make_data()
        n = X.shape[0]
        sizes = uneven_shard_sizes(n, 4, seed=1)
        self.assertGreater(max(sizes) / min(sizes), 1.5)
        start = 0
        means = []
        for size in sizes:
            sl = slice(start, start + size)
            _, gs = model.loss_and_grad_sum(params, X[sl], Y[sl])
            means.append(gs["W2"] / size)
            start += size
        naive = np.mean(means, axis=0)
        _, grad_sums = model.loss_and_grad_sum(params, X, Y)
        correct = grad_sums["W2"] / n
        self.assertGreater(
            float(np.max(np.abs(naive - correct) / np.maximum(np.abs(correct), 1e-12))),
            1e-3,
        )


class TestMultiWorkerCorrectness(unittest.TestCase):
    def run_workers(self, n_workers):
        X, Y, params = make_data()
        sizes = uneven_shard_sizes(X.shape[0], n_workers, seed=1)
        baseline = SingleProcessTrainer(params, X, Y, lr=0.05)
        multi = MultiWorkerTrainer(params, X, Y, n_workers, lr=0.05,
                                   shard_sizes=sizes)
        try:
            for _ in range(N_STEPS):
                ref_loss = baseline.step()
                got_loss = multi.step()
            self.assertAlmostEqual(got_loss, ref_loss, places=10)
            err = max_rel_err(multi.params, baseline.params)
            self.assertLessEqual(err, TOL,
                                 f"{n_workers} workers: rel err {err:.3e}")
            return err
        finally:
            multi.close()

    def test_2_workers(self):
        self.run_workers(2)

    def test_4_workers(self):
        self.run_workers(4)

    def test_8_workers(self):
        self.run_workers(8)


if __name__ == "__main__":
    unittest.main()
