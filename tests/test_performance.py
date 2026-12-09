import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import time
import unittest

import numpy as np

from distributed_agg import model, SingleProcessTrainer, MultiWorkerTrainer
from distributed_agg.partition import uneven_shard_sizes

MAX_SLOWDOWN = 1.3
WARMUP_STEPS = 2
TIMED_STEPS = 5


def make_data(seed=42, n=60000, d=100, h=64, o=8):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    Y = rng.normal(size=(n, o))
    params = model.init_params(d, h, o, seed=7)
    return X, Y, params


def time_step(trainer):
    for _ in range(WARMUP_STEPS):
        trainer.step()
    samples = []
    for _ in range(TIMED_STEPS):
        t0 = time.perf_counter()
        trainer.step()
        samples.append(time.perf_counter() - t0)
    return float(np.median(samples))


class TestMultiWorkerPerformance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.Y, cls.params = make_data()
        cls.baseline_time = time_step(
            SingleProcessTrainer(cls.params, cls.X, cls.Y, lr=0.01)
        )

    def run_workers(self, n_workers):
        sizes = uneven_shard_sizes(self.X.shape[0], n_workers, seed=1)
        multi = MultiWorkerTrainer(self.params, self.X, self.Y, n_workers,
                                   lr=0.01, shard_sizes=sizes)
        try:
            elapsed = time_step(multi)
        finally:
            multi.close()
        ratio = elapsed / self.baseline_time
        print(f"\nworkers={n_workers} baseline={self.baseline_time*1e3:.1f}ms "
              f"multi={elapsed*1e3:.1f}ms ratio={ratio:.3f}")
        self.assertLessEqual(
            ratio, MAX_SLOWDOWN,
            f"{n_workers} workers: step time {ratio:.2f}x baseline > {MAX_SLOWDOWN}x",
        )

    def test_2_workers(self):
        self.run_workers(2)

    def test_4_workers(self):
        self.run_workers(4)

    def test_8_workers(self):
        self.run_workers(8)


if __name__ == "__main__":
    unittest.main()
