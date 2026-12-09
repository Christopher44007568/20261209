import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import unittest

import numpy as np

from distributed_agg import model


class TestModelGradients(unittest.TestCase):
    def test_grad_matches_finite_difference(self):
        rng = np.random.default_rng(3)
        n, d, h, o = 16, 5, 4, 2
        X = rng.normal(size=(n, d))
        Y = rng.normal(size=(n, o))
        params = model.init_params(d, h, o, seed=11)

        _, grads = model.loss_and_grad_sum(params, X, Y)
        eps = 1e-6
        for name in params:
            flat = params[name].ravel()
            g_flat = grads[name].ravel()
            idxs = rng.choice(flat.size, size=min(8, flat.size), replace=False)
            for i in idxs:
                orig = flat[i]
                flat[i] = orig + eps
                lp, _ = model.loss_and_grad_sum(params, X, Y)
                flat[i] = orig - eps
                lm, _ = model.loss_and_grad_sum(params, X, Y)
                flat[i] = orig
                num = (lp - lm) / (2 * eps)
                self.assertAlmostEqual(num, g_flat[i], places=5,
                                       msg=f"grad mismatch on {name}[{i}]")


if __name__ == "__main__":
    unittest.main()
