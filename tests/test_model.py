import unittest

from gradient_accumulation.model import MLP, make_synthetic_batch, parameter_max_abs_diff


class ModelGradientTests(unittest.TestCase):
    def test_sum_gradient_matches_finite_difference(self):
        model = MLP((4, 5, 2), seed=3)
        inputs, targets = make_synthetic_batch(6, 4, 2, seed=11)
        _, grads = model.loss_and_grad_sum(inputs, targets)
        eps = 1e-6
        checks = [
            ("W1", 0, 0),
            ("b1", 2, None),
            ("W2", 1, 3),
            ("b2", 0, None),
        ]
        for name, row, col in checks:
            if col is None:
                original = getattr(model.params, name)[row]
                getattr(model.params, name)[row] = original + eps
                plus, _ = model.loss_and_grad_sum(inputs, targets)
                getattr(model.params, name)[row] = original - eps
                minus, _ = model.loss_and_grad_sum(inputs, targets)
                getattr(model.params, name)[row] = original
                numeric = (plus - minus) / (2.0 * eps)
                analytic = getattr(grads, name)[row]
            else:
                original = getattr(model.params, name)[row][col]
                getattr(model.params, name)[row][col] = original + eps
                plus, _ = model.loss_and_grad_sum(inputs, targets)
                getattr(model.params, name)[row][col] = original - eps
                minus, _ = model.loss_and_grad_sum(inputs, targets)
                getattr(model.params, name)[row][col] = original
                numeric = (plus - minus) / (2.0 * eps)
                analytic = getattr(grads, name)[row][col]
            self.assertAlmostEqual(numeric, analytic, places=5)

    def test_parameter_diff_reports_largest_element(self):
        model = MLP((3, 4, 2), seed=5)
        other = model.params.clone()
        other.W1[1][2] += 0.25
        other.b2[0] -= 0.1
        self.assertAlmostEqual(parameter_max_abs_diff(model.params, other), 0.25)


if __name__ == "__main__":
    unittest.main()
