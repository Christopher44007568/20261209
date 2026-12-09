import unittest

from gradient_accumulation import GradientAccumulator, MLP, SGD, make_synthetic_batch
from gradient_accumulation.model import parameter_max_abs_diff


class AccumulatorTests(unittest.TestCase):
    def setUp(self):
        self.inputs, self.targets = make_synthetic_batch(
            13, input_dim=5, output_dim=3, seed=21
        )

    def _models(self, segments):
        initial = MLP((5, 6, 3), seed=9).params
        full_model = MLP.from_params(initial)
        acc_model = MLP.from_params(initial)
        full_opt = SGD(full_model.params, lr=0.02)
        acc_opt = SGD(acc_model.params, lr=0.02)
        accumulator = GradientAccumulator(acc_model, acc_opt, num_segments=segments)
        return full_model, full_opt, accumulator

    def _assert_matches_full_gradients(self, segments):
        full_model, _, accumulator = self._models(segments)
        loss_sum, grads = full_model.loss_and_grad_sum(self.inputs, self.targets)
        grads.scale_(1.0 / len(self.inputs))
        result = accumulator.accumulate_batch(self.inputs, self.targets)
        self.assertAlmostEqual(result.loss_sum, loss_sum, places=12)
        error = parameter_max_abs_diff(grads, accumulator.normalized_grads())
        self.assertLessEqual(error, 1e-12)

    def test_segment_counts_match_full_batch_gradients(self):
        for segments in (1, 2, 3, 7, 13):
            with self.subTest(segments=segments):
                self._assert_matches_full_gradients(segments)

    def test_step_applies_one_update_and_resets(self):
        full_model, full_opt, accumulator = self._models(4)
        loss_sum, grads = full_model.loss_and_grad_sum(self.inputs, self.targets)
        grads.scale_(1.0 / len(self.inputs))
        full_opt.step(grads)
        accumulator.accumulate_batch(self.inputs, self.targets)
        mean_loss = accumulator.step()

        self.assertAlmostEqual(mean_loss, loss_sum / len(self.inputs))
        self.assertEqual(accumulator.update_count, 1)
        self.assertEqual(accumulator.optimizer.steps, 1)
        self.assertEqual(accumulator.pending_samples, 0)
        self.assertLessEqual(
            parameter_max_abs_diff(full_model.params, accumulator.model.params),
            1e-12,
        )

    def test_independent_micro_batches_are_sample_weighted(self):
        full_model, _, accumulator = self._models(1)
        loss_sum, grads = full_model.loss_and_grad_sum(self.inputs, self.targets)
        grads.scale_(1.0 / len(self.inputs))
        for begin, end in ((0, 3), (3, 5), (5, 13)):
            accumulator.accumulate(self.inputs[begin:end], self.targets[begin:end])
        self.assertEqual(accumulator.pending_samples, 13)
        self.assertEqual(accumulator.pending_segments, 3)
        self.assertLessEqual(
            parameter_max_abs_diff(grads, accumulator.normalized_grads()), 1e-12
        )

    def test_empty_batches_and_bad_segment_counts_are_rejected(self):
        model = MLP((5, 6, 3), seed=9)
        accumulator = GradientAccumulator(model, SGD(model.params), num_segments=4)
        with self.assertRaises(ValueError):
            accumulator.accumulate([], [])
        with self.assertRaises(ValueError):
            accumulator.accumulate_batch(self.inputs, self.targets, num_segments=14)
        with self.assertRaises(ValueError):
            accumulator.accumulate(self.inputs, self.targets[:-1])
        with self.assertRaises(ValueError):
            accumulator.step()


if __name__ == "__main__":
    unittest.main()
