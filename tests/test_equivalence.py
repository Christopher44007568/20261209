import unittest

from actrecompute.counters import RecomputeCounters
from actrecompute.data import batch_for_step
from actrecompute.memory import MemoryLedger
from actrecompute.model import DeterministicMLP
from actrecompute.planning import SELECTIVE, SAVE_ALL, UNIFORM
from actrecompute.tensorops import mean_squared_loss

try:  # Support both package-style and ``unittest discover -s tests``.
    from .common import make_trainer, parameter_max_abs_diff, small_model
except ImportError:  # pragma: no cover - discovery import path
    from common import make_trainer, parameter_max_abs_diff, small_model


def run_raw(trainer, mode, **plan_kwargs):
    plan = trainer.plan_for(mode, **plan_kwargs)
    counters = RecomputeCounters(step=0)
    counters.record_plan(plan, 0)
    ledger = MemoryLedger(trainer.config.model.dtype_bytes)
    ledger.add_fixed_bytes(trainer.fixed_bytes)
    ledger.begin_step()
    if mode == SAVE_ALL:
        loss = trainer._run_baseline(plan, counters, ledger, None, 0)
    else:
        loss = trainer._run_recompute(plan, counters, ledger, None, 0)
    snapshot = ledger.end_step()
    return loss, trainer.grads, snapshot, counters


def assert_nested_equal(left, right):
    if isinstance(left, list):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_nested_equal(a, b)
    else:
        assert left == right, (left, right)


class EquivalenceTests(unittest.TestCase):
    def test_all_strategies_match_baseline_after_one_optimizer_step(self):
        baseline = make_trainer(SAVE_ALL)
        baseline_result = baseline.train_step()
        cases = [
            (UNIFORM, {"window": 1}),
            (UNIFORM, {"window": 2}),
            (UNIFORM, {"window": 3}),
            (UNIFORM, {"window": 4}),
            (SELECTIVE, {"save_budget": 0}),
            (SELECTIVE, {"save_budget": 1}),
            (SELECTIVE, {"save_budget": 2}),
            (SELECTIVE, {"save_budget": 4}),
        ]
        for mode, kwargs in cases:
            with self.subTest(mode=mode, **kwargs):
                recomputed = make_trainer(mode, **kwargs)
                result = recomputed.train_step()
                self.assertEqual(result.loss, baseline_result.loss)
                self.assertEqual(
                    parameter_max_abs_diff(baseline, recomputed), 0.0
                )
                self.assertEqual(
                    recomputed.optimizer.state_dict(),
                    baseline.optimizer.state_dict(),
                )

    def test_raw_gradients_are_exactly_equal(self):
        config = small_model(layers=8, width=6, batch_size=10, seed=202)
        baseline = make_trainer(SAVE_ALL, model=config)
        base_loss, base_grads, base_memory, _ = run_raw(baseline, SAVE_ALL)

        for mode, kwargs in [
            (UNIFORM, {"window": 2}),
            (UNIFORM, {"window": 3}),
            (SELECTIVE, {"save_budget": 2}),
        ]:
            recomputed = make_trainer(mode, model=config, **kwargs)
            loss, grads, memory, _ = run_raw(recomputed, mode, **kwargs)
            self.assertEqual(loss, base_loss)
            self.assertEqual(memory.live_dynamic_bytes, 0)
            assert_nested_equal(grads, base_grads)

    def test_multi_step_parameter_trajectory_is_bitwise_identical(self):
        config = small_model(layers=10, width=8, batch_size=12, seed=303)
        reference = make_trainer(SAVE_ALL, model=config)
        recomputed = make_trainer(SELECTIVE, model=config, save_budget=2)
        reference_losses = []
        recomputed_losses = []
        for _ in range(6):
            reference_losses.append(reference.train_step().loss)
            recomputed_losses.append(recomputed.train_step().loss)
        self.assertEqual(reference_losses, recomputed_losses)
        self.assertEqual(parameter_max_abs_diff(reference, recomputed), 0.0)
        self.assertEqual(
            reference.optimizer.state_dict(), recomputed.optimizer.state_dict()
        )

    def test_analytic_gradients_pass_finite_difference(self):
        config = small_model(layers=2, width=3, batch_size=2, seed=404)
        trainer = make_trainer(SAVE_ALL, model=config)
        _, analytic_grads, _, _ = run_raw(trainer, SAVE_ALL)
        x, target = batch_for_step(config, 0)

        def loss_for(model: DeterministicMLP) -> float:
            ledger = MemoryLedger(config.dtype_bytes)
            prediction, caches = model.forward_full(x, ledger)
            value = mean_squared_loss(prediction, target)
            for cache in caches:
                cache.release()
            return value

        numerical_model = DeterministicMLP(config)
        epsilon = 1.0e-5
        checked = 0
        for layer_index, layer in enumerate(numerical_model.layers):
            for i in range(config.width):
                for j in range(config.width):
                    original = layer.weight[i][j]
                    layer.weight[i][j] = original + epsilon
                    plus = loss_for(numerical_model)
                    layer.weight[i][j] = original - epsilon
                    minus = loss_for(numerical_model)
                    layer.weight[i][j] = original
                    numerical = (plus - minus) / (2.0 * epsilon)
                    analytic = analytic_grads[layer_index][0][i][j]
                    self.assertLess(
                        abs(numerical - analytic),
                        2.0e-5,
                        msg=(layer_index, i, j, numerical, analytic),
                    )
                    checked += 1
            for j in range(config.width):
                original = layer.bias[j]
                layer.bias[j] = original + epsilon
                plus = loss_for(numerical_model)
                layer.bias[j] = original - epsilon
                minus = loss_for(numerical_model)
                layer.bias[j] = original
                numerical = (plus - minus) / (2.0 * epsilon)
                analytic = analytic_grads[layer_index][1][j]
                self.assertLess(abs(numerical - analytic), 2.0e-5)
                checked += 1
        self.assertEqual(checked, 2 * (config.width * config.width + config.width))


if __name__ == "__main__":
    unittest.main()
