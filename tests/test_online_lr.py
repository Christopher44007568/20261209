"""Requirement-level tests for the online linear regression component.

The suite uses only the standard library and runs with
``python3 -m unittest discover -s tests``.
"""

from __future__ import annotations

import math
import os
import random
import tempfile
import unittest
import json

from online_lr import (
    NaiveRefitRegressor,
    OnlineLinearRegression,
    batch_linear_regression,
)


TOLERANCE = 1e-8


def relative_gap(left, right):
    """Max relative coefficient error, with a safe denominator for zeros."""
    gap = 0.0
    for a, b in zip(left, right):
        gap = max(gap, abs(a - b) / max(1.0, abs(b)))
    return gap


def make_stream(n_samples=1500, dimension=6, seed=17, scale_spread=1.0,
                correlation=0.0, noise=1e-3):
    rng = random.Random(seed)
    scales = [
        10.0 ** rng.uniform(-6 * scale_spread, 6 * scale_spread)
        for _ in range(dimension)
    ]
    true_beta = [rng.uniform(-3.0, 3.0) for _ in range(dimension)]
    true_intercept = rng.uniform(-5.0, 5.0)
    rows = []
    for _ in range(n_samples):
        shared = rng.gauss(0.0, 1.0)
        features = []
        for j in range(dimension):
            raw = rng.gauss(0.0, 1.0)
            if correlation:
                raw = correlation * shared + math.sqrt(1.0 - correlation ** 2) * raw
            features.append(raw * scales[j])
        target = (
            true_intercept
            + sum(true_beta[j] * features[j] for j in range(dimension))
            + noise * rng.gauss(0.0, 1.0)
        )
        rows.append((features, target))
    return rows, true_beta, true_intercept


def shuffled_online_fit(rows, dimension, seed=4):
    """Feed every row through a deliberately out-of-order stream."""
    rng = random.Random(seed)
    model = OnlineLinearRegression(dimension)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    split = len(indices) // 2
    for idx in indices[:split]:
        model.observe_features(f"f{idx}", rows[idx][0])
    for idx in indices[:split]:
        model.observe_label(f"f{idx}", rows[idx][1])
    for idx in indices[split:]:
        model.observe_label(f"l{idx}", rows[idx][1])
    for idx in indices[split:]:
        model.observe_features(f"l{idx}", rows[idx][0])
    return model


class AccuracyTests(unittest.TestCase):
    def test_matches_one_shot_batch_within_tolerance(self):
        rows, _, _ = make_stream(n_samples=2000, dimension=6)
        model = shuffled_online_fit(rows, 6)
        online_coef, online_intercept = model.coefficients()
        batch_coef, batch_intercept = batch_linear_regression(rows, 6)
        gap = relative_gap(online_coef, batch_coef)
        gap = max(
            gap,
            abs(online_intercept - batch_intercept)
            / max(1.0, abs(batch_intercept)),
        )
        self.assertLess(gap, TOLERANCE)
        self.assertTrue(all(math.isfinite(v) for v in online_coef))
        self.assertTrue(math.isfinite(online_intercept))

    def test_ordering_does_not_change_result(self):
        rows, _, _ = make_stream(n_samples=800, dimension=4, seed=23)
        first = shuffled_online_fit(rows, 4, seed=1).coefficients()
        second = shuffled_online_fit(rows, 4, seed=2).coefficients()
        self.assertEqual(first, second)

    def test_strongly_correlated_columns_stay_finite(self):
        rows, _, _ = make_stream(
            n_samples=1200, dimension=5, seed=9, correlation=1.0 - 1e-12
        )
        model = shuffled_online_fit(rows, 5, seed=11)
        coefficients, intercept = model.coefficients()
        batch_coefficients, batch_intercept = batch_linear_regression(rows, 5)
        self.assertTrue(all(math.isfinite(v) for v in coefficients))
        self.assertTrue(math.isfinite(intercept))
        self.assertLess(relative_gap(coefficients, batch_coefficients), TOLERANCE)
        self.assertLess(
            abs(intercept - batch_intercept)
            / max(1.0, abs(batch_intercept)),
            TOLERANCE,
        )


class RobustnessTests(unittest.TestCase):
    def test_extreme_scales_do_not_flip_or_overflow(self):
        rows, _, _ = make_stream(
            n_samples=1000, dimension=5, seed=13, scale_spread=1.0
        )
        model = shuffled_online_fit(rows, 5, seed=8)
        coefficients, intercept = model.coefficients()
        batch_coefficients, _ = batch_linear_regression(rows, 5)
        self.assertTrue(all(math.isfinite(v) for v in coefficients))
        self.assertLess(relative_gap(coefficients, batch_coefficients), TOLERANCE)
        for online, batch in zip(coefficients, batch_coefficients):
            if abs(batch) > 1e-12:
                self.assertEqual(math.copysign(1.0, online),
                                 math.copysign(1.0, batch))

    def test_missing_features_match_batch_masked_zero_convention(self):
        rng = random.Random(42)
        dense_rows = []
        sparse_rows = []
        none_rows = []
        for _ in range(900):
            features = [rng.gauss(0.0, 2.0) for _ in range(4)]
            target = sum(features) + 1.0 + rng.gauss(0.0, 0.01)
            masked = features[:]
            masked[1] = 0.0
            masked[3] = 0.0
            dense_rows.append((masked, target))
            sparse_rows.append(({0: features[0], 2: features[2]}, target))
            none_rows.append(
                ([features[0], None, features[2], None], target)
            )
        reference = batch_linear_regression(dense_rows, 4)
        sparse_model = shuffled_online_fit(sparse_rows, 4, seed=6)
        none_model = shuffled_online_fit(none_rows, 4, seed=7)
        for model in (sparse_model, none_model):
            coefficients, intercept = model.coefficients()
            self.assertTrue(all(math.isfinite(v) for v in coefficients))
            self.assertLess(
                relative_gap(coefficients, reference[0]), TOLERANCE
            )
            self.assertLess(
                abs(intercept - reference[1])
                / max(1.0, abs(reference[1])),
                TOLERANCE,
            )

    def test_non_finite_input_is_rejected(self):
        model = OnlineLinearRegression(3)
        with self.assertRaises(ValueError):
            model.update("a", [1.0, float("nan"), 2.0], 1.0)
        with self.assertRaises(ValueError):
            model.update("b", [1.0, 2.0, float("inf")], 1.0)
        with self.assertRaises(ValueError):
            model.update("c", [1.0, 2.0, 3.0], float("nan"))
        self.assertEqual(model.n_observed, 0)

    def test_resume_reproduces_batch_within_tolerance(self):
        rows, _, _ = make_stream(n_samples=1600, dimension=6, seed=21)
        model = OnlineLinearRegression(6)
        for index, (features, target) in enumerate(rows[:700]):
            model.observe_features(index, features)
            model.observe_label(index, target)
        model.observe_features("late", rows[700][0])
        model.observe_label("early", rows[701][1])

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "state.json")
            model.save(path)
            restored = OnlineLinearRegression.load(path)

        restored.observe_label("late", rows[700][1])
        restored.observe_features("early", rows[701][0])
        for index, (features, target) in enumerate(rows[702:], start=702):
            restored.update(index, features, target)
        coefficients, intercept = restored.coefficients()
        batch_coefficients, batch_intercept = batch_linear_regression(rows, 6)
        self.assertLess(relative_gap(coefficients, batch_coefficients), TOLERANCE)
        self.assertLess(
            abs(intercept - batch_intercept)
            / max(1.0, abs(batch_intercept)),
            TOLERANCE,
        )
        self.assertEqual(restored.n_pending, 0)


class StateLifecycleTests(unittest.TestCase):
    def test_core_state_size_is_independent_of_sample_count(self):
        dimension = 8
        rows, _, _ = make_stream(n_samples=400, dimension=dimension, seed=3)
        model = OnlineLinearRegression(dimension)
        model.update(0, rows[0][0], rows[0][1])
        small_state = model.to_state()
        for index, (features, target) in enumerate(rows[1:], start=1):
            model.update(index, features, target)
        large_state = model.to_state()
        core_keys = (
            "version", "dimension", "count", "gram", "cross",
            "column_sum", "target_sum",
        )
        small_core = {key: small_state[key] for key in core_keys}
        large_core = {key: large_state[key] for key in core_keys}
        self.assertEqual(dimension, len(large_core["gram"]))
        self.assertEqual(dimension, len(large_core["gram"][0]))
        self.assertEqual(dimension, len(large_core["cross"]))
        self.assertEqual(dimension, len(large_core["column_sum"]))
        structural_keys = ("gram", "cross", "column_sum", "target_sum")
        for key in structural_keys:
            self.assertEqual(
                structure(small_core[key]), structure(large_core[key])
            )

    def test_pending_buffer_is_released_after_matching(self):
        model = OnlineLinearRegression(2)
        model.observe_features("a", [1.0, 2.0])
        model.observe_label("b", 3.0)
        self.assertEqual(model.n_pending, 2)
        model.observe_label("a", 4.0)
        model.observe_features("b", [2.0, 1.0])
        self.assertEqual(model.n_pending, 0)
        self.assertEqual(model.n_observed, 2)

    def test_duplicate_delivery_is_rejected(self):
        model = OnlineLinearRegression(2)
        model.observe_features("a", [1.0, 2.0])
        with self.assertRaises(ValueError):
            model.observe_features("a", [1.0, 2.0])
        model.observe_label("b", 1.0)
        with self.assertRaises(ValueError):
            model.observe_label("b", 1.0)

    def test_empty_model_returns_finite_zero_coefficients(self):
        model = OnlineLinearRegression(3)
        coefficients, intercept = model.coefficients()
        self.assertEqual(coefficients, [0.0, 0.0, 0.0])
        self.assertEqual(intercept, 0.0)
        self.assertTrue(model.predict([1.0, 2.0, 3.0]) == 0.0)


def structure(payload):
    """Nested shape of a state payload, ignoring numeric values."""
    if isinstance(payload, list):
        return [structure(item) for item in payload]
    if isinstance(payload, dict):
        return {key: structure(value) for key, value in sorted(payload.items())}
    return type(payload).__name__


if __name__ == "__main__":
    unittest.main()

    def test_exact_duplicate_columns_are_handled(self):
        rng = random.Random(31)
        rows = []
        for _ in range(600):
            shared = rng.uniform(-10.0, 10.0)
            features = [shared, shared, rng.uniform(-2.0, 2.0)]
            target = 1.5 * shared + 0.8 * features[2] + 2.0
            rows.append((features, target))
        model = shuffled_online_fit(rows, 3, seed=5)
        coefficients, intercept = model.coefficients()
        batch_coefficients, batch_intercept = batch_linear_regression(rows, 3)
        self.assertTrue(all(math.isfinite(v) for v in coefficients))
        self.assertLess(relative_gap(coefficients, batch_coefficients), TOLERANCE)
        self.assertLess(
            abs(intercept - batch_intercept)
            / max(1.0, abs(batch_intercept)),
            TOLERANCE,
        )
