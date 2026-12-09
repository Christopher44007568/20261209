"""Streaming linear regression for out-of-order features and delayed labels.

Data contract
-------------
* Rows are identified by a caller-provided ``sample_id``.  Feature vectors
  and labels may arrive in any order and with arbitrary delay; a row only
  enters the sufficient statistics once both halves have arrived.
* Missing features are represented either by a sparse mapping
  ``{column: value}`` or by ``None`` inside a dense sequence.  Both mean the
  masked-zero convention: the missing entry contributes zero to the
  sufficient statistics.  This is identical to the batch reference, which
  guarantees the ``1e-8`` agreement requirement.
* Every accumulated state is a fixed-size function of the feature
  dimension, never of the number of observations.  Pending rows are held
  only while waiting for their missing half.
"""

from __future__ import annotations

import json
import math
import os
import tempfile

from .accumulate import CompensatedSum
from .solver import solve_centered_regression

STATE_VERSION = 1


def _is_finite(value: float) -> bool:
    return not math.isnan(value) and not math.isinf(value)


class OnlineLinearRegression:
    """Fixed-memory online OLS regressor with an implicit intercept."""

    def __init__(self, dimension: int):
        dimension = int(dimension)
        if dimension <= 0:
            raise ValueError("dimension must be a positive integer")
        self.dimension = dimension
        self._gram = [
            [CompensatedSum() for _ in range(dimension)] for _ in range(dimension)
        ]
        self._cross = [CompensatedSum() for _ in range(dimension)]
        self._column_sum = [CompensatedSum() for _ in range(dimension)]
        self._target_sum = CompensatedSum()
        self._count = 0
        self._pending_features = {}
        self._pending_labels = {}

    @property
    def n_observed(self) -> int:
        """Number of rows fully observed and folded into the statistics."""
        return self._count

    @property
    def n_pending(self) -> int:
        """Rows still waiting for their feature vector or label."""
        return len(self._pending_features) + len(self._pending_labels)

    def _parse_row(self, features):
        if isinstance(features, dict):
            row = [0.0] * self.dimension
            for raw_index, value in features.items():
                index = int(raw_index)
                if not 0 <= index < self.dimension:
                    raise ValueError(f"feature index {index} out of range")
                number = float(value)
                if not _is_finite(number):
                    raise ValueError("feature values must be finite")
                row[index] = number
            return row

        if len(features) != self.dimension:
            raise ValueError("feature vector length does not match model dimension")
        row = []
        for value in features:
            if value is None:
                row.append(0.0)
                continue
            number = float(value)
            if not _is_finite(number):
                raise ValueError("feature values must be finite")
            row.append(number)
        return row

    def _ingest(self, row, target: float) -> None:
        if not _is_finite(target):
            raise ValueError("target must be finite")
        self._target_sum.add(target)
        gram = self._gram
        for i, value in enumerate(row):
            self._column_sum[i].add(value)
            self._cross[i].add(value * target)
            for j in range(i, self.dimension):
                gram[i][j].add(value * row[j])
        self._count += 1

    def observe_features(self, sample_id, features) -> None:
        """Register a feature vector; it matches a label arriving later."""
        sample_id = str(sample_id)
        if sample_id in self._pending_features:
            raise ValueError(f"duplicate features for sample_id {sample_id!r}")
        row = self._parse_row(features)
        delayed_label = self._pending_labels.pop(sample_id, None)
        if delayed_label is not None:
            self._ingest(row, delayed_label)
        else:
            self._pending_features[sample_id] = row

    def observe_label(self, sample_id, target) -> None:
        """Register a label; it matches features that may not have arrived."""
        sample_id = str(sample_id)
        target = float(target)
        if not _is_finite(target):
            raise ValueError("target must be finite")
        if sample_id in self._pending_labels:
            raise ValueError(f"duplicate label for sample_id {sample_id!r}")
        delayed_row = self._pending_features.pop(sample_id, None)
        if delayed_row is not None:
            self._ingest(delayed_row, target)
        else:
            self._pending_labels[sample_id] = target

    def update(self, sample_id, features, target) -> None:
        """Convenience entry point for a complete ``(features, label)`` row."""
        sample_id = str(sample_id)
        row = self._parse_row(features)
        target = float(target)
        if (
            sample_id in self._pending_features
            or sample_id in self._pending_labels
        ):
            raise ValueError(f"sample_id {sample_id!r} already partially observed")
        self._ingest(row, target)

    def pending_ids(self):
        """Snapshot of sample IDs still waiting for a missing half."""
        return sorted(
            set(self._pending_features) | set(self._pending_labels)
        )

    def _dense_gram(self):
        gram = [
            [self._gram[i][j].value() for j in range(self.dimension)]
            for i in range(self.dimension)
        ]
        for i in range(self.dimension):
            for j in range(i):
                gram[i][j] = gram[j][i]
        return gram

    def coefficients(self):
        """Return ``(coefficients, intercept)`` fitted on observed rows.

        Before any complete row exists the model is an all-zero constant
        predictor rather than an undefined or non-finite result.
        """
        if self._count == 0:
            return [0.0] * self.dimension, 0.0
        coefficients, intercept = solve_centered_regression(
            self._dense_gram(),
            [item.value() for item in self._cross],
            [item.value() for item in self._column_sum],
            self._target_sum.value(),
            self._count,
        )
        if not all(_is_finite(value) for value in coefficients) or not _is_finite(
            intercept
        ):
            raise FloatingPointError("non-finite coefficient produced by solver")
        return coefficients, intercept

    def predict(self, features):
        """Predict one row using the current coefficients."""
        row = self._parse_row(features)
        coefficients, intercept = self.coefficients()
        return intercept + sum(
            coefficients[i] * row[i] for i in range(self.dimension)
        )

    def to_state(self) -> dict:
        """Serializable snapshot including rows pending at interruption."""
        return {
            "version": STATE_VERSION,
            "dimension": self.dimension,
            "count": self._count,
            "gram": [
                [self._gram[i][j].to_dict() for j in range(self.dimension)]
                for i in range(self.dimension)
            ],
            "cross": [item.to_dict() for item in self._cross],
            "column_sum": [item.to_dict() for item in self._column_sum],
            "target_sum": self._target_sum.to_dict(),
            "pending_features": [
                [sample_id, row]
                for sample_id, row in self._pending_features.items()
            ],
            "pending_labels": [
                [sample_id, target]
                for sample_id, target in self._pending_labels.items()
            ],
        }

    @classmethod
    def from_state(cls, state: dict) -> "OnlineLinearRegression":
        if int(state.get("version", -1)) != STATE_VERSION:
            raise ValueError("unsupported state version")
        model = cls(int(state["dimension"]))
        model._count = int(state["count"])
        model._gram = [
            [CompensatedSum.from_dict(cell) for cell in row]
            for row in state["gram"]
        ]
        model._cross = [CompensatedSum.from_dict(item) for item in state["cross"]]
        model._column_sum = [
            CompensatedSum.from_dict(item) for item in state["column_sum"]
        ]
        model._target_sum = CompensatedSum.from_dict(state["target_sum"])
        model._pending_features = {
            str(sample_id): [float(value) for value in row]
            for sample_id, row in state["pending_features"]
        }
        model._pending_labels = {
            str(sample_id): float(target)
            for sample_id, target in state["pending_labels"]
        }
        return model

    def save(self, path: str) -> None:
        """Atomically write the snapshot so an interruption cannot corrupt it."""
        directory = os.path.dirname(os.path.abspath(path)) or "."
        fd, temporary = tempfile.mkstemp(prefix=".online_lr-", dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self.to_state(), handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except BaseException:
            os.unlink(temporary)
            raise

    @classmethod
    def load(cls, path: str) -> "OnlineLinearRegression":
        with open(path, "r", encoding="utf-8") as handle:
            return cls.from_state(json.load(handle))
