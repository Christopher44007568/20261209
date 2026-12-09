"""One-shot batch reference implementation and the naive refit baseline.

The batch reference uses exactly the same accumulation and solver rules as
:class:`online_lr.model.OnlineLinearRegression`, only the data traversal
order differs.  Matching this implementation within ``1e-8`` therefore
proves that incremental updates reproduce a one-shot fit.
"""

from __future__ import annotations

from .accumulate import CompensatedSum
from .solver import solve_centered_regression


def _materialize_row(features, dimension):
    """Expand sparse/masked input into a dense zero-filled float vector."""
    if isinstance(features, dict):
        row = [0.0] * dimension
        for index, value in features.items():
            row[int(index)] = float(value)
        return row
    if len(features) != dimension:
        raise ValueError("feature vector length does not match model dimension")
    return [float(value) for value in features]


def _accumulate(rows, dimension):
    gram = [[CompensatedSum() for _ in range(dimension)] for _ in range(dimension)]
    cross = [CompensatedSum() for _ in range(dimension)]
    column_sum = [CompensatedSum() for _ in range(dimension)]
    target_sum = CompensatedSum()
    count = 0

    for features, target in rows:
        row = _materialize_row(features, dimension)
        target = float(target)
        target_sum.add(target)
        for i, value in enumerate(row):
            column_sum[i].add(value)
            cross[i].add(value * target)
            for j in range(i, dimension):
                gram[i][j].add(value * row[j])
        count += 1

    gram_dense = [[gram[i][j].value() for j in range(dimension)] for i in range(dimension)]
    for i in range(dimension):
        for j in range(i):
            gram_dense[i][j] = gram_dense[j][i]
    return (
        gram_dense,
        [item.value() for item in cross],
        [item.value() for item in column_sum],
        target_sum.value(),
        count,
    )


def batch_linear_regression(rows, dimension: int):
    """Fit OLS with implicit intercept on a complete iterable of rows.

    Each row is ``(features, target)``; features may be a dense sequence or a
    sparse ``{column_index: value}`` mapping (missing columns are zero).
    Returns ``(coefficients, intercept)``.
    """
    gram, cross, column_sum, target_sum, count = _accumulate(list(rows), dimension)
    return solve_centered_regression(gram, cross, column_sum, target_sum, count)


class NaiveRefitRegressor:
    """Baseline that stores every row and refits from scratch on each update.

    Its per-update cost grows linearly with the number of observations,
    which is the documented throughput baseline the online model must beat.
    """

    def __init__(self, dimension: int):
        self.dimension = int(dimension)
        self._rows = []

    def update(self, features, target) -> None:
        self._rows.append((features, float(target)))

    def fit(self):
        gram, cross, column_sum, target_sum, count = _accumulate(
            self._rows, self.dimension
        )
        return solve_centered_regression(gram, cross, column_sum, target_sum, count)
