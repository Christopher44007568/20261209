"""Stable symmetric least-squares solver using the Jacobi eigen-decomposition.

Normal equations are symmetric, but building and solving them in raw feature
units is numerically dangerous: a single large-scale column dominates the
matrix and correlation between columns makes it nearly singular.  The solver
here therefore:

1. symmetrises and diagonally scales the Gram matrix into a correlation-like
   matrix whose entries lie in ``[-1, 1]``;
2. factorises it with the cyclic Jacobi eigenvalue algorithm, which is
   purely orthogonal and never produces infinities or NaNs on finite input;
3. applies an SVD-style rcond cutoff, mirroring ``numpy.linalg.lstsq``;
4. returns a finite minimum-norm pseudoinverse solution.

Everything uses the Python standard library only.
"""

from __future__ import annotations

import math


def _rcond_threshold(matrix) -> float:
    """Mimic numpy's lstsq default rcond for an n-by-n matrix."""
    n = len(matrix)
    if n == 0:
        return 0.0
    return float(n) * sys_epsilon()


def sys_epsilon() -> float:
    return 2.220446049250313e-16


def jacobi_eigh(matrix, tol: float = 1e-14, max_sweeps: int = 100):
    """Eigen-decomposition of a real symmetric matrix.

    Returns ``(eigenvalues, eigenvectors)`` where ``eigenvectors[k]`` is the
    eigenvector for ``eigenvalues[k]``.  The input matrix is copied, so the
    caller's data is never mutated.
    """
    n = len(matrix)
    work = [row[:] for row in matrix]
    vectors = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _ in range(max_sweeps):
        off_diagonal = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                off_diagonal += work[p][q] * work[p][q]
        if off_diagonal <= tol * tol:
            break

        for p in range(n):
            for q in range(p + 1, n):
                apq = work[p][q]
                if apq == 0.0:
                    continue
                app = work[p][p]
                aqq = work[q][q]
                theta = (aqq - app) / (2.0 * apq)
                if theta >= 0.0:
                    tangent = 1.0 / (theta + math.sqrt(1.0 + theta * theta))
                else:
                    tangent = -1.0 / (-theta + math.sqrt(1.0 + theta * theta))
                cosine = 1.0 / math.sqrt(1.0 + tangent * tangent)
                sine = tangent * cosine

                work[p][p] = app - tangent * apq
                work[q][q] = aqq + tangent * apq
                work[p][q] = 0.0
                work[q][p] = 0.0
                for k in range(n):
                    if k != p and k != q:
                        akp = work[k][p]
                        akq = work[k][q]
                        work[k][p] = cosine * akp - sine * akq
                        work[p][k] = work[k][p]
                        work[k][q] = sine * akp + cosine * akq
                        work[q][k] = work[k][q]
                for k in range(n):
                    vkp = vectors[k][p]
                    vkq = vectors[k][q]
                    vectors[k][p] = cosine * vkp - sine * vkq
                    vectors[k][q] = sine * vkp + cosine * vkq

    eigenvalues = [work[i][i] for i in range(n)]
    eigenvectors = [[vectors[i][k] for i in range(n)] for k in range(n)]
    order = sorted(range(n), key=lambda idx: eigenvalues[idx], reverse=True)
    eigenvalues = [eigenvalues[idx] for idx in order]
    eigenvectors = [eigenvectors[idx] for idx in order]
    return eigenvalues, eigenvectors


def symmetric_pseudoinverse_solve(gram, rhs, rcond: float | None = None):
    """Solve ``gram @ x = rhs`` with an SVD-style pseudoinverse.

    The Gram matrix is diagonally scaled before the eigen-decomposition so
    that columns on wildly different scales cannot dominate the numerics.
    Rows and columns with zero variance are handled without division by
    zero.  The returned vector is always finite for finite input.
    """
    n = len(gram)
    if n == 0:
        return []

    scale = [math.sqrt(abs(gram[i][i])) for i in range(n)]
    effective = [1.0 if value == 0.0 else value for value in scale]
    correlation = [
        [gram[i][j] / (effective[i] * effective[j]) for j in range(n)]
        for i in range(n)
    ]
    scaled_rhs = [rhs[i] / effective[i] for i in range(n)]

    eigenvalues, eigenvectors = jacobi_eigh(correlation)
    cutoff = _rcond_threshold(correlation) if rcond is None else rcond
    largest = max((abs(value) for value in eigenvalues), default=0.0)
    limit = cutoff * largest

    solution_scaled = [0.0] * n
    for eigenvalue, vector in zip(eigenvalues, eigenvectors):
        if abs(eigenvalue) <= limit:
            continue
        projection = sum(vector[i] * scaled_rhs[i] for i in range(n))
        coefficient = projection / eigenvalue
        for i in range(n):
            solution_scaled[i] += coefficient * vector[i]

    return [solution_scaled[i] / effective[i] for i in range(n)]


def solve_centered_regression(gram, cross, column_sum, target_sum, count):
    """Least squares with an implicit intercept via centering.

    ``gram`` is ``X'X`` and ``cross`` is ``X'y`` accumulated over ``count``
    finished observations.  Returns ``(coefficients, intercept)`` matching a
    batch OLS fit of ``y = X @ beta + intercept``.
    """
    dimension = len(gram)
    if count <= 0:
        return [0.0] * dimension, 0.0

    centered_gram = [
        [
            gram[i][j] - column_sum[i] * column_sum[j] / count
            for j in range(dimension)
        ]
        for i in range(dimension)
    ]
    centered_cross = [
        cross[i] - column_sum[i] * target_sum / count
        for i in range(dimension)
    ]
    coefficients = symmetric_pseudoinverse_solve(centered_gram, centered_cross)
    intercept = (
        target_sum - sum(coefficients[i] * column_sum[i] for i in range(dimension))
    ) / count
    return coefficients, intercept
