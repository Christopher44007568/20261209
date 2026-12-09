"""Small deterministic matrix/kernel helpers used by the reference runtime."""

from __future__ import annotations

import math
import random
from typing import Sequence

Matrix = list[list[float]]
Vector = list[float]


def zeros(rows: int, cols: int) -> Matrix:
    return [[0.0 for _ in range(cols)] for _ in range(rows)]


def vector_zeros(size: int) -> Vector:
    return [0.0 for _ in range(size)]


def shape(matrix: Matrix) -> tuple[int, int]:
    return len(matrix), len(matrix[0]) if matrix else 0


def random_matrix(rows: int, cols: int, rng: random.Random, scale: float) -> Matrix:
    return [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]


def random_batch(batch_size: int, width: int, rng: random.Random, scale: float = 1.0) -> Matrix:
    return random_matrix(batch_size, width, rng, scale)


def transpose(matrix: Matrix) -> Matrix:
    if not matrix:
        return []
    rows = len(matrix)
    cols = len(matrix[0])
    return [[matrix[i][j] for i in range(rows)] for j in range(cols)]


def matmul(left: Matrix, right: Matrix) -> Matrix:
    """Matrix product with a stable i-k-j accumulation order."""
    if not left or not right:
        raise ValueError("matmul requires non-empty matrices")
    m, k = len(left), len(left[0])
    if len(right) != k:
        raise ValueError(f"matmul shape mismatch: {(m, k)} @ {len(right), len(right[0])}")
    n = len(right[0])
    result = zeros(m, n)
    for i in range(m):
        result_row = result[i]
        left_row = left[i]
        for k_index in range(k):
            scalar = left_row[k_index]
            if scalar == 0.0:
                continue
            right_row = right[k_index]
            for j in range(n):
                result_row[j] += scalar * right_row[j]
    return result


def linear(x: Matrix, weight: Matrix, bias: Vector) -> Matrix:
    product = matmul(x, weight)
    for row in product:
        for j, value in enumerate(bias):
            row[j] += value
    return product


def tanh_matrix(matrix: Matrix) -> Matrix:
    return [[math.tanh(value) for value in row] for row in matrix]


def tanh_backward(output: Matrix, gradient_output: Matrix) -> Matrix:
    """Gradient through tanh using its saved output: dz = dy * (1 - h^2)."""
    result = zeros(len(output), len(output[0]))
    for i, row in enumerate(output):
        grad_row = gradient_output[i]
        out_row = result[i]
        for j, h in enumerate(row):
            out_row[j] = grad_row[j] * (1.0 - h * h)
    return result


def accumulate_weight_gradient(x: Matrix, gradient_output: Matrix, gradient_weight: Matrix) -> None:
    """Accumulate ``x.T @ dY`` directly into an existing weight gradient."""
    batch = len(x)
    input_width = len(x[0])
    output_width = len(gradient_output[0])
    for i in range(batch):
        x_row = x[i]
        dy_row = gradient_output[i]
        for k in range(input_width):
            x_value = x_row[k]
            if x_value == 0.0:
                continue
            grad_weight_row = gradient_weight[k]
            for j in range(output_width):
                grad_weight_row[j] += x_value * dy_row[j]


def accumulate_bias_gradient(gradient_output: Matrix, gradient_bias: Vector) -> None:
    for row in gradient_output:
        for j, value in enumerate(row):
            gradient_bias[j] += value


def mean_squared_loss(prediction: Matrix, target: Matrix) -> float:
    total = 0.0
    count = 0
    for pred_row, target_row in zip(prediction, target):
        for pred, target_value in zip(pred_row, target_row):
            diff = pred - target_value
            total += diff * diff
            count += 1
    return total / count


def mse_gradient(prediction: Matrix, target: Matrix) -> Matrix:
    """Gradient of mean squared error with respect to prediction."""
    rows = len(prediction)
    cols = len(prediction[0])
    scale = 2.0 / (rows * cols)
    return [
        [(prediction[i][j] - target[i][j]) * scale for j in range(cols)]
        for i in range(rows)
    ]


def gradient_norm(gradients: Sequence[Sequence[Matrix | Vector]]) -> float:
    total = 0.0
    for layer_grads in gradients:
        weight_grad, bias_grad = layer_grads
        for row in weight_grad:
            for value in row:
                total += value * value
        for value in bias_grad:
            total += value * value
    return math.sqrt(total)


def allclose(left: Matrix | Vector, right: Matrix | Vector, rtol: float = 1e-8, atol: float = 1e-10) -> bool:
    if isinstance(left, list) and left and isinstance(left[0], list):
        if len(left) != len(right):
            return False
        return all(allclose(a, b, rtol, atol) for a, b in zip(left, right))
    if len(left) != len(right):
        return False
    return all(abs(a - b) <= atol + rtol * abs(b) for a, b in zip(left, right))
