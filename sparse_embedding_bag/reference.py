"""Single-machine dense embedding-bag reference used by correctness tests."""

from __future__ import annotations

import random
from array import array
from typing import Optional, Sequence

from .bags import as_float_array, prepare_bag_data
from .hashing import MISSING_ID
from .layer import SparseEmbeddingBagLayer


class DenseEmbeddingBagReference:
    """Full ``vocab_size x dim`` float table with straightforward scalar loops."""

    def __init__(
        self,
        vocab_size: int,
        dim: int,
        dtype: str = "d",
        seed: Optional[int] = 0,
        initial_scale: float = 0.1,
    ) -> None:
        if vocab_size <= 0 or dim <= 0:
            raise ValueError("vocab_size and dim must be positive")
        if dtype not in ("f", "d"):
            raise ValueError("dtype must be 'f' or 'd'")
        self.vocab_size = int(vocab_size)
        self.dim = int(dim)
        self.dtype = dtype
        self.params = array(dtype, [0.0]) * (self.vocab_size * self.dim)
        self.counts = array("Q", [0]) * self.vocab_size
        self.gradients: Optional[array] = None

        if seed is not None:
            rng = random.Random(seed)
            for index in range(len(self.params)):
                self.params[index] = rng.uniform(-initial_scale, initial_scale)

    def reset_counts(self) -> None:
        self.counts = array("Q", [0]) * self.vocab_size

    def train_batch(
        self,
        ids,
        offsets: Sequence[int],
        grad_output,
        lr: Optional[float] = 0.01,
        weights=None,
        mode: str = "sum",
        missing_id: int = MISSING_ID,
    ):
        data = prepare_bag_data(ids, offsets, weights, mode, missing_id)
        grad = as_float_array(grad_output, "d", "grad_output")
        expected = data.num_bags * self.dim
        if len(grad) != expected:
            raise ValueError("grad_output shape does not match bags and dim")

        self.gradients = array("d", [0.0]) * (self.vocab_size * self.dim)
        outputs = array("d", [0.0]) * (data.num_bags * self.dim)

        for bag in range(data.num_bags):
            start = int(data.offsets[bag])
            end = int(data.offsets[bag + 1])
            output_base = bag * self.dim
            grad_base = bag * self.dim

            for position in range(start, end):
                feature_id = int(data.ids[position])
                if feature_id == missing_id:
                    continue
                if feature_id < 0 or feature_id >= self.vocab_size:
                    raise IndexError(
                        f"reference vocab {self.vocab_size} does not contain ID {feature_id}"
                    )

                self.counts[feature_id] = int(self.counts[feature_id]) + 1
                coefficient = float(data.coefficients[position])
                if coefficient == 0.0:
                    continue

                parameter_base = feature_id * self.dim
                for dimension in range(self.dim):
                    index = output_base + dimension
                    outputs[index] += (
                        coefficient * float(self.params[parameter_base + dimension])
                    )
                    self.gradients[parameter_base + dimension] += (
                        coefficient * float(grad[grad_base + dimension])
                    )

        if lr is not None:
            learning_rate = float(lr)
            # A dense optimizer touches every vocabulary row, including rows
            # whose gradient is zero for this batch.
            for index in range(len(self.params)):
                self.params[index] = (
                    float(self.params[index])
                    - learning_rate * float(self.gradients[index])
                )

        return outputs

    def parameter_row(self, feature_id: int) -> list[float]:
        base = feature_id * self.dim
        return [float(self.params[base + d]) for d in range(self.dim)]

    def gradient_row(self, feature_id: int) -> list[float]:
        if self.gradients is None:
            raise RuntimeError("train_batch has not been run")
        base = feature_id * self.dim
        return [float(self.gradients[base + d]) for d in range(self.dim)]


def seed_layer_from_reference(
    layer: SparseEmbeddingBagLayer,
    reference: DenseEmbeddingBagReference,
    observed_ids,
    missing_id: int = MISSING_ID,
) -> list[int]:
    """Copy initial dense rows for exactly the IDs present in a workload."""
    observed = set()
    for value in observed_ids:
        if value is None:
            continue
        feature_id = int(value)
        if feature_id != missing_id:
            observed.add(feature_id)

    rows = []
    for feature_id in sorted(observed):
        if feature_id < 0 or feature_id >= reference.vocab_size:
            raise IndexError(f"ID {feature_id} outside dense reference vocabulary")
        row, _ = layer.table.insert(feature_id)
        layer.table.set_row_values(row, reference.parameter_row(feature_id))
        rows.append(row)
    return rows
