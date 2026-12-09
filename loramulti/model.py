"""Deterministic pure-Python model whose parameter layout matches the SLO bank."""

from __future__ import annotations

import hashlib
import math
import random
from array import array
from dataclasses import dataclass
from typing import Any, Sequence

from .config import LoraConfig

TARGET_ORDER = ("q", "v", "up", "down")


def target_specs(config: LoraConfig) -> tuple[tuple[str, int, int], ...]:
    """Return ``(name, input_dim, output_dim)`` in merge order."""

    block_specs = (
        ("q", config.hidden, config.hidden),
        ("v", config.hidden, config.hidden),
        ("up", config.hidden, config.intermediate),
        ("down", config.intermediate, config.hidden),
    )
    return block_specs * config.n_blocks


def make_matrix(
    generator: random.Random, rows: int, columns: int, scale: float
) -> list[list[float]]:
    return [
        [generator.uniform(-scale, scale) for _ in range(columns)]
        for _ in range(rows)
    ]


def dot(left: Sequence[float], right: Sequence[float]) -> float:
    total = 0.0
    for index, value in enumerate(left):
        total += value * right[index]
    return total


def matvec(vector: Sequence[float], matrix: Sequence[Sequence[float]]) -> list[float]:
    output = [0.0] * len(matrix[0])
    for row_index, value in enumerate(vector):
        row = matrix[row_index]
        for column_index, weight in enumerate(row):
            output[column_index] += value * weight
    return output


def softmax(values: Sequence[float]) -> list[float]:
    largest = max(values)
    exponentials = [math.exp(value - largest) for value in values]
    denominator = sum(exponentials)
    return [value / denominator for value in exponentials]


@dataclass(slots=True)
class Block:
    q: list[list[float]]
    v: list[list[float]]
    up: list[list[float]]
    down: list[list[float]]


class LoraModel:
    """A tiny residual block bank with exactly 298,112 default parameters."""

    def __init__(
        self,
        config: LoraConfig | None = None,
        generator: random.Random | None = None,
        *,
        weight_scale: float = 0.08,
        embedding_scale: float = 0.12,
    ) -> None:
        self.config = config or LoraConfig()
        self.config.validate()
        rng = generator or random.Random(self.config.seed)
        self.embedding = make_matrix(
            rng, self.config.vocab, self.config.hidden, embedding_scale
        )
        self.blocks = [
            Block(
                q=make_matrix(rng, self.config.hidden, self.config.hidden, weight_scale),
                v=make_matrix(rng, self.config.hidden, self.config.hidden, weight_scale),
                up=make_matrix(
                    rng, self.config.hidden, self.config.intermediate, weight_scale
                ),
                down=make_matrix(
                    rng, self.config.intermediate, self.config.hidden, weight_scale
                ),
            )
            for _ in range(self.config.n_blocks)
        ]

    def target_refs(self) -> list[tuple[int, str, list[list[float]]]]:
        refs: list[tuple[int, str, list[list[float]]]] = []
        target_index = 0
        for block in self.blocks:
            for name in TARGET_ORDER:
                refs.append((target_index, name, getattr(block, name)))
                target_index += 1
        return refs

    def parameter_count(self) -> int:
        total = len(self.embedding) * len(self.embedding[0])
        for _, _, matrix in self.target_refs():
            total += len(matrix) * len(matrix[0])
        return total

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        matrices: list[list[list[float]]] = [self.embedding]
        matrices.extend(matrix for _, _, matrix in self.target_refs())
        for matrix in matrices:
            for row in matrix:
                digest.update(array("d", row).tobytes())
        return digest.hexdigest()

    def forward(
        self,
        token_ids: Sequence[int],
        lora_by_target: Sequence[Sequence[Any]] | None = None,
        scale: float | None = None,
    ) -> list[float]:
        if not token_ids:
            raise ValueError("token_ids must contain at least one token")
        if any(not 0 <= token_id < self.config.vocab for token_id in token_ids):
            raise IndexError("token id is outside the configured vocabulary")

        lora_scale = self.config.scale if scale is None else scale
        sequence = [list(self.embedding[token_id]) for token_id in token_ids]
        hidden_size = self.config.hidden

        for block_index, block in enumerate(self.blocks):
            offset = block_index * len(TARGET_ORDER)
            q_loras = None if lora_by_target is None else lora_by_target[offset]
            v_loras = None if lora_by_target is None else lora_by_target[offset + 1]
            up_loras = None if lora_by_target is None else lora_by_target[offset + 2]
            down_loras = None if lora_by_target is None else lora_by_target[offset + 3]

            queries = [
                project_with_lora(vector, block.q, q_loras, lora_scale)
                for vector in sequence
            ]
            values = [
                project_with_lora(vector, block.v, v_loras, lora_scale)
                for vector in sequence
            ]
            attention_scale = 1.0 / math.sqrt(hidden_size)
            next_sequence: list[list[float]] = []

            for position, query in enumerate(queries):
                scores = [
                    dot(query, other_query) * attention_scale for other_query in queries
                ]
                weights = softmax(scores)
                context = [0.0] * hidden_size
                for value_position, weight in enumerate(weights):
                    value = values[value_position]
                    for dimension in range(hidden_size):
                        context[dimension] += weight * value[dimension]

                residual = [
                    sequence[position][dimension] + context[dimension]
                    for dimension in range(hidden_size)
                ]
                feed_forward = project_with_lora(
                    residual, block.up, up_loras, lora_scale
                )
                feed_forward = [max(0.0, value) for value in feed_forward]
                down_projection = project_with_lora(
                    feed_forward, block.down, down_loras, lora_scale
                )
                next_sequence.append(
                    [
                        residual[dimension] + down_projection[dimension]
                        for dimension in range(hidden_size)
                    ]
                )
            sequence = next_sequence

        last_hidden = sequence[-1]
        return [dot(last_hidden, embedding_row) for embedding_row in self.embedding]


def project_with_lora(
    vector: Sequence[float],
    matrix: Sequence[Sequence[float]],
    lora_targets: Sequence[Any] | None,
    scale: float,
) -> list[float]:
    output = matvec(vector, matrix)
    if not lora_targets:
        return output

    for target in lora_targets:
        transformed_rank = [dot(vector, a_row) for a_row in target.a_rows]
        for output_index in range(len(output)):
            contribution = 0.0
            b_row = target.b_rows[output_index]
            for rank_index in range(target.rank):
                contribution += b_row[rank_index] * transformed_rank[rank_index]
            output[output_index] += scale * contribution
    return output
