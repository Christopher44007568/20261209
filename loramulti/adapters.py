"""LoRA adapter factor containers."""

from __future__ import annotations

import random
import sys
from array import array
from dataclasses import dataclass

from .config import LoraConfig
from .model import target_specs


@dataclass(slots=True)
class LoraTarget:
    target_index: int
    name: str
    input_dim: int
    output_dim: int
    rank: int

    # A has shape (rank, input_dim); B has shape (output_dim, rank).
    a_rows: list[array[float]]
    b_rows: list[array[float]]

    @property
    def parameter_count(self) -> int:
        return self.rank * self.input_dim + self.output_dim * self.rank

    @property
    def storage_bytes(self) -> int:
        return sum(sys.getsizeof(row) for row in self.a_rows + self.b_rows)


class LoraAdapter:
    """One named set of LoRA factors for every model target."""

    def __init__(
        self,
        name: str,
        config: LoraConfig,
        generator: random.Random,
        *,
        factor_scale: float = 0.035,
    ) -> None:
        self.name = name
        self.config = config
        self.targets: list[LoraTarget] = []
        for target_index, (target_name, input_dim, output_dim) in enumerate(
            target_specs(config)
        ):
            a_rows = [
                array(
                    "d",
                    (
                        generator.uniform(-factor_scale, factor_scale)
                        for _ in range(input_dim)
                    ),
                )
                for _ in range(config.rank)
            ]
            b_rows = [
                array(
                    "d",
                    (
                        generator.uniform(-factor_scale, factor_scale)
                        for _ in range(config.rank)
                    ),
                )
                for _ in range(output_dim)
            ]
            self.targets.append(
                LoraTarget(
                    target_index=target_index,
                    name=target_name,
                    input_dim=input_dim,
                    output_dim=output_dim,
                    rank=config.rank,
                    a_rows=a_rows,
                    b_rows=b_rows,
                )
            )

    @property
    def parameter_count(self) -> int:
        return sum(target.parameter_count for target in self.targets)

    @property
    def storage_bytes(self) -> int:
        return sum(target.storage_bytes for target in self.targets)

    def dynamic_lora_targets(self) -> list[list[LoraTarget]]:
        return [[target] for target in self.targets]
