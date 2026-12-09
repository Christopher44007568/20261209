"""Stateful sequential LoRA merge, dynamic application, and exact unmerge."""

from __future__ import annotations

import random
import time
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from .adapters import LoraAdapter, LoraTarget
from .config import LoraConfig
from .memory import deep_bytes
from .model import LoraModel


class LoraMultiError(RuntimeError):
    """Base class for LoRA tool errors."""


class UnknownAdapterError(LoraMultiError):
    """The requested adapter is not registered in the hub."""


class MergeOrderError(LoraMultiError):
    """The requested unmerge would violate the active merge stack."""


@dataclass(frozen=True, slots=True)
class MergeRequest:
    names: Sequence[str] | None = None
    request_id: str | None = None


@dataclass(slots=True)
class MergeResult:
    request_id: str | None
    requested: tuple[str, ...]
    merged: tuple[str, ...]
    skipped: tuple[str, ...]
    elapsed_ms: float
    fingerprint: str


@dataclass(slots=True)
class UnmergeResult:
    requested: tuple[str, ...]
    removed: tuple[str, ...]
    rebuilt: bool
    restored: bool
    elapsed_ms: float


@dataclass(slots=True)
class TargetUndo:
    target_index: int
    output_dim: int
    indices: array[int] = field(default_factory=lambda: array("I"))
    values: array[float] = field(default_factory=lambda: array("d"))

    @property
    def byte_size(self) -> int:
        return len(self.indices) * self.indices.itemsize + len(self.values) * self.values.itemsize


@dataclass(slots=True)
class MergeRecord:
    adapter_name: str
    order: int
    undos: list[TargetUndo]

    @property
    def byte_size(self) -> int:
        return sum(undo.byte_size for undo in self.undos)


class AdapterHub:
    """Owns one mutable base bank and an ordered stack of baked adapters."""

    def __init__(
        self,
        config: LoraConfig | None = None,
        model: LoraModel | None = None,
        adapters: Sequence[LoraAdapter] | None = None,
    ) -> None:
        self.config = config or LoraConfig()
        self.model = model or LoraModel(self.config)
        self._adapters = {adapter.name: adapter for adapter in adapters or []}
        self._stack: list[MergeRecord] = []
        self._request_cache: dict[str, MergeResult] = {}
        self._base_fingerprint = self.model.fingerprint()

    @classmethod
    def with_adapters(
        cls,
        n_adapters: int = 4,
        config: LoraConfig | None = None,
        seed: int | None = None,
    ) -> "AdapterHub":
        if n_adapters <= 0:
            raise ValueError("n_adapters must be positive")
        base_config = config or LoraConfig()
        if seed is not None:
            base_config = replace(base_config, seed=seed)
        base_config.validate()

        model_rng = random.Random(base_config.seed)
        model = LoraModel(base_config, generator=model_rng)
        adapters: list[LoraAdapter] = []
        for index in range(n_adapters):
            adapter_seed = base_config.seed * 1_000_003 + index * 97 + 17
            adapter_rng = random.Random(adapter_seed)
            adapters.append(
                LoraAdapter(f"adapter-{index}", base_config, adapter_rng)
            )
        return cls(base_config, model, adapters)

    @property
    def adapters(self) -> tuple[LoraAdapter, ...]:
        return tuple(self._adapters.values())

    @property
    def adapter_names(self) -> tuple[str, ...]:
        return tuple(self._adapters.keys())

    @property
    def merged_adapters(self) -> tuple[str, ...]:
        return tuple(record.adapter_name for record in self._stack)

    def fingerprint(self) -> str:
        return self.model.fingerprint()

    def base_fingerprint(self) -> str:
        return self._base_fingerprint

    def parameter_count(self) -> int:
        return self.model.parameter_count()

    def adapter_parameter_count(self) -> int:
        return sum(adapter.parameter_count for adapter in self.adapters)

    def adapter_pool_bytes(self) -> int:
        return deep_bytes(self._adapters)

    def undo_log_bytes(self) -> int:
        return deep_bytes(self._stack)

    def _resolve_names(self, names: str | Sequence[str] | None) -> list[str]:
        if names is None:
            resolved = list(self._adapters)
        elif isinstance(names, str):
            resolved = [names]
        else:
            resolved = list(names)

        unique: list[str] = []
        seen: set[str] = set()
        for name in resolved:
            if name not in self._adapters:
                raise UnknownAdapterError(f"unknown adapter: {name}")
            if name not in seen:
                seen.add(name)
                unique.append(name)
        return unique

    def merge(
        self,
        names: str | Sequence[str] | None = None,
        *,
        request_id: str | None = None,
    ) -> MergeResult:
        started = time.perf_counter()
        if request_id is not None and request_id in self._request_cache:
            return self._request_cache[request_id]

        requested = tuple(self._resolve_names(names))
        active = set(self.merged_adapters)
        merged: list[str] = []
        skipped: list[str] = []

        for name in requested:
            if name in active:
                skipped.append(name)
                continue
            self._merge_adapter(self._adapters[name])
            active.add(name)
            merged.append(name)

        result = MergeResult(
            request_id=request_id,
            requested=requested,
            merged=tuple(merged),
            skipped=tuple(skipped),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            fingerprint=self.fingerprint(),
        )
        if request_id is not None:
            self._request_cache[request_id] = result
        return result

    def merge_request(
        self,
        request: MergeRequest | Mapping[str, Any] | None = None,
        names: str | Sequence[str] | None = None,
        request_id: str | None = None,
    ) -> MergeResult:
        if request is not None:
            if isinstance(request, MergeRequest):
                names = request.names
                request_id = request.request_id
            elif isinstance(request, Mapping):
                names = request.get("names", request.get("adapter_ids", names))
                request_id = request.get("request_id", request_id)
            else:
                raise TypeError("request must be a MergeRequest or mapping")
        return self.merge(names, request_id=request_id)

    def _merge_adapter(self, adapter: LoraAdapter) -> None:
        refs = self.model.target_refs()
        undos: list[TargetUndo] = []
        for target in adapter.targets:
            _, _, matrix = refs[target.target_index]
            undo = TargetUndo(target.target_index, target.output_dim)
            self._merge_target(matrix, target, undo)
            undos.append(undo)
        self._stack.append(
            MergeRecord(adapter.name, len(self._stack) + 1, undos)
        )

    def _merge_target(
        self,
        matrix: Sequence[list[float]],
        target: LoraTarget,
        undo: TargetUndo,
    ) -> None:
        scale = self.config.scale
        a_rows = target.a_rows
        b_rows = target.b_rows

        if target.rank == 4:
            a0, a1, a2, a3 = a_rows
            for row_index, row in enumerate(matrix):
                factor0 = a0[row_index]
                factor1 = a1[row_index]
                factor2 = a2[row_index]
                factor3 = a3[row_index]
                for column_index in range(target.output_dim):
                    b_row = b_rows[column_index]
                    delta = scale * (
                        factor0 * b_row[0]
                        + factor1 * b_row[1]
                        + factor2 * b_row[2]
                        + factor3 * b_row[3]
                    )
                    old_value = row[column_index]
                    merged_value = old_value + delta
                    if merged_value - delta != old_value:
                        undo.indices.append(
                            row_index * target.output_dim + column_index
                        )
                        undo.values.append(old_value)
                    row[column_index] = merged_value
            return

        for row_index, row in enumerate(matrix):
            for column_index in range(target.output_dim):
                b_row = b_rows[column_index]
                delta = 0.0
                for rank_index in range(target.rank):
                    delta += (
                        a_rows[rank_index][row_index] * b_row[rank_index]
                    )
                delta *= scale
                old_value = row[column_index]
                merged_value = old_value + delta
                if merged_value - delta != old_value:
                    undo.indices.append(
                        row_index * target.output_dim + column_index
                    )
                    undo.values.append(old_value)
                row[column_index] = merged_value

    def _subtract_target(
        self,
        matrix: Sequence[list[float]],
        target: LoraTarget,
    ) -> None:
        scale = self.config.scale
        a_rows = target.a_rows
        b_rows = target.b_rows

        if target.rank == 4:
            a0, a1, a2, a3 = a_rows
            for row_index, row in enumerate(matrix):
                factor0 = a0[row_index]
                factor1 = a1[row_index]
                factor2 = a2[row_index]
                factor3 = a3[row_index]
                for column_index in range(target.output_dim):
                    b_row = b_rows[column_index]
                    delta = scale * (
                        factor0 * b_row[0]
                        + factor1 * b_row[1]
                        + factor2 * b_row[2]
                        + factor3 * b_row[3]
                    )
                    row[column_index] -= delta
            return

        for row_index, row in enumerate(matrix):
            for column_index in range(target.output_dim):
                b_row = b_rows[column_index]
                delta = 0.0
                for rank_index in range(target.rank):
                    delta += (
                        a_rows[rank_index][row_index] * b_row[rank_index]
                    )
                row[column_index] -= delta * scale

    def _reverse_record(self, record: MergeRecord) -> None:
        adapter = self._adapters[record.adapter_name]
        refs = self.model.target_refs()
        for undo in record.undos:
            target = adapter.targets[undo.target_index]
            _, _, matrix = refs[undo.target_index]
            self._subtract_target(matrix, target)
            for position in range(len(undo.indices)):
                flat_index = undo.indices[position]
                row_index, column_index = divmod(
                    flat_index, target.output_dim
                )
                matrix[row_index][column_index] = undo.values[position]

    def restore_base(self) -> bool:
        for record in reversed(self._stack):
            self._reverse_record(record)
        self._stack.clear()
        return self.fingerprint() == self._base_fingerprint

    def unmerge(
        self, names: str | Sequence[str] | None = None
    ) -> UnmergeResult:
        started = time.perf_counter()
        if names is None:
            requested = self.merged_adapters
            restored = self.restore_base()
            return UnmergeResult(
                requested=requested,
                removed=requested,
                rebuilt=False,
                restored=restored,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )

        requested = tuple(self._resolve_names(names))
        active = list(self.merged_adapters)
        if not requested:
            return UnmergeResult(
                requested=(),
                removed=(),
                rebuilt=False,
                restored=self.fingerprint() == self._base_fingerprint,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
        for name in requested:
            if name not in active:
                raise MergeOrderError(f"adapter is not merged: {name}")

        requested_set = set(requested)
        if requested_set == set(active):
            for record in reversed(self._stack):
                self._reverse_record(record)
            self._stack.clear()
            return UnmergeResult(
                requested=requested,
                removed=tuple(active),
                rebuilt=False,
                restored=self.fingerprint() == self._base_fingerprint,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )

        suffix_count = len(requested)
        suffix_names = {record.adapter_name for record in self._stack[-suffix_count:]}
        if requested_set == suffix_names:
            suffix = self._stack[-suffix_count:]
            for record in reversed(suffix):
                self._reverse_record(record)
                self._stack.pop()
            return UnmergeResult(
                requested=requested,
                removed=tuple(record.adapter_name for record in suffix),
                rebuilt=False,
                restored=self.fingerprint() == self._base_fingerprint,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )

        remaining = [
            record.adapter_name
            for record in self._stack
            if record.adapter_name not in requested_set
        ]
        self.restore_base()
        for name in remaining:
            self._merge_adapter(self._adapters[name])
        return UnmergeResult(
            requested=requested,
            removed=requested,
            rebuilt=True,
            restored=False,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def unmerge_all(self) -> UnmergeResult:
        return self.unmerge(None)

    @staticmethod
    def _normalize_apply_arguments(
        first: Any, second: str | Sequence[str] | None
    ) -> tuple[Sequence[int], list[str] | None]:
        if first is None:
            raise ValueError("token ids are required")
        if isinstance(first, str) or (
            isinstance(first, Sequence) and first and isinstance(first[0], str)
        ):
            return second, list(first) if not isinstance(first, str) else [first]
        return first, None if second is None else list(second)

    def apply(
        self,
        token_ids: Sequence[int] | str | Sequence[str] | None = None,
        names: str | Sequence[str] | None = None,
    ) -> list[float]:
        tokens, resolved_names = self._normalize_apply_arguments(
            token_ids, names
        )
        resolved = self._resolve_names(resolved_names)
        lora_by_target: list[list[LoraTarget]] = [
            [] for _ in range(len(self.model.target_refs()))
        ]
        for name in resolved:
            adapter = self._adapters[name]
            for target in adapter.targets:
                lora_by_target[target.target_index].append(target)
        return self.model.forward(
            tokens,
            lora_by_target=lora_by_target,
            scale=self.config.scale,
        )

    def apply_adapters(
        self, names: str | Sequence[str], token_ids: Sequence[int]
    ) -> list[float]:
        return self.apply(token_ids, names)

    def forward(self, token_ids: Sequence[int]) -> list[float]:
        return self.model.forward(token_ids)
