"""Core resampling engine and public single/batch entry points."""

from __future__ import annotations

import ctypes
import hashlib
import math
import sqlite3
import struct
import tempfile
from array import array
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable, Hashable, Iterable, Sequence

from . import _native
from .errors import ResamplingError
from .models import BatchBootstrapResult, BootstrapResult, BootstrapStatus
from .rng import GOLDEN, MASK64, RNG_ALGORITHM, coerce_seed, initial_state, mix64

STATISTIC = "mean"
QUANTILE_METHOD = "linear-type7"


@dataclass(frozen=True, slots=True)
class ResampleConfig:
    seed: int
    resamples: int
    confidence: float
    chunk_size: int | None
    workers: int

    def fingerprint(self) -> str:
        payload = "|".join(
            (
                RNG_ALGORITHM,
                STATISTIC,
                QUANTILE_METHOD,
                str(self.seed),
                str(self.resamples),
                self.confidence.hex(),
            )
        )
        return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _normalise_config(
    *,
    seed: int | str | bytes,
    resamples: int,
    confidence: float,
    chunk_size: int | None,
    workers: int,
) -> ResampleConfig:
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 1:
        raise ResamplingError("resamples must be a positive integer")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ResamplingError("workers must be a positive integer")
    if chunk_size is not None and (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size < 1
    ):
        raise ResamplingError("chunk_size must be a positive integer or None")
    try:
        confidence = float(confidence)
    except (TypeError, ValueError, OverflowError) as error:
        raise ResamplingError("confidence must be a number in (0, 1)") from error
    if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ResamplingError("confidence must be a finite number in (0, 1)")
    return ResampleConfig(
        seed=coerce_seed(seed),
        resamples=resamples,
        confidence=confidence,
        chunk_size=chunk_size,
        workers=workers,
    )


def _snapshot(sample: Iterable[float]) -> array:
    try:
        values = array("d", sample)
    except (TypeError, ValueError) as error:
        raise ResamplingError("sample must contain only real numbers") from error
    for value in values:
        if not math.isfinite(value):
            raise ResamplingError("sample values must all be finite")
    return values


def dataset_fingerprint(values: array) -> str:
    digest = hashlib.sha256()
    digest.update(b"deterministic-resampling-dataset-v1|")
    digest.update(struct.pack("<Q", len(values)))
    for value in values:
        digest.update(struct.pack("<d", value))
    return digest.hexdigest()


def _chunk_size(config: ResampleConfig) -> int:
    if config.chunk_size is not None:
        return config.chunk_size
    return max(16, min(4096, math.ceil(config.resamples / (config.workers * 8))))


def _ranges(total: int, size: int, offset: int = 0) -> list[tuple[int, int]]:
    return [
        (start, min(start + size, total))
        for start in range(offset, total, size)
    ]


def _python_chunk(
    values: array,
    start: int,
    stop: int,
    seed: int,
) -> array:
    sample_size = len(values)
    result = array("d", [0.0]) * (stop - start)
    golden = GOLDEN
    mask = MASK64
    for resample_id in range(start, stop):
        state = initial_state(seed, resample_id)
        total = 0.0
        for _ in range(sample_size):
            state = (state + golden) & mask
            total += values[mix64(state) % sample_size]
        result[resample_id - start] = total / sample_size
    return result


def _native_chunk(
    values: array,
    start: int,
    stop: int,
    seed: int,
) -> array:
    count = stop - start
    output = (ctypes.c_double * count)()
    sample_address, _ = values.buffer_info()
    _native.fill(
        sample_address,
        len(values),
        start,
        stop,
        seed,
        ctypes.addressof(output),
    )
    return array("d", output)


def _compute_chunk(
    values: array,
    start: int,
    stop: int,
    seed: int,
) -> array:
    if _native.library() is not None:
        return _native_chunk(values, start, stop, seed)
    return _python_chunk(values, start, stop, seed)


def _run_ranges(
    ranges: Sequence[tuple[int, int]],
    values: array,
    config: ResampleConfig,
    consume: Callable[[int, array], None],
) -> None:
    def work(bounds: tuple[int, int]) -> tuple[int, array]:
        start, stop = bounds
        return start, _compute_chunk(values, start, stop, config.seed)

    if config.workers == 1 or len(ranges) == 1:
        for bounds in ranges:
            start, chunk = work(bounds)
            consume(start, chunk)
        return
    with ThreadPoolExecutor(max_workers=config.workers) as executor:
        futures = [executor.submit(work, bounds) for bounds in ranges]
        for future in as_completed(futures):
            start, chunk = future.result()
            consume(start, chunk)


def _rank_positions(resamples: int, confidence: float) -> tuple[float, float]:
    tail = (1.0 - confidence) / 2.0
    return tail * (resamples - 1), (1.0 - tail) * (resamples - 1)


def _interpolate(accessor: Callable[[int], float], position: float) -> float:
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return accessor(lower)
    weight = position - lower
    return accessor(lower) * (1.0 - weight) + accessor(upper) * weight


def _sort_array_in_place(values: array) -> None:
    """Quicksort an array without allocating a second B-sized float list."""
    stack: list[tuple[int, int]] = [(0, len(values) - 1)]
    while stack:
        low, high = stack.pop()
        if low >= high:
            continue
        pivot = values[(low + high) // 2]
        left, right = low, high
        while left <= right:
            while values[left] < pivot:
                left += 1
            while values[right] > pivot:
                right -= 1
            if left <= right:
                values[left], values[right] = values[right], values[left]
                left += 1
                right -= 1
        if low < right:
            stack.append((low, right))
        if left < high:
            stack.append((left, high))


def _memory_bounds(values: array, config: ResampleConfig) -> tuple[float, float]:
    start, stop = _rank_positions(config.resamples, config.confidence)
    if _native.library() is not None:
        output = (ctypes.c_double * config.resamples)()
        sample_address, _ = values.buffer_info()
        ranges = _ranges(config.resamples, _chunk_size(config))

        def fill_range(bounds: tuple[int, int]) -> None:
            begin, end = bounds
            _native.fill(
                sample_address,
                len(values),
                begin,
                end,
                config.seed,
                ctypes.addressof(output) + begin * ctypes.sizeof(ctypes.c_double),
            )

        if config.workers == 1 or len(ranges) == 1:
            for bounds in ranges:
                fill_range(bounds)
        else:
            with ThreadPoolExecutor(max_workers=config.workers) as executor:
                futures = [executor.submit(fill_range, bounds) for bounds in ranges]
                for future in as_completed(futures):
                    future.result()
        _native.sort(ctypes.addressof(output), config.resamples)
        return (
            _interpolate(output.__getitem__, start),
            _interpolate(output.__getitem__, stop),
        )

    stats = array("d", [0.0]) * config.resamples
    ranges = _ranges(config.resamples, _chunk_size(config))
    sample_size = len(values)
    golden = GOLDEN
    mask = MASK64

    def fill_range(bounds: tuple[int, int]) -> None:
        begin, end = bounds
        for resample_id in range(begin, end):
            state = initial_state(config.seed, resample_id)
            total = 0.0
            for _ in range(sample_size):
                state = (state + golden) & mask
                total += values[mix64(state) % sample_size]
            stats[resample_id] = total / sample_size

    if config.workers == 1 or len(ranges) == 1:
        for bounds in ranges:
            fill_range(bounds)
    else:
        with ThreadPoolExecutor(max_workers=config.workers) as executor:
            futures = [executor.submit(fill_range, bounds) for bounds in ranges]
            for future in as_completed(futures):
                future.result()
    _sort_array_in_place(stats)
    return (
        _interpolate(stats.__getitem__, start),
        _interpolate(stats.__getitem__, stop),
    )


class _DiskStats:
    """Exact disk-backed order statistics for resamples larger than input."""

    def __init__(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="deterministic-resampling-")
        self._connection = sqlite3.connect(f"{self._temporary.name}/stats.sqlite3")
        self._connection.execute("PRAGMA journal_mode=OFF")
        self._connection.execute("PRAGMA synchronous=OFF")
        self._connection.execute("PRAGMA temp_store=FILE")
        self._connection.execute("PRAGMA cache_size=-1024")
        self._connection.execute(
            "CREATE TABLE stats (resample_id INTEGER PRIMARY KEY, value REAL NOT NULL)"
        )
        self._inserted = 0

    def add(self, start: int, chunk: array) -> None:
        self._connection.executemany(
            "INSERT INTO stats VALUES (?, ?)",
            ((start + offset, value) for offset, value in enumerate(chunk)),
        )
        self._inserted += len(chunk)

    def _value_at(self, index: int) -> float:
        row = self._connection.execute(
            "SELECT value FROM stats ORDER BY value LIMIT 1 OFFSET ?",
            (index,),
        ).fetchone()
        if row is None:
            raise RuntimeError("disk-backed resampling result is incomplete")
        return float(row[0])

    def bounds(self, config: ResampleConfig) -> tuple[float, float]:
        if self._inserted != config.resamples:
            raise RuntimeError("disk-backed resampling result is incomplete")
        start, stop = _rank_positions(config.resamples, config.confidence)
        return (
            _interpolate(self._value_at, start),
            _interpolate(self._value_at, stop),
        )

    def close(self) -> None:
        self._connection.close()
        self._temporary.cleanup()

    def __enter__(self) -> "_DiskStats":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _disk_bounds(values: array, config: ResampleConfig) -> tuple[float, float]:
    bounded_chunk = min(_chunk_size(config), max(1, len(values)))
    with _DiskStats() as store:
        _run_ranges(
            _ranges(config.resamples, bounded_chunk),
            values,
            config,
            store.add,
        )
        return store.bounds(config)


def _bounds(values: array, config: ResampleConfig) -> tuple[float, float]:
    if config.resamples <= len(values):
        return _memory_bounds(values, config)
    return _disk_bounds(values, config)


def _result(
    values: array,
    config: ResampleConfig,
    sample_id: Hashable,
    bounds: tuple[float, float] | None = None,
) -> BootstrapResult:
    if not values:
        return BootstrapResult(
            status=BootstrapStatus.EMPTY_SAMPLE,
            lower=None,
            upper=None,
            confidence=config.confidence,
            seed=config.seed,
            resamples=config.resamples,
            sample_size=0,
            sample_id=sample_id,
        )
    if len(values) == 1:
        value = values[0]
        return BootstrapResult(
            status=BootstrapStatus.SINGLE_SAMPLE,
            lower=value,
            upper=value,
            confidence=config.confidence,
            seed=config.seed,
            resamples=config.resamples,
            sample_size=1,
            sample_id=sample_id,
        )
    if bounds is None:
        bounds = _bounds(values, config)
    lower, upper = bounds
    if not math.isfinite(lower) or not math.isfinite(upper):
        raise ResamplingError("resampled statistic overflowed to a non-finite value")
    return BootstrapResult(
        status=BootstrapStatus.OK,
        lower=lower,
        upper=upper,
        confidence=config.confidence,
        seed=config.seed,
        resamples=config.resamples,
        sample_size=len(values),
        sample_id=sample_id,
    )


def _checkpoint_bounds(
    values: array,
    config: ResampleConfig,
    sample_id: Hashable,
    checkpoint_dir: str | None,
    run_id: str | None,
    progress_callback: Callable[[int, int], None] | None,
) -> tuple[float, float]:
    if checkpoint_dir is None:
        return _bounds(values, config)
    if not run_id:
        raise ResamplingError("run_id is required when checkpoint_dir is set")
    from .checkpoint import resume_bounds

    return resume_bounds(
        values=values,
        config=config,
        sample_id=sample_id,
        root=checkpoint_dir,
        run_id=run_id,
        progress_callback=progress_callback,
    )


def bootstrap_ci(
    sample: Iterable[float],
    *,
    seed: int | str | bytes,
    resamples: int = 1000,
    confidence: float = 0.95,
    chunk_size: int | None = None,
    workers: int = 1,
    sample_id: Hashable = 0,
    checkpoint_dir: str | None = None,
    run_id: str | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> BootstrapResult:
    """Return a deterministic percentile-bootstrap confidence interval."""
    config = _normalise_config(
        seed=seed,
        resamples=resamples,
        confidence=confidence,
        chunk_size=chunk_size,
        workers=workers,
    )
    values = _snapshot(sample)
    bounds = None
    if len(values) > 1:
        bounds = _checkpoint_bounds(
            values,
            config,
            sample_id,
            checkpoint_dir,
            run_id,
            progress_callback,
        )
    return _result(values, config, sample_id, bounds)


def bootstrap_ci_batch(
    samples: Iterable[Iterable[float]],
    *,
    seed: int | str | bytes,
    resamples: int = 1000,
    confidence: float = 0.95,
    chunk_size: int | None = None,
    workers: int = 1,
    sample_ids: Sequence[Hashable] | None = None,
    checkpoint_dir: str | None = None,
    run_id: str | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> BatchBootstrapResult:
    """Evaluate independent samples with the same fixed seed and semantics."""
    config = _normalise_config(
        seed=seed,
        resamples=resamples,
        confidence=confidence,
        chunk_size=chunk_size,
        workers=workers,
    )
    samples = tuple(samples)
    if sample_ids is None:
        ids: tuple[Hashable, ...] = tuple(range(len(samples)))
    else:
        ids = tuple(sample_ids)
        if len(ids) != len(samples):
            raise ResamplingError("sample_ids and samples must have the same length")
        try:
            unique_ids = set(ids)
        except TypeError as error:
            raise ResamplingError("sample_ids must be hashable") from error
        if len(unique_ids) != len(ids):
            raise ResamplingError("sample_ids must be unique")
    if checkpoint_dir is not None and not run_id:
        raise ResamplingError("run_id is required when checkpoint_dir is set")

    results: list[BootstrapResult] = []
    for sample, sample_id in zip(samples, ids):
        values = _snapshot(sample)
        bounds = None
        if len(values) > 1:
            bounds = _checkpoint_bounds(
                values,
                config,
                sample_id,
                checkpoint_dir,
                run_id,
                progress_callback,
            )
        results.append(_result(values, config, sample_id, bounds))
    status = BootstrapStatus.OK if results else BootstrapStatus.EMPTY_BATCH
    return BatchBootstrapResult(
        status=status,
        results=tuple(results),
        sample_ids=ids,
    )
