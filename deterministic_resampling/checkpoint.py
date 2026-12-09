"""Append-only, fingerprint-validated checkpoint storage.

Manifest and chunk files are content-addressed and created once.  A resume
loads only records whose manifest matches the exact dataset and algorithm
configuration, so a changed sample can never be merged into an old batch.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import sqlite3
import tempfile
import threading
from contextlib import contextmanager
from array import array
from typing import Any, Callable, Hashable

from .core import (
    ResampleConfig,
    _interpolate,
    _rank_positions,
    _run_ranges,
    dataset_fingerprint,
)
from .errors import (
    CheckpointConflictError,
    CheckpointError,
    CheckpointMismatchError,
)

SCHEMA_VERSION = 1
_CHUNK_PREFIX = "chunk-"
_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


def _sample_id_json(sample_id: Hashable) -> str:
    try:
        return json.dumps(
            sample_id,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as error:
        raise CheckpointError("sample_id must be JSON-serializable") from error


def _digest(text: str, length: int = 32) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def _run_directory(root: str | os.PathLike[str], run_id: str) -> pathlib.Path:
    if not isinstance(run_id, str) or not run_id:
        raise CheckpointError("run_id must be a non-empty string")
    return pathlib.Path(root) / "runs" / _digest(f"run:{run_id}", 40)


def _sample_directory(run_directory: pathlib.Path, sample_id: Hashable) -> pathlib.Path:
    return run_directory / "samples" / _digest(f"sample:{_sample_id_json(sample_id)}")


def _write_once(path: pathlib.Path, content: bytes) -> bool:
    """Atomically create ``path``; return False when identical content exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise CheckpointConflictError(f"immutable checkpoint file differs: {path}")
        return False
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = pathlib.Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise CheckpointConflictError(
                    f"immutable checkpoint file differs: {path}"
                )
            return False
        return True
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


@contextmanager
def _sample_lock(sample_directory: pathlib.Path):
    sample_directory.mkdir(parents=True, exist_ok=True)
    key = str(sample_directory.resolve())
    with _LOCKS_GUARD:
        thread_lock = _LOCKS.setdefault(key, threading.RLock())
    with thread_lock:
        lock_path = sample_directory / ".lock"
        with open(lock_path, "a+b") as handle:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    try:
        content = json.loads(path.read_text(encoding="ascii"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise CheckpointError(f"invalid checkpoint file: {path}") from error
    if not isinstance(content, dict):
        raise CheckpointError(f"invalid checkpoint object: {path}")
    return content


def _manifest(
    run_id: str,
    sample_id: Hashable,
    dataset_hash: str,
    config: ResampleConfig,
) -> dict[str, object]:
    return {
        "schema": SCHEMA_VERSION,
        "kind": "deterministic-resampling-manifest",
        "run_id": run_id,
        "sample_id": _sample_id_json(sample_id),
        "dataset_fingerprint": dataset_hash,
        "config_fingerprint": config.fingerprint(),
        "resamples": config.resamples,
    }


def _ensure_manifest(
    sample_directory: pathlib.Path,
    expected: dict[str, object],
) -> None:
    path = sample_directory / "manifest.json"
    content = _canonical_json(expected)
    if path.exists():
        actual = _read_json(path)
        for key in (
            "dataset_fingerprint",
            "config_fingerprint",
            "resamples",
            "run_id",
            "sample_id",
        ):
            if actual.get(key) != expected.get(key):
                raise CheckpointMismatchError(
                    f"checkpoint {key} does not match the current sample run"
                )
        if path.read_bytes() != content:
            raise CheckpointConflictError(
                "checkpoint manifest was modified outside the component"
            )
    elif not _write_once(path, content):
        actual = _read_json(path)
        if actual.get("dataset_fingerprint") != expected.get("dataset_fingerprint"):
            raise CheckpointMismatchError(
                "checkpoint dataset does not match the current sample run"
            )
        raise CheckpointConflictError("checkpoint manifest creation raced")
    if _read_json(path).get("schema") != SCHEMA_VERSION:
        raise CheckpointMismatchError("checkpoint schema is not supported")


def _chunk_content(
    rows: list[tuple[int, float]],
    config: ResampleConfig,
) -> tuple[str, bytes]:
    payload = {
        "schema": SCHEMA_VERSION,
        "kind": "deterministic-resampling-chunk",
        "config_fingerprint": config.fingerprint(),
        "records": [[resample_id, value.hex()] for resample_id, value in rows],
    }
    content = _canonical_json(payload)
    digest = hashlib.sha256(content).hexdigest()
    return digest, content


def _store_chunk(
    sample_directory: pathlib.Path,
    rows: list[tuple[int, float]],
    config: ResampleConfig,
) -> None:
    digest, content = _chunk_content(rows, config)
    path = sample_directory / "chunks" / f"{_CHUNK_PREFIX}{digest}.json"
    _write_once(path, content)


def _iter_chunk_records(
    sample_directory: pathlib.Path,
    config: ResampleConfig,
):
    directory = sample_directory / "chunks"
    if not directory.exists():
        return
    for path in sorted(directory.glob(f"{_CHUNK_PREFIX}*.json")):
        content = path.read_bytes()
        digest = path.stem[len(_CHUNK_PREFIX) :]
        if hashlib.sha256(content).hexdigest() != digest:
            raise CheckpointConflictError(f"checkpoint chunk digest mismatch: {path}")
        payload = _read_json(path)
        if payload.get("schema") != SCHEMA_VERSION:
            raise CheckpointMismatchError(f"checkpoint chunk schema is unsupported: {path}")
        if payload.get("config_fingerprint") != config.fingerprint():
            raise CheckpointMismatchError(f"checkpoint chunk config mismatch: {path}")
        records = payload.get("records")
        if not isinstance(records, list):
            raise CheckpointError(f"checkpoint chunk records are invalid: {path}")
        for record in records:
            if not isinstance(record, list) or len(record) != 2:
                raise CheckpointError(f"checkpoint record is invalid: {path}")
            resample_id, encoded = record
            if (
                isinstance(resample_id, bool)
                or not isinstance(resample_id, int)
                or not 0 <= resample_id < config.resamples
                or not isinstance(encoded, str)
            ):
                raise CheckpointError(f"checkpoint record identity is invalid: {path}")
            try:
                value = float.fromhex(encoded)
            except ValueError as error:
                raise CheckpointError(f"checkpoint value is invalid: {path}") from error
            if not math.isfinite(value):
                raise CheckpointError(f"checkpoint value is not finite: {path}")
            yield resample_id, value


def _load_chunks(
    sample_directory: pathlib.Path,
    config: ResampleConfig,
) -> dict[int, float]:
    completed: dict[int, float] = {}
    for resample_id, value in _iter_chunk_records(sample_directory, config):
        if resample_id in completed:
            raise CheckpointConflictError(
                f"duplicate resample id {resample_id} in checkpoint"
            )
        completed[resample_id] = value
    return completed


class _CheckpointDisk:
    """Disk-backed checkpoint index for resample counts larger than input."""

    def __init__(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="resampling-checkpoint-")
        self._connection = sqlite3.connect(f"{self._temporary.name}/index.sqlite3")
        self._connection.execute("PRAGMA journal_mode=OFF")
        self._connection.execute("PRAGMA synchronous=OFF")
        self._connection.execute("PRAGMA temp_store=FILE")
        self._connection.execute("PRAGMA cache_size=-1024")
        self._connection.execute(
            "CREATE TABLE resamples (id INTEGER PRIMARY KEY, value REAL NOT NULL)"
        )
        self.count = 0

    def add_existing(self, resample_id: int, value: float) -> None:
        try:
            self._connection.execute(
                "INSERT INTO resamples VALUES (?, ?)", (resample_id, value)
            )
        except sqlite3.IntegrityError as error:
            raise CheckpointConflictError(
                f"duplicate resample id {resample_id} in checkpoint"
            ) from error
        self.count += 1

    def add_chunk(self, start: int, chunk: array) -> list[tuple[int, float]]:
        rows = [(start + offset, value) for offset, value in enumerate(chunk)]
        try:
            self._connection.executemany(
                "INSERT INTO resamples VALUES (?, ?)", rows
            )
        except sqlite3.IntegrityError as error:
            raise CheckpointConflictError("duplicate resample id in checkpoint") from error
        self.count += len(rows)
        return rows

    def missing_ranges(self, total: int, chunk_size: int) -> list[tuple[int, int]]:
        ranges: list[tuple[int, int]] = []
        expected = 0
        for (resample_id,) in self._connection.execute(
            "SELECT id FROM resamples ORDER BY id"
        ):
            if resample_id > expected:
                ranges.extend(
                    (start, min(start + chunk_size, resample_id))
                    for start in range(expected, resample_id, chunk_size)
                )
            expected = resample_id + 1
        if expected < total:
            ranges.extend(
                (start, min(start + chunk_size, total))
                for start in range(expected, total, chunk_size)
            )
        return ranges

    def _value_at(self, index: int) -> float:
        row = self._connection.execute(
            "SELECT value FROM resamples ORDER BY value LIMIT 1 OFFSET ?",
            (index,),
        ).fetchone()
        if row is None:
            raise CheckpointError("checkpoint index is incomplete")
        return float(row[0])

    def bounds(self, config: ResampleConfig) -> tuple[float, float]:
        if self.count != config.resamples:
            raise CheckpointError("checkpoint does not contain every resample")
        start, stop = _rank_positions(config.resamples, config.confidence)
        return (
            _interpolate(self._value_at, start),
            _interpolate(self._value_at, stop),
        )

    def close(self) -> None:
        self._connection.close()
        self._temporary.cleanup()

    def __enter__(self) -> "_CheckpointDisk":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _missing_ranges(missing: list[int], chunk_size: int) -> list[tuple[int, int]]:
    if not missing:
        return []
    ranges: list[tuple[int, int]] = []
    run_start = missing[0]
    previous = missing[0]
    for resample_id in missing[1:]:
        if resample_id == previous + 1:
            previous = resample_id
            continue
        ranges.extend(
            (start, min(start + chunk_size, previous + 1))
            for start in range(run_start, previous + 1, chunk_size)
        )
        run_start = resample_id
        previous = resample_id
    ranges.extend(
        (start, min(start + chunk_size, previous + 1))
        for start in range(run_start, previous + 1, chunk_size)
    )
    return ranges


def _bounds_from_mapping(
    completed: dict[int, float],
    config: ResampleConfig,
) -> tuple[float, float]:
    ordered = sorted(completed.values())
    if len(ordered) != config.resamples:
        raise CheckpointError("checkpoint does not contain every resample")
    start, stop = _rank_positions(config.resamples, config.confidence)
    return (
        _interpolate(ordered.__getitem__, start),
        _interpolate(ordered.__getitem__, stop),
    )


def _resume_in_memory(
    sample_directory: pathlib.Path,
    config: ResampleConfig,
    values: array,
    progress_callback: Callable[[int, int], None] | None,
) -> tuple[float, float]:
    completed = _load_chunks(sample_directory, config)
    if len(completed) > config.resamples:
        raise CheckpointConflictError("checkpoint contains too many resample records")
    missing = [
        resample_id
        for resample_id in range(config.resamples)
        if resample_id not in completed
    ]
    ranges = _missing_ranges(
        missing,
        config.chunk_size or max(16, min(4096, config.resamples)),
    )

    def consume(start: int, chunk: array) -> None:
        rows = [(start + offset, value) for offset, value in enumerate(chunk)]
        _store_chunk(sample_directory, rows, config)
        completed.update(rows)
        if progress_callback is not None:
            progress_callback(len(completed), config.resamples)

    _run_ranges(ranges, values, config, consume)
    return _bounds_from_mapping(completed, config)


def _resume_on_disk(
    sample_directory: pathlib.Path,
    config: ResampleConfig,
    values: array,
    progress_callback: Callable[[int, int], None] | None,
) -> tuple[float, float]:
    with _CheckpointDisk() as index:
        for resample_id, value in _iter_chunk_records(sample_directory, config):
            index.add_existing(resample_id, value)
        chunk_size = min(
            config.chunk_size
            or max(16, min(4096, config.resamples)),
            max(1, len(values)),
        )
        ranges = index.missing_ranges(config.resamples, chunk_size)

        def consume(start: int, chunk: array) -> None:
            rows = index.add_chunk(start, chunk)
            _store_chunk(sample_directory, rows, config)
            if progress_callback is not None:
                progress_callback(index.count, config.resamples)

        _run_ranges(ranges, values, config, consume)
        return index.bounds(config)


def resume_bounds(
    *,
    values: array,
    config: ResampleConfig,
    sample_id: Hashable,
    root: str | os.PathLike[str],
    run_id: str,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[float, float]:
    """Compute only missing resample ids and return the stable interval."""
    dataset_hash = dataset_fingerprint(values)
    run_directory = _run_directory(root, run_id)
    sample_directory = _sample_directory(run_directory, sample_id)
    expected = _manifest(run_id, sample_id, dataset_hash, config)
    with _sample_lock(sample_directory):
        _ensure_manifest(sample_directory, expected)
        if config.resamples <= len(values):
            return _resume_in_memory(
                sample_directory, config, values, progress_callback
            )
        return _resume_on_disk(
            sample_directory, config, values, progress_callback
        )
