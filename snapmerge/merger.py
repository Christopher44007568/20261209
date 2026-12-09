"""Sample-count-weighted snapshot merge engine (two-pass, streaming).

The synchronizer combines the *winning* snapshot of every member into one
parameter state.  The rules, in order, are:

1. Each ``(member_id, version)`` pair may enter the merge exactly once;
   exact repeats are recorded as duplicates and ignored.
2. Only the highest version seen for a member survives.  A lower version
   arriving after a higher one is stale and never contributes weight.
3. Placeholder, malformed and tensor-set-mismatched snapshots are rejected
   before any of their bytes enter an accumulator.
4. Every surviving tensor is merged by sample cardinality:
   ``out = sum(weight_i * tensor_i) / sum(weight_i)``.

The two passes keep the memory peak close to a *single* state:

* ingest only parses manifests (small JSON) and records, per member, the
  highest-version winning directory plus a once-only ledger;
* merge first streams every winner's checksums (bytes hashed, not stored),
  then accumulates fixed-size tensor chunks read directly from disk.

At any instant the live data is one output tensor plus one chunk per member,
so scaling to many members never copies every snapshot into RAM.  Members are
processed in sorted id order for arrival-order-independent rounding.
"""

from __future__ import annotations

import array
import math
from collections.abc import Iterable, Sequence
from pathlib import Path

from .errors import NoValidSnapshotError
from .model import (
    IncludedSnapshot,
    MergeResult,
    RejectedSnapshot,
    RejectReason,
    TensorSpec,
)
from .npy import NpyChunkWriter, read_npy_segment
from .snapshot import (
    is_placeholder,
    load_manifest,
    verify_snapshot_integrity,
)

CHUNK_SIZE = 1 << 16


class _Candidate:
    """Lightweight winning-snapshot handle; no tensor bytes are held."""

    __slots__ = ("path", "version", "sample_count", "tensor_files", "numel")

    def __init__(self, path, version, sample_count, tensor_files, numel):
        self.path = path
        self.version = version
        self.sample_count = sample_count
        # canonical tensor name -> on-disk npy file
        self.tensor_files = tensor_files
        self.numel = numel


class SnapshotSynchronizer:
    """Accumulate member snapshots into one deterministic merged state."""

    def __init__(
        self,
        specs: Sequence[TensorSpec] | None = None,
        *,
        min_version: int = 0,
        known_members: Iterable[str] | None = None,
        chunk_size: int = CHUNK_SIZE,
    ) -> None:
        if isinstance(min_version, bool) or not isinstance(min_version, int):
            raise TypeError("min_version must be an integer")
        if min_version < 0:
            raise ValueError("min_version must be non-negative")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        self._specs = list(specs) if specs is not None else None
        self._min_version = min_version
        self._known_members = (
            frozenset(known_members) if known_members is not None else None
        )
        self._chunk_size = chunk_size

        # member_id -> winning _Candidate
        self._winners: dict[str, _Candidate] = {}
        # (member_id, version) -> snapshot path, the once-only ledger.
        self._seen: dict[tuple[str, int], str] = {}
        self._rejected: list[RejectedSnapshot] = []

    @property
    def rejected(self) -> tuple[RejectedSnapshot, ...]:
        return tuple(self._rejected)

    @property
    def winning_members(self) -> tuple[str, ...]:
        return tuple(sorted(self._winners))

    def ingest_directory(self, directory) -> Snapshot | None:
        """Validate and ingest one snapshot directory.

        Returns the winning :class:`Snapshot` when the call changed state,
        otherwise ``None`` (the snapshot was rejected or superseded).
        """

        path = str(directory)
        member_id: str | None = None
        version: int | None = None
        try:
            manifest = load_manifest(directory)
        except Exception as exc:
            self._rejected.append(
                RejectedSnapshot(path, None, None, RejectReason.MALFORMED, str(exc))
            )
            return None

        member_id = manifest["member_id"]
        version = manifest["version"]

        if self._known_members is not None and member_id not in self._known_members:
            self._rejected.append(
                RejectedSnapshot(
                    path,
                    member_id,
                    version,
                    RejectReason.UNKNOWN_MEMBER,
                    "member is not part of the configured membership",
                )
            )
            return None

        if is_placeholder(manifest):
            self._rejected.append(
                RejectedSnapshot(
                    path,
                    member_id,
                    version,
                    RejectReason.PLACEHOLDER,
                    "snapshot carries no tensor payload",
                )
            )
            return None

        if version < self._min_version:
            self._rejected.append(
                RejectedSnapshot(
                    path,
                    member_id,
                    version,
                    RejectReason.STALE_VERSION,
                    f"version {version} below floor {self._min_version}",
                )
            )
            return None

        key = (member_id, version)
        if key in self._seen:
            self._rejected.append(
                RejectedSnapshot(
                    path,
                    member_id,
                    version,
                    RejectReason.DUPLICATE,
                    f"{member_id} v{version} already submitted once",
                )
            )
            return None

        try:
            numel = verify_snapshot_integrity(directory, manifest, self._specs)
        except Exception as exc:
            reason = RejectReason.TENSOR_MISMATCH
            self._rejected.append(
                RejectedSnapshot(path, member_id, version, reason, str(exc))
            )
            return None

        tensor_files = {
            name: str(Path(path) / entry["file"])
            for name, entry in sorted(manifest["tensors"].items())
        }
        candidate = _Candidate(
            path, version, int(manifest["sample_count"]), tensor_files, numel
        )

        # Ledger bookkeeping happens only after the snapshot fully validates.
        self._seen[key] = path
        current = self._winners.get(member_id)
        if current is None or version > current.version:
            self._winners[member_id] = candidate
            return candidate
        if version < current.version:
            self._rejected.append(
                RejectedSnapshot(
                    path,
                    member_id,
                    version,
                    RejectReason.STALE_VERSION,
                    f"newer version {current.version} already present",
                )
            )
        return None

    def merge(self) -> MergeResult:
        """Combine all winning snapshots into the final weighted state."""

        if not self._winners:
            raise NoValidSnapshotError("no admissible snapshots to merge")

        ordered = self._healthy_winners()
        total_weight = sum(candidate.sample_count for candidate in ordered)
        tensor_names = sorted(ordered[0].tensor_files)
        merged: dict[str, array.array] = {}
        for name in tensor_names:
            merged[name] = _stream_weighted_merge(
                [candidate.tensor_files[name] for candidate in ordered],
                [candidate.sample_count for candidate in ordered],
                total_weight,
                self._chunk_size,
            )

        top_version = max(candidate.version for candidate in ordered)
        included = [
            IncludedSnapshot(
                member_id=name,
                version=candidate.version,
                sample_count=candidate.sample_count,
                path=candidate.path,
            )
            for name, candidate in zip(sorted(self._winners), ordered)
        ]
        return MergeResult(
            version=top_version,
            total_sample_count=total_weight,
            tensors=merged,
            included=included,
            rejected=list(self._rejected),
        )

    def merge_to_directory(self, output) -> MergeResult:
        """Stream the merge straight into NPY files under ``output``.

        Unlike :meth:`merge`, no full output tensor is held: each chunk is
        accumulated and appended to its file, so the live data is bounded by
        one chunk per member plus the chunk accumulator.  The returned result
        carries only bookkeeping (its ``tensors`` map is empty by design).
        """

        if not self._winners:
            raise NoValidSnapshotError("no admissible snapshots to merge")
        ordered = self._healthy_winners()
        total_weight = sum(candidate.sample_count for candidate in ordered)

        tensor_names = sorted(ordered[0].tensor_files)
        length = ordered[0].numel
        tensor_dir = Path(output) / "tensors"
        tensor_dir.mkdir(parents=True, exist_ok=True)
        role_by_name = {
            spec.name: spec.role.value for spec in (self._specs or [])
        }
        index = {}
        for name in tensor_names:
            safe = name.replace("/", "_").replace("..", "_")
            target = tensor_dir / f"{safe}.npy"
            files = [candidate.tensor_files[name] for candidate in ordered]
            weights = [candidate.sample_count for candidate in ordered]
            _stream_weighted_merge_to_file(
                target, files, weights, total_weight, length, self._chunk_size
            )
            index[name] = {
                "role": role_by_name.get(name, "parameter"),
                "file": f"tensors/{safe}.npy",
                "numel": length,
            }

        top_version = max(candidate.version for candidate in ordered)
        included = [
            IncludedSnapshot(
                member_id=self._member_of(candidate),
                version=candidate.version,
                sample_count=candidate.sample_count,
                path=candidate.path,
            )
            for candidate in ordered
        ]
        return MergeResult(
            version=top_version,
            total_sample_count=total_weight,
            tensors={},
            included=included,
            rejected=list(self._rejected),
        ), index

    def _healthy_winners(self) -> list[_Candidate]:
        """Re-checksum winners and drop any that fail at merge time.

        Tampering discovered here is recorded as a rejection instead of
        aborting the whole recovery, so one bad member cannot poison the rest.
        """
        candidates = [self._winners[name] for name in sorted(self._winners)]
        baseline = next(
            (candidate for candidate in candidates if self._is_intact(candidate)),
            None,
        )
        if baseline is None:
            raise NoValidSnapshotError("no intact snapshots survive verification")
        healthy: list[_Candidate] = []
        expected_names = set(baseline.tensor_files)
        for candidate in candidates:
            if not self._is_intact(candidate):
                continue
            if set(candidate.tensor_files) != expected_names:
                self._reject(candidate, RejectReason.TENSOR_MISMATCH,
                             "tensor set diverges from the merge set")
                continue
            if candidate.numel != baseline.numel:
                self._reject(candidate, RejectReason.TENSOR_MISMATCH,
                             f"length {candidate.numel} != {baseline.numel}")
                continue
            healthy.append(candidate)
        if not healthy:
            raise NoValidSnapshotError("no intact snapshots survive verification")
        return healthy

    def _is_intact(self, candidate: _Candidate) -> bool:
        try:
            manifest = load_manifest(candidate.path)
            verify_snapshot_integrity(candidate.path, manifest, None)
        except Exception as exc:
            self._reject(candidate, RejectReason.MALFORMED, str(exc))
            return False
        return True

    def _reject(self, candidate: _Candidate, reason: RejectReason, detail: str):
        self._rejected.append(
            RejectedSnapshot(
                candidate.path,
                self._member_of(candidate),
                candidate.version,
                reason,
                detail,
            )
        )

    def _member_of(self, candidate: _Candidate) -> str:
        for member, winner in self._winners.items():
            if winner is candidate:
                return member
        return Path(candidate.path).name


def merge_directories(
    directories: Iterable,
    *,
    specs: Sequence[TensorSpec] | None = None,
    min_version: int = 0,
    known_members: Iterable[str] | None = None,
    chunk_size: int = CHUNK_SIZE,
) -> MergeResult:
    """Convenience wrapper: ingest every directory then merge once."""

    synchronizer = SnapshotSynchronizer(
        specs,
        min_version=min_version,
        known_members=known_members,
        chunk_size=chunk_size,
    )
    for directory in directories:
        synchronizer.ingest_directory(directory)
    return synchronizer.merge()


def _stream_weighted_merge(
    files: list[str],
    weights: list[int],
    total_weight: int,
    chunk_size: int,
) -> array.array:
    """Float64 sample-weighted mean over on-disk tensors, chunk by chunk."""

    _, _, _, _, length = _inspect(files[0])
    output = array.array("d", [0.0]) * length
    inv_total = 1.0 / total_weight
    scratch: array.array | None = None
    for start in range(0, length, chunk_size):
        end = min(start + chunk_size, length)
        accumulator = array.array("d", [0.0]) * (end - start)
        for file_path, weight in zip(files, weights):
            scale = weight * inv_total
            segment = read_npy_segment(
                file_path, start, end - start, out=scratch
            )
            scratch = segment
            for offset in range(end - start):
                accumulator[offset] += segment[offset] * scale
        output[start:end] = accumulator
    return output


def _stream_weighted_merge_to_file(
    target: Path,
    files: list[str],
    weights: list[int],
    total_weight: int,
    length: int,
    chunk_size: int,
) -> None:
    """Accumulate each chunk and append it, never holding the whole tensor."""

    inv_total = 1.0 / total_weight
    scratch: array.array | None = None
    with NpyChunkWriter(target, length) as writer:
        for start in range(0, length, chunk_size):
            count = min(chunk_size, length - start)
            accumulator = array.array("d", [0.0]) * count
            for file_path, weight in zip(files, weights):
                scale = weight * inv_total
                segment = read_npy_segment(file_path, start, count, out=scratch)
                scratch = segment
                for offset in range(count):
                    accumulator[offset] += segment[offset] * scale
            writer.write(accumulator)


def _inspect(file_path: str):
    from .npy import inspect_npy

    return inspect_npy(file_path)


def max_abs_diff(left: array.array, right: array.array) -> float:
    """Maximum absolute element-wise difference between two flat tensors."""

    if len(left) != len(right):
        raise ValueError("tensors must have equal length")
    worst = 0.0
    for a, b in zip(left, right):
        diff = abs(a - b)
        if diff > worst:
            worst = diff
    return worst


def relative_diff(left: array.array, right: array.array) -> float:
    """Maximum relative difference, normalised by the reference magnitude."""

    if len(left) != len(right):
        raise ValueError("tensors must have equal length")
    worst = 0.0
    for a, b in zip(left, right):
        denom = max(abs(b), 1e-12)
        diff = abs(a - b) / denom
        if not math.isfinite(diff):
            return math.inf
        if diff > worst:
            worst = diff
    return worst
