"""On-disk snapshot layout, validation and loading.

Layout of one member snapshot directory::

    snapshot_dir/
      manifest.json        # member id, version, sample count, tensor index
      tensors/<name>.npy   # one flat float64 array per declared tensor

A snapshot is *validated before it is consumed*.  Placeholder snapshots
(zero tensors), stale versions and exact duplicates are rejected at the
ingest boundary so they can never contribute sample weight or state.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .errors import (
    PlaceholderSnapshotError,
    SnapshotFormatError,
    TensorSetMismatchError,
)
from .model import TensorRole, TensorSpec
from .npy import read_npy, write_npy

MANIFEST_NAME = "manifest.json"
TENSOR_DIR = "tensors"
FORMAT_VERSION = "snapmerge/1"


def write_snapshot(
    directory: str | Path,
    *,
    member_id: str,
    version: int,
    sample_count: int,
    tensors: dict,
    specs: list[TensorSpec] | None = None,
) -> Path:
    """Persist one member snapshot atomically.

    ``tensors`` maps tensor name to an :class:`array.array`.  When ``specs``
    is omitted every tensor is recorded as a parameter.  The manifest is
    written last via a temp-file rename, so a crashed writer never leaves a
    half-valid snapshot behind.
    """

    _require_member_id(member_id)
    _require_version(version)
    if isinstance(sample_count, bool) or not isinstance(sample_count, int):
        raise TypeError("sample_count must be an integer")
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    if not tensors:
        raise ValueError("a snapshot must carry at least one tensor")

    spec_by_name = {spec.name: spec for spec in (specs or [])}
    root = Path(directory)
    tensor_dir = root / TENSOR_DIR
    tensor_dir.mkdir(parents=True, exist_ok=True)

    index = {}
    for name, values in tensors.items():
        if not isinstance(name, str) or not name:
            raise ValueError("tensor names must be non-empty strings")
        role = spec_by_name.get(name)
        role_value = role.role.value if role else TensorRole.PARAMETER.value
        safe_name = _safe_tensor_name(name)
        target = tensor_dir / f"{safe_name}.npy"
        write_npy(target, values)
        digest = _sha256_file(target)
        index[name] = {
            "role": role_value,
            "file": f"{TENSOR_DIR}/{safe_name}.npy",
            "numel": len(values),
            "sha256": digest,
        }

    manifest = {
        "format": FORMAT_VERSION,
        "member_id": member_id,
        "version": version,
        "sample_count": sample_count,
        "tensors": index,
    }
    manifest_path = root / MANIFEST_NAME
    tmp = manifest_path.with_name(MANIFEST_NAME + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, sort_keys=True, indent=2)
        handle.flush()
        os.replace(tmp, manifest_path)
    return manifest_path


def load_manifest(directory: str | Path) -> dict:
    """Read and structurally validate a snapshot manifest."""

    root = Path(directory)
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise SnapshotFormatError(f"{root}: missing {MANIFEST_NAME}")
    try:
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (json.JSONDecodeError, OSError) as exc:
        raise SnapshotFormatError(f"{manifest_path}: {exc}") from exc

    if not isinstance(manifest, dict):
        raise SnapshotFormatError(f"{manifest_path}: manifest must be an object")
    if manifest.get("format") != FORMAT_VERSION:
        raise SnapshotFormatError(
            f"{manifest_path}: unexpected format {manifest.get('format')!r}"
        )
    member_id = manifest.get("member_id")
    if not isinstance(member_id, str) or not member_id:
        raise SnapshotFormatError(f"{manifest_path}: invalid member_id")
    version = manifest.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 0:
        raise SnapshotFormatError(f"{manifest_path}: invalid version")
    count = manifest.get("sample_count")
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise SnapshotFormatError(f"{manifest_path}: invalid sample_count")
    tensors = manifest.get("tensors")
    if not isinstance(tensors, dict):
        raise SnapshotFormatError(f"{manifest_path}: tensor index must be an object")
    return manifest


def is_placeholder(manifest: dict) -> bool:
    """A placeholder declares the format but carries no tensor payload."""

    return len(manifest.get("tensors", {})) == 0


def load_snapshot(
    directory: str | Path,
    *,
    expected_specs: list[TensorSpec] | None = None,
):
    """Validate every byte of a snapshot and return a :class:`Snapshot`.

    Raises :class:`PlaceholderSnapshotError` for empty snapshots and
    :class:`TensorSetMismatchError` when the tensor set does not match the
    declared specs (a missing, extra or reshaped tensor).
    """

    root = Path(directory)
    manifest = load_manifest(root)
    if is_placeholder(manifest):
        raise PlaceholderSnapshotError(f"{root}: snapshot has no tensors")

    index = manifest["tensors"]
    expected_names = None
    if expected_specs is not None:
        expected_names = {spec.name for spec in expected_specs}
        actual = set(index)
        if actual != expected_names:
            missing = sorted(expected_names - actual)
            extra = sorted(actual - expected_names)
            raise TensorSetMismatchError(
                f"{root}: tensor set mismatch (missing={missing}, extra={extra})"
            )

    tensors = {}
    first_numel = None
    for name in sorted(index):
        entry = index[name]
        selfcheck(
            root,
            entry,
            name,
            expected_numel=None,
        )
        values = read_npy(root / entry["file"])
        if first_numel is None:
            first_numel = len(values)
        elif len(values) != first_numel:
            raise TensorSetMismatchError(
                f"{root}: tensor {name!r} has {len(values)} elements, "
                f"expected {first_numel}"
            )
        tensors[name] = values

    from .model import Snapshot

    return Snapshot(
        member_id=manifest["member_id"],
        version=manifest["version"],
        sample_count=int(manifest["sample_count"]),
        tensors=tensors,
        path=str(root),
    )


def verify_snapshot_integrity(
    directory: str | Path,
    manifest: dict,
    expected_specs: list[TensorSpec] | None = None,
) -> int:
    """Validate tensor set and stream every checksum without holding tensors.

    Returns the common flat tensor length.  Raises on a placeholder, a
    tensor-set mismatch or any sha256/size problem.  The payload bytes are
    hashed and discarded, so the peak memory stays O(1) per tensor file.
    """

    root = Path(directory)
    index = manifest["tensors"]
    if not index:
        raise PlaceholderSnapshotError(f"{root}: snapshot has no tensors")
    if expected_specs is not None:
        expected_names = {spec.name for spec in expected_specs}
        actual = set(index)
        if actual != expected_names:
            missing = sorted(expected_names - actual)
            extra = sorted(actual - expected_names)
            raise TensorSetMismatchError(
                f"{root}: tensor set mismatch (missing={missing}, extra={extra})"
            )

    common_numel = None
    for name in sorted(index):
        entry = index[name]
        if not isinstance(entry, dict) or "file" not in entry or "sha256" not in entry:
            raise SnapshotFormatError(f"{root}: malformed tensor entry for {name!r}")
        target = root / entry["file"]
        if not target.is_file():
            raise SnapshotFormatError(f"{root}: missing tensor file {entry['file']}")
        if _sha256_file(target) != entry["sha256"]:
            raise SnapshotFormatError(f"{target}: checksum mismatch for {name!r}")
        numel = entry.get("numel")
        if common_numel is None:
            common_numel = numel
        elif numel != common_numel:
            raise TensorSetMismatchError(
                f"{root}: tensor {name!r} numel {numel} != {common_numel}"
            )
    if not isinstance(common_numel, int) or common_numel <= 0:
        raise SnapshotFormatError(f"{root}: invalid tensor length {common_numel!r}")
    return common_numel


def selfcheck(root: Path, entry: dict, name: str, *, expected_numel: int | None):
    """Validate one tensor entry's file presence, size and sha256 digest."""

    if not isinstance(entry, dict) or "file" not in entry or "sha256" not in entry:
        raise SnapshotFormatError(f"{root}: malformed tensor entry for {name!r}")
    target = root / entry["file"]
    if not target.is_file():
        raise SnapshotFormatError(f"{root}: missing tensor file {entry['file']}")
    actual_digest = _sha256_file(target)
    if actual_digest != entry["sha256"]:
        raise SnapshotFormatError(f"{target}: checksum mismatch for {name!r}")
    if expected_numel is not None and entry.get("numel") != expected_numel:
        raise TensorSetMismatchError(
            f"{root}: tensor {name!r} numel {entry.get('numel')} != {expected_numel}"
        )


def discover_snapshots(roots: list) -> list[Path]:
    """Return snapshot directories under each input root, sorted for order
    independence.  A root that is itself a snapshot is returned directly."""

    found: list[Path] = []
    for raw in roots:
        root = Path(raw)
        if (root / MANIFEST_NAME).is_file():
            found.append(root)
            continue
        if not root.is_dir():
            raise SnapshotFormatError(f"{root}: input path does not exist")
        for child in sorted(root.iterdir(), key=lambda p: p.name):
            if child.is_dir() and (child / MANIFEST_NAME).is_file():
                found.append(child)
    # De-duplicate identical paths while preserving deterministic order.
    unique = sorted({path.resolve() for path in found}, key=lambda p: str(p))
    return [Path(p) for p in unique]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_tensor_name(name: str) -> str:
    safe = name.replace(os.sep, "_").replace("/", "_").replace("..", "_")
    return safe


def _require_member_id(member_id: str) -> None:
    if not isinstance(member_id, str) or not member_id:
        raise ValueError("member_id must be a non-empty string")


def _require_version(version: int) -> None:
    if isinstance(version, bool) or not isinstance(version, int):
        raise TypeError("version must be an integer")
    if version < 0:
        raise ValueError("version must be non-negative")
