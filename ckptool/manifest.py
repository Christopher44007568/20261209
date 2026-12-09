"""Checkpoint manifest: metadata, layout index and integrity hashes."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .errors import CheckpointLayoutError
from .integrity import sha256_bytes

FORMAT_VERSION = "ckptool/1"
MANIFEST_NAME = "manifest.json"
SHARD_DIR = "shards"


@dataclass
class Segment:
    """Contiguous byte range of a tensor stored inside one shard file."""

    shard: int
    offset: int
    nbytes: int


@dataclass
class TensorEntry:
    name: str
    dtype: str
    shape: list[int]
    nbytes: int
    sha256: str
    segments: list[Segment] = field(default_factory=list)

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n


@dataclass
class ShardInfo:
    file: str
    nbytes: int
    block_hashes: list[str]


@dataclass
class Manifest:
    tensors: list[TensorEntry]
    shards: list[ShardInfo]
    block_size: int
    num_shards: int
    step: int | None = None
    metadata: dict = field(default_factory=dict)
    format: str = FORMAT_VERSION

    def tensor_index(self) -> dict[str, TensorEntry]:
        return {t.name: t for t in self.tensors}

    def to_dict(self) -> dict:
        return asdict(self)

    def digest(self) -> str:
        """Canonical hash over the manifest content (integrity root)."""
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return sha256_bytes(payload.encode("utf-8"))

    @classmethod
    def from_dict(cls, data: dict) -> "Manifest":
        if data.get("format") != FORMAT_VERSION:
            raise CheckpointLayoutError(f"unsupported format: {data.get('format')!r}")
        tensors = [
            TensorEntry(
                name=t["name"],
                dtype=t["dtype"],
                shape=list(t["shape"]),
                nbytes=t["nbytes"],
                sha256=t["sha256"],
                segments=[Segment(**s) for s in t["segments"]],
            )
            for t in data["tensors"]
        ]
        shards = [ShardInfo(**s) for s in data["shards"]]
        return cls(
            tensors=tensors,
            shards=shards,
            block_size=data["block_size"],
            num_shards=data["num_shards"],
            step=data.get("step"),
            metadata=data.get("metadata", {}),
        )


def write_manifest(manifest: Manifest, directory: Path) -> Path:
    payload = {
        "manifest": manifest.to_dict(),
        "manifest_sha256": manifest.digest(),
    }
    path = Path(directory) / MANIFEST_NAME
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    tmp.replace(path)
    return path


def read_manifest(directory: Path, verify: bool = True) -> Manifest:
    path = Path(directory) / MANIFEST_NAME
    if not path.is_file():
        raise CheckpointLayoutError(f"manifest not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    manifest = Manifest.from_dict(payload["manifest"])
    if verify and payload.get("manifest_sha256") != manifest.digest():
        from .errors import CheckpointIntegrityError

        raise CheckpointIntegrityError(f"manifest digest mismatch: {path}")
    return manifest
