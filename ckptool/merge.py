"""Merge a sharded checkpoint into a consolidated single-shard checkpoint."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from .errors import CheckpointIntegrityError
from .integrity import hash_blocks
from .load import _check_shard_files, _read_verified
from .manifest import (
    SHARD_DIR,
    Manifest,
    Segment,
    ShardInfo,
    TensorEntry,
    read_manifest,
    write_manifest,
)
from .save import DEFAULT_BLOCK_SIZE


def merge(
    src: str | Path,
    dst: str | Path,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    verify: bool = True,
) -> Manifest:
    """Consolidate ``src`` into a single-shard checkpoint at ``dst``.

    Streams tensor bytes segment-by-segment (constant memory), verifying
    source blocks as they are read and re-hashing everything written.
    """
    src, dst = Path(src), Path(dst)
    manifest = read_manifest(src, verify=verify)
    _check_shard_files(src, manifest)
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / SHARD_DIR).mkdir(parents=True)
    out_rel = f"{SHARD_DIR}/shard-00000.bin"
    out_path = tmp / out_rel
    entries: list[TensorEntry] = []
    fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    out_off = 0
    try:
        for entry in manifest.tensors:
            segments: list[Segment] = []
            written = 0
            for seg in entry.segments:
                if verify:
                    data = _read_verified(src, manifest, seg.shard, seg.offset, seg.nbytes)
                else:
                    sfd = os.open(src / manifest.shards[seg.shard].file, os.O_RDONLY)
                    try:
                        data = os.pread(sfd, seg.nbytes, seg.offset)
                    finally:
                        os.close(sfd)
                os.pwrite(fd, data, out_off)
                segments.append(Segment(shard=0, offset=out_off, nbytes=len(data)))
                out_off += len(data)
                written += len(data)
            if written != entry.nbytes:
                raise CheckpointIntegrityError(
                    f"tensor {entry.name}: segments total {written} != {entry.nbytes}"
                )
            entries.append(
                TensorEntry(
                    name=entry.name,
                    dtype=entry.dtype,
                    shape=list(entry.shape),
                    nbytes=entry.nbytes,
                    sha256=entry.sha256,
                    segments=segments,
                )
            )
        os.fsync(fd)
    finally:
        os.close(fd)
    with open(out_path, "rb") as fh:
        content = fh.read()
    shard_info = ShardInfo(
        file=out_rel, nbytes=len(content), block_hashes=hash_blocks(content, block_size)
    )
    merged = Manifest(
        tensors=entries,
        shards=[shard_info],
        block_size=block_size,
        num_shards=1,
        step=manifest.step,
        metadata=dict(manifest.metadata),
    )
    write_manifest(merged, tmp)
    if dst.exists():
        shutil.rmtree(dst)
    os.replace(tmp, dst)
    return merged
