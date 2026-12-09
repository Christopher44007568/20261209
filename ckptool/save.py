"""Sharded checkpoint writing."""

from __future__ import annotations

import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Mapping

import numpy as np

from .integrity import flat_view, hash_blocks, sha256_bytes
from .manifest import (
    SHARD_DIR,
    Manifest,
    Segment,
    ShardInfo,
    TensorEntry,
    write_manifest,
)

DEFAULT_SHARD_TARGET = 64 * 1024 * 1024
DEFAULT_BLOCK_SIZE = 1 * 1024 * 1024
MAX_SHARDS = 256
# Shard cut points are aligned so no tensor element is ever split across
# shards (covers all dtypes with itemsize <= ALIGN).
ALIGN = 128


def _as_array(value) -> np.ndarray:
    if isinstance(value, np.ndarray):
        arr = value
    elif hasattr(value, "detach"):  # torch tensor
        arr = value.detach().cpu().numpy()
    else:
        arr = np.asarray(value)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    if arr.dtype.kind in "biuf":
        return arr
    raise TypeError(f"unsupported dtype: {arr.dtype}")


def _plan_layout(
    items: list[tuple[str, np.ndarray]], num_shards: int
) -> list[TensorEntry]:
    entries: list[TensorEntry] = []
    total = sum(a.nbytes for _, a in items)
    per_shard = max(ALIGN, -(-total // num_shards))  # ceil
    shard_idx, shard_used = 0, 0
    for name, arr in items:
        remaining = arr.nbytes
        segments: list[Segment] = []
        while remaining > 0:
            if shard_used >= per_shard and shard_idx < num_shards - 1:
                shard_idx += 1
                shard_used = 0
            avail = per_shard - shard_used
            if shard_idx == num_shards - 1 or remaining <= avail:
                take = remaining  # no intra-tensor split, alignment unneeded
            else:
                take = (avail // ALIGN) * ALIGN
                if take == 0:
                    shard_idx += 1
                    shard_used = 0
                    continue
            segments.append(Segment(shard=shard_idx, offset=shard_used, nbytes=take))
            shard_used += take
            remaining -= take
        entries.append(
            TensorEntry(
                name=name,
                dtype=str(arr.dtype),
                shape=list(arr.shape),
                nbytes=arr.nbytes,
                sha256="",
                segments=segments,
            )
        )
    return entries


def save_sharded(
    state: Mapping[str, object],
    directory: str | Path,
    *,
    num_shards: int | None = None,
    shard_target: int = DEFAULT_SHARD_TARGET,
    block_size: int = DEFAULT_BLOCK_SIZE,
    step: int | None = None,
    metadata: dict | None = None,
    thread_count: int = 8,
) -> Manifest:
    """Write ``state`` (name -> array/tensor) as a sharded checkpoint.

    The layout is independent of any worker topology: tensors are packed
    into byte-balanced shards, so the checkpoint can later be restored
    with any worker count.
    """
    directory = Path(directory)
    items = sorted(((str(k), _as_array(v)) for k, v in state.items()), key=lambda x: x[0])
    if not items:
        raise ValueError("state is empty")
    total = sum(a.nbytes for _, a in items)
    if num_shards is None:
        num_shards = max(1, min(MAX_SHARDS, -(-total // shard_target)))
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")

    entries = _plan_layout(items, num_shards)
    arrays = dict(items)

    tmp = directory.with_name(directory.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / SHARD_DIR).mkdir(parents=True)

    def _write_shard(idx: int) -> ShardInfo:
        path = tmp / SHARD_DIR / f"shard-{idx:05d}.bin"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        size = 0
        try:
            for entry in entries:
                data = flat_view(arrays[entry.name])
                base = 0
                for seg in entry.segments:
                    if seg.shard != idx:
                        base += seg.nbytes
                        continue
                    os.pwrite(fd, data[base : base + seg.nbytes], seg.offset)
                    size = max(size, seg.offset + seg.nbytes)
                    base += seg.nbytes
            os.fsync(fd)
        finally:
            os.close(fd)
        with open(path, "rb") as fh:
            content = fh.read()
        return ShardInfo(
            file=f"{SHARD_DIR}/shard-{idx:05d}.bin",
            nbytes=size,
            block_hashes=hash_blocks(content, block_size),
        )

    def _hash_tensor(entry: TensorEntry) -> str:
        return sha256_bytes(flat_view(arrays[entry.name]))

    with ThreadPoolExecutor(max_workers=thread_count) as pool:
        shards = list(pool.map(_write_shard, range(num_shards)))
        hashes = list(pool.map(_hash_tensor, entries))
    for entry, digest in zip(entries, hashes):
        entry.sha256 = digest

    manifest = Manifest(
        tensors=entries,
        shards=shards,
        block_size=block_size,
        num_shards=num_shards,
        step=step,
        metadata=metadata or {},
    )
    write_manifest(manifest, tmp)

    if directory.exists():
        shutil.rmtree(directory)
    os.replace(tmp, directory)
    return manifest
