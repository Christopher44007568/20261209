"""Sharded checkpoint restore with cross-worker resharding."""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .errors import CheckpointIntegrityError
from .integrity import flat_view, sha256_bytes
from .manifest import Manifest, TensorEntry, read_manifest


@dataclass
class TensorShard:
    """One worker's slice of a global tensor (flat element range)."""

    name: str
    dtype: np.dtype
    global_shape: tuple[int, ...]
    offset: int  # first flat element index owned by this worker
    array: np.ndarray  # 1-D slice of the flattened tensor
    replicated: bool = False


@dataclass
class WorkerState:
    num_workers: int
    worker_rank: int
    tensors: dict[str, TensorShard]
    step: int | None
    metadata: dict
    manifest: Manifest

    def full_arrays(self) -> dict[str, np.ndarray]:
        """Materialize full tensors (valid when num_workers == 1)."""
        if self.num_workers != 1:
            raise ValueError("state is sharded across workers; use gather()")
        return {
            name: shard.array.reshape(shard.global_shape)
            for name, shard in self.tensors.items()
        }


def _check_shard_files(directory: Path, manifest: Manifest) -> None:
    for shard in manifest.shards:
        path = directory / shard.file
        if not path.is_file():
            raise CheckpointIntegrityError(f"missing shard file: {path}")
        actual = path.getsize() if hasattr(path, "getsize") else os.path.getsize(path)
        if actual != shard.nbytes:
            raise CheckpointIntegrityError(
                f"shard size mismatch: {path} ({actual} != {shard.nbytes})"
            )


def _read_verified(
    directory: Path, manifest: Manifest, shard_idx: int, offset: int, nbytes: int
) -> bytes:
    """Read a byte range, verifying every manifest block it touches."""
    shard = manifest.shards[shard_idx]
    block = manifest.block_size
    first = offset // block
    last = (offset + nbytes - 1) // block
    path = directory / shard.file
    fd = os.open(path, os.O_RDONLY)
    try:
        start = first * block
        length = min((last + 1) * block, shard.nbytes) - start
        raw = os.pread(fd, length, start)
    finally:
        os.close(fd)
    if len(raw) != length:
        raise CheckpointIntegrityError(f"short read on {path}")
    for bi in range(first, last + 1):
        bstart = bi * block - start
        bend = min(bstart + block, len(raw))
        expected = shard.block_hashes[bi]
        if sha256_bytes(raw[bstart:bend]) != expected:
            raise CheckpointIntegrityError(
                f"block hash mismatch: {path} block {bi}"
            )
    rel = offset - start
    return bytes(raw[rel : rel + nbytes])


def _worker_range(
    numel: int, num_workers: int, rank: int, align_elems: int = 1
) -> tuple[int, int, bool]:
    """[start, end) flat element range for ``rank``; replicated if tiny.

    Interior boundaries are rounded down to ``align_elems`` so slices
    stay aligned with manifest verification blocks: every block is then
    read by exactly one worker (no read amplification, direct preadv).
    """
    if numel == 0:
        return 0, 0, True
    if numel < num_workers:
        return 0, numel, True

    def boundary(i: int) -> int:
        raw = i * numel // num_workers
        return (raw // align_elems) * align_elems

    start = boundary(rank) if rank > 0 else 0
    end = boundary(rank + 1) if rank < num_workers - 1 else numel
    return start, end, False


def _fetch_verified(
    directory: Path,
    manifest: Manifest,
    reads: list[tuple[TensorEntry, int, int, int, int]],
    dest: dict[str, TensorShard],
    thread_count: int,
) -> None:
    """Fetch reads block-wise with zero-copy direct reads.

    Blocks fully covered by this worker's reads are ``preadv``-loaded
    straight into the destination tensors and sha256-verified in place
    (no intermediate copy). Partially covered edge blocks go through a
    temporary buffer, are verified, then copied out.
    """
    block_size = manifest.block_size
    # fragment: (block_rel_off, nbytes, entry_name, dest_byte_off)
    fragments: dict[tuple[int, int], list[tuple[int, int, str, int]]] = {}
    for entry, shard_idx, file_off, nbytes, dest_elem_off in reads:
        itemsize = np.dtype(entry.dtype).itemsize
        dest_byte_off = dest_elem_off * itemsize
        pos = 0
        while pos < nbytes:
            bi = (file_off + pos) // block_size
            rel = (file_off + pos) - bi * block_size
            take = min(block_size - rel, nbytes - pos)
            fragments.setdefault((shard_idx, bi), []).append(
                (rel, take, entry.name, dest_byte_off + pos)
            )
            pos += take

    fds: dict[int, int] = {}
    try:
        for shard_idx in {s for s, _ in fragments}:
            fds[shard_idx] = os.open(
                directory / manifest.shards[shard_idx].file, os.O_RDONLY
            )

        def _dest_view(name: str, byte_off: int, nbytes: int) -> np.ndarray:
            shard = dest[name]
            return shard.array.view(np.uint8)[byte_off : byte_off + nbytes]

        def _process_block(task: tuple[tuple[int, int], list]) -> None:
            (shard_idx, bi), frags = task
            frags = sorted(frags)
            shard_info = manifest.shards[shard_idx]
            block_len = min((bi + 1) * block_size, shard_info.nbytes) - bi * block_size
            covered = sum(n for _, n, _, _ in frags)
            contiguous = all(
                frags[i][0] + frags[i][1] == frags[i + 1][0]
                for i in range(len(frags) - 1)
            )
            if covered == block_len and contiguous and frags[0][0] == 0:
                # direct: read the whole block straight into destinations
                bufs = [_dest_view(name, doff, n) for _, n, name, doff in frags]
                got = os.preadv(fds[shard_idx], bufs, bi * block_size)
                if got != block_len:
                    raise CheckpointIntegrityError(
                        f"short read on {shard_info.file} block {bi}"
                    )
                hasher = hashlib.sha256()
                for buf in bufs:
                    hasher.update(buf)
                if hasher.hexdigest() != shard_info.block_hashes[bi]:
                    raise CheckpointIntegrityError(
                        f"block hash mismatch: {shard_info.file} block {bi}"
                    )
            else:
                raw = os.pread(fds[shard_idx], block_len, bi * block_size)
                if len(raw) != block_len:
                    raise CheckpointIntegrityError(
                        f"short read on {shard_info.file} block {bi}"
                    )
                if sha256_bytes(raw) != shard_info.block_hashes[bi]:
                    raise CheckpointIntegrityError(
                        f"block hash mismatch: {shard_info.file} block {bi}"
                    )
                for rel, n, name, doff in frags:
                    _dest_view(name, doff, n)[:] = np.frombuffer(
                        raw, dtype=np.uint8, count=n, offset=rel
                    )

        with ThreadPoolExecutor(max_workers=thread_count) as pool:
            list(pool.map(_process_block, fragments.items()))
    finally:
        for fd in fds.values():
            os.close(fd)


def _fetch_unverified(
    directory: Path,
    manifest: Manifest,
    reads: list[tuple[TensorEntry, int, int, int, int]],
    dest: dict[str, TensorShard],
    thread_count: int,
) -> None:
    def _fetch(read: tuple[TensorEntry, int, int, int, int]) -> None:
        entry, shard_idx, file_off, nbytes, dest_off = read
        fd = os.open(directory / manifest.shards[shard_idx].file, os.O_RDONLY)
        try:
            data = os.pread(fd, nbytes, file_off)
        finally:
            os.close(fd)
        shard = dest[entry.name]
        view = np.frombuffer(data, dtype=shard.dtype)
        shard.array[dest_off : dest_off + view.size] = view

    with ThreadPoolExecutor(max_workers=thread_count) as pool:
        list(pool.map(_fetch, reads))


def load_sharded(
    directory: str | Path,
    *,
    num_workers: int = 1,
    worker_rank: int = 0,
    thread_count: int = 8,
    verify: bool = True,
) -> WorkerState:
    """Restore this worker's share of the checkpoint.

    Every tensor is split into ``num_workers`` contiguous flat-element
    ranges (tiny tensors are replicated), so a checkpoint saved once can
    be restored by any worker count. All bytes read are verified against
    manifest block hashes; any missing or corrupt state raises
    ``CheckpointIntegrityError`` and the restore is invalid.
    """
    if not 0 <= worker_rank < num_workers:
        raise ValueError("worker_rank out of range")
    directory = Path(directory)
    manifest = read_manifest(directory, verify=verify)
    _check_shard_files(directory, manifest)

    plans: list[tuple[TensorEntry, int, int, bool]] = []
    for entry in manifest.tensors:
        itemsize = np.dtype(entry.dtype).itemsize
        if itemsize > 0 and manifest.block_size % itemsize == 0:
            align = max(1, manifest.block_size // itemsize)
        else:
            align = 1
        start, end, replicated = _worker_range(
            entry.numel, num_workers, worker_rank, align
        )
        plans.append((entry, start, end, replicated))

    dest: dict[str, TensorShard] = {}
    reads: list[tuple[TensorEntry, int, int, int, int]] = []
    # read tuple: (entry, shard_idx, file_offset, nbytes, dest_elem_offset)
    for entry, start, end, replicated in plans:
        dtype = np.dtype(entry.dtype)
        numel = end - start
        array = np.empty(numel, dtype=dtype)
        dest[entry.name] = TensorShard(
            name=entry.name,
            dtype=dtype,
            global_shape=tuple(entry.shape),
            offset=start,
            array=array,
            replicated=replicated,
        )
        want_lo = start * dtype.itemsize
        want_hi = end * dtype.itemsize
        base = 0
        for seg in entry.segments:
            seg_lo, seg_hi = base, base + seg.nbytes
            lo, hi = max(want_lo, seg_lo), min(want_hi, seg_hi)
            if lo < hi:
                dest_off = (lo - want_lo) // dtype.itemsize
                reads.append(
                    (entry, seg.shard, seg.offset + (lo - seg_lo), hi - lo, dest_off)
                )
            base = seg_hi

    if verify:
        _fetch_verified(directory, manifest, reads, dest, thread_count)
    else:
        _fetch_unverified(directory, manifest, reads, dest, thread_count)

    return WorkerState(
        num_workers=num_workers,
        worker_rank=worker_rank,
        tensors=dest,
        step=manifest.step,
        metadata=dict(manifest.metadata),
        manifest=manifest,
    )


def load_full(
    directory: str | Path, *, thread_count: int = 8, verify: bool = True
) -> dict[str, np.ndarray]:
    """Restore the complete global state (single worker)."""
    return load_sharded(
        directory, num_workers=1, worker_rank=0, thread_count=thread_count, verify=verify
    ).full_arrays()


def gather(
    worker_states: list[WorkerState], *, verify: bool = True
) -> dict[str, np.ndarray]:
    """Reconstruct the full global state from all workers' shards.

    Verifies disjoint, complete element coverage per tensor and, when all
    workers come from the same manifest, the reconstructed bytes against
    the manifest's per-tensor sha256.
    """
    if not worker_states:
        raise ValueError("no worker states")
    first = worker_states[0]
    for ws in worker_states:
        if ws.num_workers != first.num_workers:
            raise ValueError("inconsistent num_workers")
    if len(worker_states) != first.num_workers:
        raise ValueError(
            f"expected {first.num_workers} worker states, got {len(worker_states)}"
        )
    manifest = first.manifest
    same_manifest = all(ws.manifest is manifest for ws in worker_states)

    full: dict[str, np.ndarray] = {}
    for name, shard0 in first.tensors.items():
        dtype = shard0.dtype
        numel = int(np.prod(shard0.global_shape, dtype=np.int64)) if shard0.global_shape else 1
        flat = np.empty(numel, dtype=dtype)
        covered = np.zeros(numel, dtype=bool)
        for ws in worker_states:
            shard = ws.tensors[name]
            if shard.array.size == 0 and shard.global_shape != shard0.global_shape:
                raise ValueError(f"shape mismatch for {name}")
            if shard.replicated:
                lo, hi = 0, shard.array.size
            else:
                lo = shard.offset
                hi = lo + shard.array.size
            if hi > lo:
                if covered[lo:hi].any() and not shard.replicated:
                    raise ValueError(f"overlapping shards for {name}")
                flat[lo:hi] = shard.array
                covered[lo:hi] = True
        if not covered.all():
            raise CheckpointIntegrityError(f"incomplete coverage for tensor {name}")
        full[name] = flat.reshape(shard0.global_shape)
    if verify and same_manifest:
        index = manifest.tensor_index()

        def _check(name: str) -> None:
            if sha256_bytes(flat_view(full[name])) != index[name].sha256:
                raise CheckpointIntegrityError(f"tensor hash mismatch: {name}")

        with ThreadPoolExecutor(max_workers=min(8, len(full) or 1)) as pool:
            list(pool.map(_check, list(full)))
    return full
