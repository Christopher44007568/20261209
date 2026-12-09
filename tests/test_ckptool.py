"""Round-trip, resharding, merge and integrity tests for ckptool."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from ckptool import (
    CheckpointIntegrityError,
    gather,
    load_full,
    load_sharded,
    merge,
    save_sharded,
)
from ckptool.manifest import MANIFEST_NAME, read_manifest


def make_state(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "model.layer0.weight": rng.standard_normal((33, 17)).astype(np.float32),
        "model.layer0.bias": rng.standard_normal(17).astype(np.float32),
        "model.layer1.weight": rng.standard_normal((17, 5)).astype(np.float32),
        "optim.exp_avg.layer0": rng.standard_normal((33, 17)).astype(np.float32),
        "optim.exp_avg_sq.layer0": rng.standard_normal((33, 17)).astype(np.float32),
        "optim.step": np.array(41, dtype=np.int64),
        "optim.lr": np.array(1e-3, dtype=np.float64),
        "model.mask": (rng.standard_normal((9, 4)) > 0),
        "model.empty": np.empty((0,), dtype=np.float32),
    }


def assert_state_equal(a: dict, b: dict) -> None:
    assert set(a) == set(b)
    for name in a:
        assert a[name].dtype == b[name].dtype, name
        assert a[name].shape == b[name].shape, name
        assert np.array_equal(a[name], b[name]), name


def test_roundtrip_bitwise(tmp_path: Path) -> None:
    state = make_state()
    save_sharded(state, tmp_path / "ckpt", num_shards=4, block_size=1024, step=41)
    restored = load_full(tmp_path / "ckpt")
    assert_state_equal(restored, state)
    manifest = read_manifest(tmp_path / "ckpt")
    assert manifest.step == 41


@pytest.mark.parametrize("saved_shards", [1, 3, 7])
@pytest.mark.parametrize("workers", [1, 2, 3, 5, 8])
def test_reshard_any_worker_count(tmp_path: Path, saved_shards: int, workers: int) -> None:
    state = make_state()
    save_sharded(state, tmp_path / "ckpt", num_shards=saved_shards, block_size=512)
    parts = [
        load_sharded(tmp_path / "ckpt", num_workers=workers, worker_rank=r)
        for r in range(workers)
    ]
    assert_state_equal(gather(parts), state)


def test_reshard_partitions_are_disjoint_and_complete(tmp_path: Path) -> None:
    state = make_state()
    save_sharded(state, tmp_path / "ckpt", num_shards=2, block_size=512)
    workers = 4
    parts = [
        load_sharded(tmp_path / "ckpt", num_workers=workers, worker_rank=r)
        for r in range(workers)
    ]
    for name, shard in parts[0].tensors.items():
        numel = state[name].size
        if shard.replicated:
            for p in parts:
                assert np.array_equal(p.tensors[name].array, state[name].ravel())
            continue
        coverage = np.zeros(numel, dtype=bool)
        for p in parts:
            s = p.tensors[name]
            assert not coverage[s.offset : s.offset + s.array.size].any()
            coverage[s.offset : s.offset + s.array.size] = True
        assert coverage.all()


def test_different_worker_counts_produce_different_slices(tmp_path: Path) -> None:
    state = make_state()
    save_sharded(state, tmp_path / "ckpt", num_shards=2, block_size=512)
    name = "model.layer0.weight"
    w2 = load_sharded(tmp_path / "ckpt", num_workers=2, worker_rank=0).tensors[name]
    w3 = load_sharded(tmp_path / "ckpt", num_workers=3, worker_rank=0).tensors[name]
    assert (w2.offset, w2.array.size) != (w3.offset, w3.array.size)


def test_merge_produces_single_shard_checkpoint(tmp_path: Path) -> None:
    state = make_state()
    save_sharded(state, tmp_path / "ckpt", num_shards=5, block_size=512, step=9)
    merged = merge(tmp_path / "ckpt", tmp_path / "merged")
    assert merged.num_shards == 1
    assert len(merged.shards) == 1
    assert merged.step == 9
    assert_state_equal(load_full(tmp_path / "merged"), state)
    # merged checkpoint can itself be resharded to any worker count
    parts = [
        load_sharded(tmp_path / "merged", num_workers=3, worker_rank=r) for r in range(3)
    ]
    assert_state_equal(gather(parts), state)


def test_missing_shard_fails(tmp_path: Path) -> None:
    state = make_state()
    save_sharded(state, tmp_path / "ckpt", num_shards=3, block_size=512)
    os.remove(tmp_path / "ckpt" / "shards" / "shard-00001.bin")
    with pytest.raises(CheckpointIntegrityError):
        load_full(tmp_path / "ckpt")


def test_corrupt_shard_fails(tmp_path: Path) -> None:
    state = make_state()
    save_sharded(state, tmp_path / "ckpt", num_shards=2, block_size=512)
    shard = tmp_path / "ckpt" / "shards" / "shard-00000.bin"
    data = bytearray(shard.read_bytes())
    data[100] ^= 0xFF
    shard.write_bytes(bytes(data))
    with pytest.raises(CheckpointIntegrityError):
        load_full(tmp_path / "ckpt")


def test_tampered_manifest_fails(tmp_path: Path) -> None:
    state = make_state()
    save_sharded(state, tmp_path / "ckpt", num_shards=2, block_size=512)
    path = tmp_path / "ckpt" / MANIFEST_NAME
    payload = json.loads(path.read_text())
    payload["manifest"]["tensors"][0]["sha256"] = "0" * 64
    path.write_text(json.dumps(payload))
    with pytest.raises(CheckpointIntegrityError):
        load_full(tmp_path / "ckpt")


def test_gather_detects_missing_worker(tmp_path: Path) -> None:
    state = make_state()
    save_sharded(state, tmp_path / "ckpt", num_shards=2, block_size=512)
    parts = [
        load_sharded(tmp_path / "ckpt", num_workers=3, worker_rank=r) for r in (0, 1)
    ]
    with pytest.raises(ValueError):
        gather(parts)


def test_storage_bloat_within_20_percent(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    state = {
        f"tensor{i}": rng.standard_normal((256, 256)).astype(np.float32)
        for i in range(32)  # ~8 MiB raw
    }
    raw = sum(a.nbytes for a in state.values())
    save_sharded(state, tmp_path / "ckpt", num_shards=4, block_size=1 << 20)
    on_disk = sum(f.stat().st_size for f in (tmp_path / "ckpt").rglob("*") if f.is_file())
    assert on_disk <= raw * 1.20
