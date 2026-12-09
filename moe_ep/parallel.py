"""Distributed runner: spawns W gloo workers, collects metrics.

Every rank runs the full deterministic engine; results are written per
rank and merged by the driver.  Histories (loss / dropped ids / load
stats) must be identical on every rank - the driver asserts this.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np


def _ensure_worker_env() -> None:
    """Let spawned workers import torch/numpy and stay single-threaded."""
    import numpy
    import torch

    extra = [os.path.dirname(os.path.dirname(m.__file__))
             for m in (torch, numpy)]
    pp = os.environ.get("PYTHONPATH", "")
    parts = [p for p in pp.split(os.pathsep) if p]
    for e in extra:
        if e not in parts:
            parts.insert(0, e)
    os.environ["PYTHONPATH"] = os.pathsep.join(parts)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "TORCH_NUM_THREADS"):
        os.environ.setdefault(var, "1")


def _worker(rank: int, world: int, cfg_dict: dict, init_file: str,
            out_dir: str, collect_logits: bool) -> None:
    import resource

    from .comm import GlooComm
    from .config import Config
    from .engine import Engine

    cfg = Config(**cfg_dict)
    comm = GlooComm(f"file://{init_file}", rank, world)
    engine = Engine(cfg, comm)
    _warmup()
    comm.barrier()
    t0 = time.perf_counter()
    result = engine.train(collect_logits=collect_logits)
    comm.barrier()
    elapsed = time.perf_counter() - t0
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    _dump_result(out_dir, rank, cfg, result, elapsed, peak_kb)
    if engine.phase_times:
        print(f"[rank {rank}] " + " ".join(
            f"{k}={v:.3f}s" for k, v in sorted(engine.phase_times.items())),
            flush=True)
    comm.close()


def _dump_result(out_dir: str, rank: int, cfg, result: dict,
                 elapsed: float, peak_kb: int) -> None:
    os.makedirs(out_dir, exist_ok=True)
    arrays = {}
    for k, v in result["final_shared"].items():
        arrays[f"shared/{k}"] = v
    for k, v in result["last_grads"].items():
        if k == "experts":
            for e, tensors in v.items():
                for kk, vv in tensors.items():
                    arrays[f"grad/expert/{e}/{kk}"] = vv
        else:
            arrays[f"grad/shared/{k}"] = v
    for e, tensors in result["final_experts"].items():
        for k, v in tensors.items():
            arrays[f"expert/{e}/{k}"] = v
    if result["kept_logits"]:
        for i, entry in enumerate(result["kept_logits"]):
            arrays[f"logits/{i}/ids"] = entry["pos"]
            arrays[f"logits/{i}/val"] = entry["logits"]
    np.savez_compressed(os.path.join(out_dir, f"rank{rank}.npz"), **arrays)
    meta = {
        "rank": rank,
        "workers": cfg.workers,
        "shard_order": cfg.shard_order,
        "history": result["history"],
        "elapsed_sec": elapsed,
        "peak_rss_kb": peak_kb,
        "tokens_total": cfg.tokens_per_step * cfg.steps,
    }
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as fh:
        json.dump(meta, fh)


def run_local(cfg, collect_logits: bool = False) -> dict:
    """In-process single-worker run (the single-machine reference)."""
    import resource

    from .comm import LocalComm
    from .engine import Engine

    _warmup()
    engine = Engine(cfg, LocalComm())
    t0 = time.perf_counter()
    result = engine.train(collect_logits=collect_logits)
    elapsed = time.perf_counter() - t0
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return _assemble(cfg, result, elapsed, peak_kb)


def _warmup() -> None:
    """Trigger lazy imports (torch erf) and BLAS loading outside the
    timed region so throughput numbers reflect steady state."""
    from .model import gelu

    gelu(np.zeros((4, 4), dtype=np.float64))
    np.zeros((8, 8)) @ np.zeros((8, 8))


def _assemble(cfg, result: dict, elapsed: float, peak_kb: int) -> dict:
    lg = result["last_grads"]
    return {
        "workers": cfg.workers,
        "shard_order": cfg.shard_order,
        "history": result["history"],
        "kept_logits": result["kept_logits"],
        "final_shared": result["final_shared"],
        "final_experts": result["final_experts"],
        "last_grads": {
            "shared": {k: lg[k] for k in ("Wr", "br", "Wh", "bh")},
            "experts": lg["experts"],
        },
        "elapsed_sec": elapsed,
        "peak_rss_kb": peak_kb,
        "tokens_total": cfg.tokens_per_step * cfg.steps,
        "tokens_per_sec": cfg.tokens_per_step * cfg.steps / max(elapsed, 1e-9),
    }


def run_distributed(cfg, out_dir: str | None = None,
                    collect_logits: bool = False) -> dict:
    """Spawn ``cfg.workers`` gloo workers and merge their results."""
    import tempfile

    import torch.multiprocessing as mp

    _ensure_worker_env()
    if out_dir is None:
        out_dir = tempfile.mkdtemp(prefix=f"moe_ep_w{cfg.workers}_")
    os.makedirs(out_dir, exist_ok=True)
    init_file = os.path.join(out_dir, "gloo_init")
    ctx = mp.get_context("spawn")
    procs = []
    for rank in range(cfg.workers):
        p = ctx.Process(target=_worker,
                        args=(rank, cfg.workers, cfg.to_dict(), init_file,
                              out_dir, collect_logits))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
    for r, p in enumerate(procs):
        if p.exitcode != 0:
            raise RuntimeError(f"worker {r} exited with {p.exitcode}")
    return _merge(out_dir, cfg)


def _merge(out_dir: str, cfg) -> dict:
    metas, npzs = [], []
    for r in range(cfg.workers):
        with open(os.path.join(out_dir, f"rank{r}.json")) as fh:
            metas.append(json.load(fh))
        npzs.append(np.load(os.path.join(out_dir, f"rank{r}.npz")))
    # Histories must be identical on every rank (exact integers/floats).
    ref = json.dumps(metas[0]["history"], sort_keys=True)
    for m in metas[1:]:
        assert json.dumps(m["history"], sort_keys=True) == ref, (
            "rank histories diverged")
    final_shared = {k: npzs[0][f"shared/{k}"] for k in ("Wr", "br", "Wh", "bh")}
    final_experts = {}
    for e in range(cfg.n_experts):
        owner = e // cfg.experts_per_worker
        final_experts[e] = {k: npzs[owner][f"expert/{e}/{k}"]
                            for k in ("W1", "b1", "W2", "b2")}
    last_grads = {
        "shared": {k: npzs[0][f"grad/shared/{k}"]
                   for k in ("Wr", "br", "Wh", "bh")},
        "experts": {e: {k: npzs[e // cfg.experts_per_worker]
                        [f"grad/expert/{e}/{k}"]
                        for k in ("W1", "b1", "W2", "b2")}
                    for e in range(cfg.n_experts)},
    }
    kept_logits = []
    i = 0
    while f"logits/{i}/ids" in npzs[0]:
        kept_logits.append({
            "ids": npzs[0][f"logits/{i}/ids"],
            "logits": npzs[0][f"logits/{i}/val"],
        })
        i += 1
    elapsed = max(m["elapsed_sec"] for m in metas)
    peak_kb = max(m["peak_rss_kb"] for m in metas)
    return {
        "workers": cfg.workers,
        "shard_order": cfg.shard_order,
        "history": metas[0]["history"],
        "kept_logits": kept_logits,
        "final_shared": final_shared,
        "final_experts": final_experts,
        "last_grads": last_grads,
        "elapsed_sec": elapsed,
        "peak_rss_kb": peak_kb,
        "peak_rss_kb_per_rank": [m["peak_rss_kb"] for m in metas],
        "tokens_total": metas[0]["tokens_total"],
        "tokens_per_sec": metas[0]["tokens_total"] / max(elapsed, 1e-9),
        "out_dir": out_dir,
    }
