"""Throughput benchmark: sequence-parallel vs. data-parallel baselines.

Three strategies are measured on an identical long-sequence training workload
(forward + backward), all in float32:

* ``dp_full``  : data-parallel style, whole sequence per worker, all activations
                  retained.  Fastest when activations fit, but its working set is
                  the full 1.0x activation memory.
* ``dp_checkpoint`` : same DP layout under a binding per-worker activation budget
                  (the realistic regime where full activations do not fit), so the
                  FFN block is recomputed via activation checkpointing.
* ``sp``        : sequence-parallel sharding, no recomputation; per-rank
                  activations stay under the same budget while GEMMs run once.

The headline 1.4x target compares ``sp`` against ``dp_checkpoint`` -- the only
apples-to-apples DP configuration that respects the same memory budget.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from .ffn import FFNConfig, ReferenceFFNBlock, SequenceParallelFFNBlock, clone_weights
from .norm import shard_bounds
from .parallel import estimate_activation_elems


@dataclass
class BenchResult:
    name: str
    seconds: float
    tokens_per_sec: float
    activation_elems: int


def _time_it(fn, repeats: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    starts = []
    fn()  # one more steady-state touch
    elapsed = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        elapsed.append(time.perf_counter() - t0)
    elapsed.sort()
    return elapsed[len(elapsed) // 2]  # median, robust to CPU scheduling noise


def run_dp_full(x, upstream, cfg, repeats, warmup):
    block = ReferenceFFNBlock(cfg).to(dtype=x.dtype)

    def step():
        block.zero_grad(set_to_none=True)
        x_in = x.detach().clone().requires_grad_(True)
        out = block(x_in)
        out.backward(upstream)
        return out

    seconds = _time_it(step, repeats, warmup)
    elems = estimate_activation_elems(x.shape[0], cfg)
    return BenchResult("dp_full", seconds, x.shape[0] / seconds, elems)


def run_dp_checkpoint(x, upstream, cfg, repeats, warmup):
    block = ReferenceFFNBlock(cfg).to(dtype=x.dtype)

    def step():
        block.zero_grad(set_to_none=True)
        x_in = x.detach().clone().requires_grad_(True)
        # Activation checkpointing: only the input is retained; the whole FFN
        # transformation is recomputed during backward.
        out = torch.utils.checkpoint.checkpoint(
            block, x_in, use_reentrant=False
        )
        out.backward(upstream)
        return out

    seconds = _time_it(step, repeats, warmup)
    # Checkpointed working set retains only the input shard plus checkpoint bookkeeping.
    elems = x.shape[0] * cfg.hidden
    return BenchResult(
        "dp_checkpoint", seconds, x.shape[0] / seconds, elems
    )


def run_sp(x, upstream, cfg, world_size, repeats, warmup):
    total_tokens = x.shape[0]
    blocks = [
        SequenceParallelFFNBlock(cfg).to(dtype=x.dtype)
        for _ in range(world_size)
    ]
    for block in blocks[1:]:
        clone_weights(blocks[0], block)

    def step():
        for block in blocks:
            block.zero_grad(set_to_none=True)
        for rank in range(world_size):
            start, end = shard_bounds(total_tokens, world_size, rank)
            x_shard = x[start:end].detach().clone().requires_grad_(True)
            out = blocks[rank].forward_shard(x_shard, token_offset=start)
            out.backward(upstream[start:end])

    seconds = _time_it(step, repeats, warmup)
    shard_tokens = max(
        shard_bounds(total_tokens, world_size, r)[1]
        - shard_bounds(total_tokens, world_size, r)[0]
        for r in range(world_size)
    )
    elems = estimate_activation_elems(shard_tokens, cfg)
    return BenchResult(
        f"sp_W{world_size}", seconds, total_tokens / seconds, elems
    )


def benchmark(
    total_tokens=4096,
    hidden=256,
    intermediate=1024,
    world_size=4,
    repeats=5,
    warmup=2,
    dtype=torch.float32,
):
    torch.manual_seed(7)
    cfg = FFNConfig(hidden=hidden, intermediate=intermediate, dropout_p=0.1)
    x = torch.randn(total_tokens, hidden, dtype=dtype)
    upstream = torch.randn(total_tokens, hidden, dtype=dtype)

    dp_full = run_dp_full(x, upstream, cfg, repeats, warmup)
    dp_ckpt = run_dp_checkpoint(x, upstream, cfg, repeats, warmup)
    sp = run_sp(x, upstream, cfg, world_size, repeats, warmup)

    speedup_vs_ckpt = sp.tokens_per_sec / dp_ckpt.tokens_per_sec
    speedup_vs_full = sp.tokens_per_sec / dp_full.tokens_per_sec
    mem_ratio = sp.activation_elems / dp_full.activation_elems

    print("\n=== Throughput benchmark (forward+backward, float32) ===")
    for r in (dp_full, dp_ckpt, sp):
        print(
            f"{r.name:14s} time={r.seconds*1e3:8.2f} ms  "
            f"throughput={r.tokens_per_sec:10.0f} tok/s  "
            f"act_elems={r.activation_elems:9d}"
        )
    print(f"\nSP / DP-checkpoint throughput : {speedup_vs_ckpt:.3f}x  (target >= 1.4)")
    print(f"SP / DP-full throughput       : {speedup_vs_full:.3f}x")
    print(f"SP per-rank / DP-full memory  : {mem_ratio:.3f}  (target < 0.40)")
    return {
        "dp_full": dp_full,
        "dp_checkpoint": dp_ckpt,
        "sp": sp,
        "speedup_vs_checkpoint": speedup_vs_ckpt,
        "speedup_vs_full": speedup_vs_full,
        "memory_ratio": mem_ratio,
    }


if __name__ == "__main__":
    torch.set_num_threads(max(1, torch.get_num_threads()))
    benchmark()
