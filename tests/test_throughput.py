"""Throughput gate: SP must beat the memory-matched DP baseline by >= 1.4x."""

from __future__ import annotations

import torch

from seqpara.benchmark import benchmark


def test_throughput_gate():
    torch.set_num_threads(1)  # deterministic scheduling, no intra-op parallel bias
    result = benchmark(
        total_tokens=2048,
        hidden=128,
        intermediate=512,
        world_size=4,
        repeats=5,
        warmup=2,
    )
    # Headline contract: same memory budget -> SP vs activation-checkpointed DP.
    assert result["speedup_vs_checkpoint"] >= 1.4, result["speedup_vs_checkpoint"]
    # Memory gate re-confirmed end-to-end.
    assert result["memory_ratio"] < 0.40, result["memory_ratio"]
    print(
        f"[throughput] SP/DP-checkpoint={result['speedup_vs_checkpoint']:.3f}x "
        f"mem_ratio={result['memory_ratio']:.3f}"
    )


if __name__ == "__main__":
    test_throughput_gate()
    print("Throughput gate passed.")
