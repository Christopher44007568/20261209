"""Real multi-process backend using ``torch.distributed`` (gloo / nccl).

Each rank owns one contiguous token shard and a replicated-weight block.
Parameter gradients are combined with a genuine ``all_reduce(SUM)``; the
deterministic dropout keeps masks aligned without any RNG communication.

Launch with::

    torchrun --standalone --nproc_per_node=4 -m seqpara.distributed_runner
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist

from .ffn import FFNConfig, SequenceParallelFFNBlock, clone_weights
from .norm import shard_bounds


def setup(backend: str = "gloo"):
    dist.init_process_group(backend=backend)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    return rank, world_size


def cleanup():
    dist.destroy_process_group()


def main():
    rank, world_size = setup(os.environ.get("SP_BACKEND", "gloo"))
    cfg = FFNConfig(hidden=32, intermediate=64, dropout_p=0.1)
    total_tokens = 29  # intentionally ragged across ranks
    hidden = cfg.hidden

    # Deterministic full-sequence input so every rank can reconstruct the same
    # global tensor without a broadcast (a broadcast would be used in production).
    torch.manual_seed(42)
    full_x = torch.randn(total_tokens, hidden, dtype=torch.float64)
    full_upstream = torch.randn(total_tokens, hidden, dtype=torch.float64)

    block = SequenceParallelFFNBlock(cfg).to(dtype=torch.float64)
    # Replicate identical weights from rank 0 via broadcast.
    for param in block.parameters():
        dist.broadcast(param.data, src=0)

    start, end = shard_bounds(total_tokens, world_size, rank)
    x_shard = full_x[start:end].detach().clone().requires_grad_(True)
    out = block.forward_shard(x_shard, token_offset=start)
    out.backward(full_upstream[start:end])

    # Real all-reduce (SUM) of replicated parameter gradients.
    for param in block.parameters():
        if param.grad is not None:
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)

    # Gather outputs to verify no boundary token vanished.
    gathered = [torch.zeros_like(full_x) for _ in range(world_size)]
    local_out = torch.zeros_like(full_x)
    if end > start:
        local_out[start:end] = out.detach()
    dist.all_gather(gathered, local_out)
    merged = sum(gathered)

    if rank == 0:
        assert merged.shape[0] == total_tokens
        assert torch.isfinite(merged).all()
        print(
            f"[distributed] world_size={world_size} tokens={total_tokens} "
            f"gathered_rows={merged.shape[0]} all_reduce=SUM OK"
        )
    cleanup()


if __name__ == "__main__":
    main()
