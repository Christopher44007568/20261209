"""Single-process emulation of a sequence-parallel (SP) forward/backward.

The world is emulated logically: each rank is represented by a token shard and
its own block instance with *replicated* (identical) weights.  Per-rank backward
produces a partial parameter gradient over its own tokens; the emulated
all-reduce sums the partials (``dist.all_reduce(..., SUM)``), reconstructing the
whole-sequence gradient because every token is owned by exactly one rank.
Activation tensors never leave their rank, which is what bounds per-rank memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .ffn import FFNConfig, SequenceParallelFFNBlock, clone_weights
from .norm import shard_bounds


@dataclass
class SPRunResult:
    output: torch.Tensor
    input_grad: torch.Tensor
    param_grads: dict[str, torch.Tensor]
    rank_outputs: list[torch.Tensor]
    rank_input_grads: list[torch.Tensor]
    rank_param_grads: list[dict[str, torch.Tensor]]
    peak_activation_elems: int
    rank_peak_activation_elems: list[int]


def run_sequence_parallel(
    x: torch.Tensor,
    cfg: FFNConfig,
    world_size: int,
    upstream_grad: Optional[torch.Tensor] = None,
    track_memory: bool = True,
) -> SPRunResult:
    """Run the SP block over ``world_size`` emulated ranks.

    ``x`` has shape ``(total_tokens, hidden)``.  Returns the gathered output, the
    gathered input gradient, all-reduced parameter gradients, and per-rank peak
    activation working-set sizes (in elements).
    """
    total_tokens, hidden = x.shape
    if upstream_grad is None:
        upstream_grad = torch.ones_like(x)

    # Replicated weights: rank 0 block is the source of truth.
    blocks = [
        SequenceParallelFFNBlock(cfg).to(dtype=x.dtype) for _ in range(world_size)
    ]
    for block in blocks[1:]:
        clone_weights(blocks[0], block)

    rank_outputs: list[torch.Tensor] = []
    rank_input_grads: list[torch.Tensor] = []
    rank_param_grads: list[dict[str, torch.Tensor]] = []
    rank_peak: list[int] = []

    for rank in range(world_size):
        start, end = shard_bounds(total_tokens, world_size, rank)
        x_shard = x[start:end].detach().clone().requires_grad_(True)

        peak_before = 0
        out_shard = blocks[rank].forward_shard(x_shard, token_offset=start)
        if track_memory:
            shard_tokens = end - start
            peak = estimate_activation_elems(shard_tokens, cfg)
            rank_peak.append(peak_before + peak)

        grad_shard = upstream_grad[start:end]
        out_shard.backward(grad_shard)

        rank_outputs.append(out_shard.detach().clone())
        rank_input_grads.append(
            x_shard.grad.detach().clone() if x_shard.grad is not None
            else torch.zeros_like(x_shard)
        )
        rank_param_grads.append(
            {
                name: (
                    p.grad.detach().clone()
                    if p.grad is not None
                    else torch.zeros_like(p)
                )
                for name, p in blocks[rank].named_parameters()
            }
        )

    # Emulated all-reduce (SUM): shards partition the tokens, so the partial
    # parameter gradients add up to the single-machine gradient.
    allreduced: dict[str, torch.Tensor] = {}
    names = list(rank_param_grads[0].keys())
    for name in names:
        allreduced[name] = sum(partials[name] for partials in rank_param_grads)

    output = torch.cat(rank_outputs, dim=0)
    input_grad = torch.cat(rank_input_grads, dim=0)
    peak_activation = max(rank_peak) if rank_peak else 0

    return SPRunResult(
        output=output,
        input_grad=input_grad,
        param_grads=allreduced,
        rank_outputs=rank_outputs,
        rank_input_grads=rank_input_grads,
        rank_param_grads=rank_param_grads,
        peak_activation_elems=peak_activation,
        rank_peak_activation_elems=rank_peak,
    )


def estimate_activation_elems(tokens: int, cfg: FFNConfig) -> int:
    """Activation working set for ``tokens`` tokens (replicated weights excluded).

    Counts every per-token activation that autograd must retain for the backward
    pass: input/residual, normalized input, GELU pre- and post-activation, the
    second projection output, and the residual output.  The same formula applied
    to ``total_tokens`` gives the single-machine baseline, so the ratio is exact.
    """
    if tokens <= 0:
        return 0
    per_token = (
        cfg.hidden            # input shard (residual branch)
        + cfg.hidden          # normalized input
        + cfg.intermediate    # w1 pre-activation
        + cfg.intermediate    # GELU/post-drop activation
        + cfg.hidden          # w2 output pre-dropout
        + cfg.hidden          # residual output
    )
    return tokens * per_token
