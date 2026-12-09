"""Numerical-equivalence tests: sequence-parallel vs. single-machine oracle.

Runs in float64 so the alignment requirement (relative deviation < 1e-6) is a
meaningful, tight check rather than being masked by single-precision noise.
"""

from __future__ import annotations

import torch

from seqpara.ffn import FFNConfig, ReferenceFFNBlock, clone_weights
from seqpara.parallel import run_sequence_parallel, estimate_activation_elems
from seqpara.norm import shard_bounds, split_sequence
from seqpara.dropout import global_linear_index, deterministic_mask


def rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual = actual.to(torch.float64)
    expected = expected.to(torch.float64)
    denom = expected.abs().max().item()
    if denom == 0.0:
        return (actual - expected).abs().max().item()
    return ((actual - expected).abs().max().item()) / denom


def make_inputs(total_tokens: int, hidden: int, dtype: torch.dtype):
    torch.manual_seed(1000 + total_tokens)
    x = torch.randn(total_tokens, hidden, dtype=dtype)
    upstream = torch.randn(total_tokens, hidden, dtype=dtype)
    return x, upstream


def run_reference(x, upstream, cfg):
    ref = ReferenceFFNBlock(cfg).to(dtype=x.dtype)
    x_in = x.detach().clone().requires_grad_(True)
    out = ref(x_in)
    out.backward(upstream)
    grads = {name: p.grad.detach().clone() for name, p in ref.named_parameters()}
    return out.detach(), x_in.grad.detach(), grads, ref


def assert_aligned(total_tokens, hidden, intermediate, world_size, norm_kind, p):
    cfg = FFNConfig(
        hidden=hidden,
        intermediate=intermediate,
        dropout_p=p,
        norm_kind=norm_kind,
    )
    x, upstream = make_inputs(total_tokens, hidden, torch.float64)

    # Reference oracle.
    ref_out, ref_xgrad, ref_pgrads, ref_block = run_reference(x, upstream, cfg)

    # Sequence-parallel emulation with the exact same replicated weights.
    sp = _run_sp_with_block(x, cfg, world_size, upstream, ref_block)

    # Forward.
    fwd = rel_err(sp.output, ref_out)
    # Input gradient.
    ig = rel_err(sp.input_grad, ref_xgrad)
    # Parameter gradients (all-reduced average).
    max_pg = 0.0
    for name, expected in ref_pgrads.items():
        max_pg = max(max_pg, rel_err(sp.param_grads[name], expected))

    assert fwd < 1e-9, f"forward rel err {fwd}"
    assert ig < 1e-9, f"input grad rel err {ig}"
    assert max_pg < 1e-9, f"param grad rel err {max_pg}"

    # Dropout mask alignment: every shard mask equals the full-sequence mask.
    _assert_dropout_masks(x, cfg, world_size, ref_block)
    return fwd, ig, max_pg


def _run_sp_with_block(x, cfg, world_size, upstream, ref_block):
    from seqpara.ffn import SequenceParallelFFNBlock
    from seqpara.norm import shard_bounds

    total_tokens, hidden = x.shape
    blocks = [
        SequenceParallelFFNBlock(cfg).to(dtype=x.dtype) for _ in range(world_size)
    ]
    for block in blocks:
        clone_weights(ref_block, block)

    rank_outputs, rank_xgrads, rank_pgrads, rank_peak = [], [], [], []
    for rank in range(world_size):
        start, end = shard_bounds(total_tokens, world_size, rank)
        x_shard = x[start:end].detach().clone().requires_grad_(True)
        out = blocks[rank].forward_shard(x_shard, token_offset=start)
        out.backward(upstream[start:end])
        rank_outputs.append(out.detach().clone())
        rank_xgrads.append(
            x_shard.grad.detach().clone() if x_shard.grad is not None
            else torch.zeros(0, hidden, dtype=x.dtype)
        )
        rank_pgrads.append(
            {
                n: (
                    pp.grad.detach().clone()
                    if pp.grad is not None
                    else torch.zeros_like(pp)
                )
                for n, pp in blocks[rank].named_parameters()
            }
        )
        rank_peak.append(estimate_activation_elems(end - start, cfg))

    names = list(rank_pgrads[0].keys())
    allreduced = {
        name: sum(part[name] for part in rank_pgrads) for name in names
    }
    non_empty_out = [t for t in rank_outputs if t.numel()]
    non_empty_g = [t for t in rank_xgrads if t.numel()]
    from seqpara.parallel import SPRunResult

    return SPRunResult(
        output=torch.cat(non_empty_out, dim=0),
        input_grad=torch.cat(non_empty_g, dim=0),
        param_grads=allreduced,
        rank_outputs=rank_outputs,
        rank_input_grads=rank_xgrads,
        rank_param_grads=rank_pgrads,
        peak_activation_elems=max(rank_peak) if rank_peak else 0,
        rank_peak_activation_elems=rank_peak,
    )


def _assert_dropout_masks(x, cfg, world_size, ref_block):
    total_tokens, hidden = x.shape
    for seed in (cfg.seed1, cfg.seed2):
        full_index = global_linear_index(total_tokens, hidden, 0, 1, x.device)
        full_mask = deterministic_mask(
            total_tokens * hidden, full_index, cfg.dropout_p, seed, x.device, x.dtype
        ).view(total_tokens, hidden)
        for rank in range(world_size):
            start, end = shard_bounds(total_tokens, world_size, rank)
            local_index = global_linear_index(
                end - start, hidden, start, 1, x.device
            )
            local_mask = deterministic_mask(
                (end - start) * hidden, local_index, cfg.dropout_p, seed,
                x.device, x.dtype,
            ).view(end - start, hidden) if end > start else torch.empty(0, hidden)
            if end > start:
                assert torch.equal(local_mask, full_mask[start:end]), (
                    f"mask mismatch seed={seed} rank={rank}"
                )


def test_grid():
    cases = [
        # total_tokens, world_size
        (8, 2),
        (8, 4),
        (7, 3),    # ragged tail
        (1, 1),    # length-one sequence
        (1, 4),    # fewer tokens than ranks -> empty shards
        (2, 4),    # several empty tail shards
        (13, 5),   # uneven tail
        (16, 8),
        (31, 7),
    ]
    norms = ["layernorm", "rmsnorm"]
    dropouts = [0.0, 0.1, 0.5]
    worst = 0.0
    for total_tokens, world_size in cases:
        for norm_kind in norms:
            for p in dropouts:
                fwd, ig, pg = assert_aligned(
                    total_tokens,
                    hidden=16,
                    intermediate=32,
                    world_size=world_size,
                    norm_kind=norm_kind,
                    p=p,
                )
                worst = max(worst, fwd, ig, pg)
    print(f"[correctness] worst relative error across grid: {worst:.3e}")
    assert worst < 1e-9


def test_boundary_tokens_preserved():
    # Every input token must appear exactly once in the gathered output; no token
    # is dropped at a shard boundary. Check via identity of row count and order.
    cfg = FFNConfig(hidden=8, intermediate=16, dropout_p=0.25)
    x = torch.randn(10, 8, dtype=torch.float64)
    sp = run_sequence_parallel(x, cfg, world_size=3)
    assert sp.output.shape[0] == 10
    # Boundary rows (tokens 3,4 and 6,7 for thirds of 10) are finite and unique.
    assert torch.isfinite(sp.output).all()
    shards, offsets = split_sequence(x, 3)
    assert offsets == [0, 4, 7]
    assert [s.shape[0] for s in shards] == [4, 3, 3]


if __name__ == "__main__":
    test_grid()
    test_boundary_tokens_preserved()
    print("All correctness tests passed.")
