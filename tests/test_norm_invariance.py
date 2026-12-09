"""Layer statistics must not change when the sequence dimension is partitioned."""

import torch

from seqpara.norm import LayerNorm, RMSNorm, shard_bounds


def test_norm_shard_invariance():
    total_tokens, hidden, world_size = 11, 8, 4
    x = torch.randn(total_tokens, hidden, dtype=torch.float64)
    for norm in (
        LayerNorm(hidden).to(torch.float64),
        RMSNorm(hidden).to(torch.float64),
    ):
        full = norm(x)
        for rank in range(world_size):
            start, end = shard_bounds(total_tokens, world_size, rank)
            if end > start:
                assert torch.allclose(norm(x[start:end]), full[start:end], atol=1e-14)
    print("[norm] per-token statistics invariant across shards (LN and RMSNorm)")


if __name__ == "__main__":
    test_norm_shard_invariance()
    print("Norm invariance test passed.")
