"""Counter-based deterministic dropout with sequence-parallel alignment.

The mask drawn for any (layer, global-token, hidden-element) position is a pure
function of a fixed seed and a *global* linear index.  A sequence-parallel rank
that only holds a contiguous length shard therefore draws exactly the same mask
values as a single-process run over the whole sequence, including for ragged tail
shards and length-one sequences.  No host RNG stream / ``torch.manual_seed``
ordering is involved, so results are reproducible across process layouts.
"""

from __future__ import annotations

import torch

# uint64 constants folded into signed int64 so torch.tensor construction is safe;
# arithmetic then relies on natural two's-complement int64 wraparound.
_GOLDEN = 0x9E3779B97F4A7C15 - (1 << 64)
_MIX_A = 0xBF58476D1CE4E5B9 - (1 << 64)
_MIX_B = 0x94D049BB133111EB - (1 << 64)
_TWO_POW_64 = float(1 << 64)


def _splitmix64(counter: torch.Tensor, seed: int) -> torch.Tensor:
    """Vectorized SplitMix64 over int64 counters, uniform-ish uint64 output."""
    salt = (seed + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    if salt >= (1 << 63):
        salt -= 1 << 64
    z = counter + torch.tensor(salt, dtype=torch.int64)
    z = (z ^ (z >> 30)) * torch.tensor(_MIX_A, dtype=torch.int64)
    z = (z ^ (z >> 27)) * torch.tensor(_MIX_B, dtype=torch.int64)
    return z ^ (z >> 31)


def global_linear_index(
    local_tokens: int,
    hidden: int,
    token_offset: int,
    batch: int,
    device: torch.device,
) -> torch.Tensor:
    """Global linear element indices for a local shard.

    Layout matches the reference flattening order ``(batch * global_token *
    hidden + element)`` so every element keeps a stable global id regardless of
    how the sequence dimension is cut across ranks.
    """
    if local_tokens == 0:
        return torch.empty(0, dtype=torch.long, device=device)
    local_token_ids = torch.arange(
        token_offset, token_offset + local_tokens, device=device, dtype=torch.long
    )
    global_token_ids = batch * hidden + local_token_ids * hidden
    element_ids = torch.arange(hidden, device=device, dtype=torch.long)
    base = global_token_ids.unsqueeze(1)
    return (base + element_ids.unsqueeze(0)).reshape(-1)


def deterministic_mask(
    shape_numel: int,
    global_index: torch.Tensor,
    dropout_p: float,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build an aligned keep-mask (1/0) from global element indices."""
    if shape_numel == 0:
        return torch.empty(0, dtype=dtype, device=device)
    if not 0.0 <= dropout_p < 1.0:
        raise ValueError(f"dropout_p must be in [0, 1), got {dropout_p}")
    counter = global_index.to(torch.long).view(-1)
    random_u64 = _splitmix64(counter, seed)
    # Map signed int64 back into [0, 1) using the full 64-bit period.
    uniform = (random_u64.to(torch.float64) + _TWO_POW_64 / 2.0) / _TWO_POW_64
    keep = (uniform >= dropout_p).to(torch.float64)
    scale = 1.0 / (1.0 - dropout_p)
    return (keep * scale).to(dtype)


class AlignedDropout(torch.nn.Module):
    """Dropout whose mask is aligned across sequence-parallel shards."""

    def __init__(self, p: float, layer_seed: int):
        super().__init__()
        self.p = float(p)
        self.layer_seed = int(layer_seed)

    def forward(
        self,
        x: torch.Tensor,
        token_offset: int,
        batch: int,
    ) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        local_tokens, hidden = x.shape[0], x.shape[1]
        index = global_linear_index(
            local_tokens, hidden, token_offset, batch, x.device
        )
        mask = deterministic_mask(
            x.numel(), index, self.p, self.layer_seed, x.device, x.dtype
        )
        return x * mask.view_as(x)

    def mask_for(
        self,
        local_tokens: int,
        hidden: int,
        token_offset: int,
        batch: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        index = global_linear_index(
            local_tokens, hidden, token_offset, batch, device
        )
        return deterministic_mask(
            local_tokens * hidden, index, self.p, self.layer_seed, device, dtype
        ).view(local_tokens, hidden)
