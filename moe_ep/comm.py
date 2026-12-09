"""Communication abstraction.

Only one collective is needed: a variable-length all-gather of rows
(implemented as pad -> all_gather -> trim).  All arithmetic happens
*after* the gather, in canonical token order, identically on every
rank; the collective itself moves bits only, so it cannot introduce
numerical differences.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class LocalComm:
    """Single-process stand-in (world size 1)."""

    rank = 0
    world = 1

    def gather_rows(self, send: NDArray, counts: list[int]) -> NDArray:
        assert counts[0] == send.shape[0]
        return send

    def barrier(self) -> None:
        return None

    def close(self) -> None:
        return None


class GlooComm:
    """torch.distributed (gloo) backend."""

    def __init__(self, init_method: str, rank: int, world: int):
        import torch
        import torch.distributed as dist

        torch.set_num_threads(1)
        dist.init_process_group("gloo", init_method=init_method,
                                rank=rank, world_size=world)
        self._dist = dist
        self._torch = torch
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()

    def gather_rows(self, send: NDArray, counts: list[int]) -> NDArray:
        """All-gather variable-length rows; returns rows from all ranks
        concatenated in rank order."""
        torch, dist = self._torch, self._dist
        send = np.ascontiguousarray(send)
        max_n = max(counts) if counts else 0
        shape = send.shape
        if send.dtype == np.float64:
            dtype = torch.float64
        elif send.dtype == np.int64:
            dtype = torch.int64
        else:
            raise TypeError(f"unsupported dtype {send.dtype}")
        padded = np.zeros((max_n,) + shape[1:], dtype=send.dtype)
        if shape[0]:
            padded[: shape[0]] = send
        t_send = torch.from_numpy(padded).to(dtype)
        recv = [torch.empty_like(t_send) for _ in range(self.world)]
        dist.all_gather(recv, t_send)
        parts = [recv[r][: counts[r]].numpy() for r in range(self.world)]
        return np.concatenate(parts, axis=0) if parts else send[:0]

    def barrier(self) -> None:
        self._dist.barrier()

    def close(self) -> None:
        self._dist.destroy_process_group()
