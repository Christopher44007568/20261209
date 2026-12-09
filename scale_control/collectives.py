"""Collective communication and node-membership simulation.

The scale-control module never trusts a single node's local scale or overflow
flag: every decision is derived from the all-reduced gradient statistics.
This module provides:

* :class:`DeterministicMesh` -- an in-process, world-size-independent
  reference collective used by the acceptance suite and benchmark.  Its sum
  reduction uses ``math.fsum`` (correctly rounded, order independent) and its
  membership barrier implements the fail-closed dropout protocol.
* :class:`TorchCollective` -- a thin ``torch.distributed`` adapter for real
  multi-node runs.  PyTorch is imported lazily so the core package stays
  dependency free.

Dropout semantics (deliberately deterministic): at a scheduled round the
membership barrier finds one or more absent ranks.  All surviving nodes agree
on the failed consensus and the round is aborted *before* any optimizer state
changes; the round is recorded as ``skip_dropout``.  Controller and optimizer
state stay exactly at the last committed snapshot.  The failed node's local
state can therefore never enter the global decision.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence


@dataclass(frozen=True)
class Membership:
    """Result of the per-round membership / stability barrier."""

    round_index: int
    ok: bool
    world_size: int
    live_ranks: tuple[int, ...]
    missing_ranks: tuple[int, ...]
    barrier_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "round": self.round_index,
            "ok": self.ok,
            "world_size": self.world_size,
            "live_ranks": list(self.live_ranks),
            "missing_ranks": list(self.missing_ranks),
            "barrier_count": self.barrier_count,
        }


def _default_victim(round_index: int, world_size: int) -> int:
    # Topology-dependent identity, topology-independent outcome: exactly one
    # node is absent and the round is aborted in every configuration.
    return round_index % world_size


class DeterministicMesh:
    """In-process N-node collective with deterministic semantics."""

    def __init__(
        self,
        world_size: int,
        drop_rounds: Sequence[int] | None = None,
        drop_schedule: Mapping[int, Sequence[int]] | None = None,
        victim_fn: Callable[[int, int], int] | None = None,
    ) -> None:
        if world_size < 1:
            raise ValueError("world_size must be >= 1")
        self.world_size = int(world_size)
        self.drop_rounds = set(drop_rounds or ())
        self.drop_schedule = {int(r): tuple(v) for r, v in (drop_schedule or {}).items()}
        self.victim_fn = victim_fn or _default_victim
        self.barrier_count = 0
        self.reduce_count = 0
        self._persistent_dead: set[int] = set()

    def kill(self, rank: int) -> None:
        """Mark a rank permanently dead (persistent dropout test helper)."""
        if not 0 <= rank < self.world_size:
            raise ValueError(f"rank {rank} out of range for world_size={self.world_size}")
        self._persistent_dead.add(rank)

    def revive(self, rank: int) -> None:
        self._persistent_dead.discard(rank)

    def absent_ranks(self, round_index: int) -> tuple[int, ...]:
        absent = set(self._persistent_dead)
        if round_index in self.drop_schedule:
            absent.update(self.drop_schedule[round_index])
        elif round_index in self.drop_rounds:
            victim = self.victim_fn(round_index, self.world_size)
            absent.add(victim)
        return tuple(sorted(r for r in absent if 0 <= r < self.world_size))

    def barrier(self, round_index: int) -> Membership:
        """One stability synchronization per round (the allowed extra sync)."""
        self.barrier_count += 1
        missing = self.absent_ranks(round_index)
        live = tuple(r for r in range(self.world_size) if r not in missing)
        return Membership(
            round_index=round_index,
            ok=not missing,
            world_size=self.world_size,
            live_ranks=live,
            missing_ranks=missing,
            barrier_count=self.barrier_count,
        )

    def allreduce_sum_vector(self, rank_vectors: Sequence[Sequence[float]]) -> list[float]:
        """Canonical component-wise sum over rank payloads.

        Uses ``math.fsum`` per coordinate so the result is the correctly
        rounded sum of the submitted rank values and is insensitive to merge
        grouping.  For disjoint coordinate shards this is bit-exact
        reconstruction of the canonical global vector.
        """
        if len(rank_vectors) != self.world_size:
            raise ValueError(
                f"expected {self.world_size} rank vectors, got {len(rank_vectors)}",
            )
        self.reduce_count += 1
        length = len(rank_vectors[0])
        if any(len(v) != length for v in rank_vectors):
            raise ValueError("all rank vectors must have the same length")
        return [math.fsum(rank_vectors[r][i] for r in range(self.world_size))
                for i in range(length)]

    def allreduce_max_scalar(self, rank_values: Sequence[float]) -> float:
        self.reduce_count += 1
        if len(rank_values) != self.world_size:
            raise ValueError("one scalar per rank required")
        return max(rank_values)

    def allreduce_any(self, rank_flags: Sequence[bool]) -> bool:
        self.reduce_count += 1
        if len(rank_flags) != self.world_size:
            raise ValueError("one flag per rank required")
        return any(bool(flag) for flag in rank_flags)


class TorchCollective:
    """Real ``torch.distributed`` adapter; imported only when constructed."""

    def __init__(self, rank: int, world_size: int, device: str = "cpu") -> None:
        try:
            import torch  # noqa: F401
            import torch.distributed as dist
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "TorchCollective requires PyTorch; use DeterministicMesh for "
                "the dependency-free reference simulation.",
            ) from exc
        self.torch = torch
        self.dist = dist
        self.rank = rank
        self.world_size = world_size
        self.device = device
        if not dist.is_initialized():
            raise RuntimeError("torch.distributed is not initialized")

    def barrier(self) -> None:
        self.dist.barrier()

    def allreduce_sum_vector(self, values: list[float]) -> list[float]:
        tensor = self.torch.tensor(values, dtype=self.torch.float64, device=self.device)
        self.dist.all_reduce(tensor, op=self.dist.ReduceOp.SUM)
        return tensor.tolist()

    def allreduce_max_scalar(self, value: float) -> float:
        tensor = self.torch.tensor([value], dtype=self.torch.float64)
        self.dist.all_reduce(tensor, op=self.dist.ReduceOp.MAX)
        return float(tensor.item())
