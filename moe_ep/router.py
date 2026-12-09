"""Deterministic routing: top-k selection + capacity-limited assignment.

The assignment is a pure function of the (canonical-order) router
logits of the *global* microbatch.  It uses only float comparisons and
stable integer sorts, so every rank computes the identical result
regardless of worker count or token->shard layout.

Tie-breaking is fully deterministic: candidates are ordered by
(expert id, -gate probability, token id, slot).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass
class Assignment:
    """Result of routing one microbatch (canonical token order)."""

    n_tokens: int
    top_k: int
    capacity: int
    # Per expert: arrays of (token_pos, slot, prob), tokens sorted asc.
    expert_tokens: list[NDArray]
    expert_slots: list[NDArray]
    expert_probs: list[NDArray]
    kept_mask: NDArray
    slot_bound: NDArray
    expert_gates: list[NDArray] = field(default_factory=list)

    @property
    def kept_count(self) -> int:
        return int(self.kept_mask.sum())

    @property
    def dropped_count(self) -> int:
        return int(self.n_tokens - self.kept_count)

    @property
    def dropped_positions(self) -> NDArray:
        return np.nonzero(~self.kept_mask)[0]

    def load_stats(self) -> dict:
        return {
            "capacity": int(self.capacity),
            "expert_loads": [int(len(t)) for t in self.expert_tokens],
            "kept": self.kept_count,
            "dropped": self.dropped_count,
            "total": int(self.n_tokens),
            "dropped_positions": self.dropped_positions.tolist(),
        }


def topk_experts(probs: NDArray, k: int) -> tuple[NDArray, NDArray]:
    """Top-k experts per token by (-prob, expert id).

    probs: (n_tokens, n_experts) float64.
    Returns (experts (n,k) int64, probs (n,k) float64), each row sorted
    by descending prob with expert-id tie-break.
    """
    n, e = probs.shape
    # Stable argsort of -probs: ties broken by ascending expert id.
    order = np.argsort(-probs, axis=1, kind="stable")
    top_e = order[:, :k].astype(np.int64)
    top_p = np.take_along_axis(probs, top_e, axis=1)
    return top_e, top_p


def assign(probs: NDArray, k: int, capacity: int) -> Assignment:
    """Capacity-limited binding of token slots to experts."""
    n, e_count = probs.shape
    top_e, top_p = topk_experts(probs, k)

    cand_e = top_e.ravel()
    cand_p = top_p.ravel()
    cand_t = np.repeat(np.arange(n, dtype=np.int64), k)
    cand_s = np.tile(np.arange(k, dtype=np.int64), n)
    order = np.lexsort((cand_s, cand_t, -cand_p, cand_e))

    expert_tokens: list[list[int]] = [[] for _ in range(e_count)]
    expert_slots_l: list[list[int]] = [[] for _ in range(e_count)]
    expert_probs_l: list[list[float]] = [[] for _ in range(e_count)]
    slot_bound = np.zeros((n, k), dtype=bool)
    loads = np.zeros(e_count, dtype=np.int64)
    for idx in order:
        e = int(cand_e[idx])
        if loads[e] >= capacity:
            continue  # capacity overflow -> candidate dropped
        t = int(cand_t[idx])
        s = int(cand_s[idx])
        loads[e] += 1
        slot_bound[t, s] = True
        expert_tokens[e].append(t)
        expert_slots_l[e].append(s)
        expert_probs_l[e].append(float(cand_p[idx]))

    # Canonical per-expert order: sort by token id so downstream GEMM
    # shapes and reduction orders are sharding-independent.
    for e in range(e_count):
        if len(expert_tokens[e]) > 1:
            srt = np.argsort(np.asarray(expert_tokens[e]), kind="stable")
            expert_tokens[e] = [expert_tokens[e][i] for i in srt]
            expert_slots_l[e] = [expert_slots_l[e][i] for i in srt]
            expert_probs_l[e] = [expert_probs_l[e][i] for i in srt]

    kept_mask = slot_bound.any(axis=1)
    out = Assignment(
        n_tokens=n, top_k=k, capacity=capacity,
        expert_tokens=[np.asarray(t, dtype=np.int64) for t in expert_tokens],
        expert_slots=[np.asarray(s, dtype=np.int64) for s in expert_slots_l],
        expert_probs=[np.asarray(p, dtype=np.float64) for p in expert_probs_l],
        kept_mask=kept_mask, slot_bound=slot_bound,
    )
    _bind_gates(out, probs)
    return out


def _bind_gates(a: Assignment, probs: NDArray) -> None:
    """Renormalise the probs of each token's *bound* slots to gates."""
    denom = np.zeros(a.n_tokens, dtype=np.float64)
    for e in range(len(a.expert_tokens)):
        np.add.at(denom, a.expert_tokens[e], a.expert_probs[e])
    gates = []
    for e in range(len(a.expert_tokens)):
        t = a.expert_tokens[e]
        gates.append(a.expert_probs[e] / denom[t])
    a.expert_gates = gates
