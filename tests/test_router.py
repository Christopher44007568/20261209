"""Unit tests for deterministic routing and capacity handling."""

import numpy as np
import pytest

from moe_ep.router import assign, topk_experts


def rng_probs(seed, n, e):
    gen = np.random.Generator(np.random.PCG64(seed))
    logits = gen.standard_normal((n, e))
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


def test_topk_tie_break_deterministic():
    # Exact ties must resolve to ascending expert id.
    probs = np.array([[0.5, 0.5, 0.5, 0.5],
                      [0.1, 0.4, 0.4, 0.1]])
    top_e, top_p = topk_experts(probs, 2)
    assert top_e[0].tolist() == [0, 1]
    assert top_e[1].tolist() == [1, 2]
    assert np.allclose(top_p[1], [0.4, 0.4])


def test_capacity_overflow_exact():
    # Force every token to prefer expert 0 -> overflow beyond capacity.
    n, e, k, cap = 16, 4, 2, 3
    probs = np.full((n, e), 0.01)
    probs[:, 0] = 0.9
    probs[:, 1] = 0.06
    probs /= probs.sum(axis=1, keepdims=True)
    a = assign(probs, k, cap)
    assert len(a.expert_tokens[0]) == cap
    # The first `cap` tokens (highest prob ties -> token id order) win.
    assert a.expert_tokens[0].tolist() == [0, 1, 2]
    # Tokens 0..2 fall back to their second choice; tokens 3..15 keep
    # their second choice too (expert 1 has capacity 3 as well).
    assert len(a.expert_tokens[1]) == cap
    assert a.kept_count + a.dropped_count == n
    stats = a.load_stats()
    assert stats["expert_loads"][0] == cap
    assert stats["kept"] + stats["dropped"] == n


def test_dropped_token_ids_exact():
    # Only expert 0 reachable, capacity 2 -> exactly tokens kept: 2.
    n, e = 8, 3
    probs = np.zeros((n, e)) + 1e-9
    probs[:, 0] = 1.0
    a = assign(probs, 1, 2)
    assert a.kept_count == 2
    assert a.dropped_positions.tolist() == [2, 3, 4, 5, 6, 7]
    assert a.load_stats()["dropped_positions"] == [2, 3, 4, 5, 6, 7]


def test_empty_expert_batch():
    probs = rng_probs(0, 32, 8)
    probs[:, 7] = 0.0  # expert 7 never selected
    probs[:, 6] = 0.0
    a = assign(probs, 2, 64)
    assert len(a.expert_tokens[7]) == 0
    assert len(a.expert_tokens[6]) == 0
    assert a.load_stats()["expert_loads"][7] == 0
    # Gates of bound slots renormalise to 1 per kept token.
    denom = np.zeros(32)
    for e in range(8):
        np.add.at(denom, a.expert_tokens[e], a.expert_gates[e])
    assert np.allclose(denom[a.kept_mask], 1.0)


def test_assignment_input_order_independent():
    # Permuting token order (and permuting probs accordingly) must yield
    # the same binding for each token.
    probs = rng_probs(7, 64, 8)
    perm = np.random.Generator(np.random.PCG64(1)).permutation(64)
    a = assign(probs, 2, 20)
    b = assign(probs[perm], 2, 20)
    bound_a = {t: [] for t in range(64)}
    for e in range(8):
        for t, g in zip(a.expert_tokens[e], a.expert_gates[e]):
            bound_a[int(t)].append((e, g))
    ok = True
    for e in range(8):
        for t, g in zip(b.expert_tokens[e], b.expert_gates[e]):
            orig = int(perm[t])
            matches = [gg for (ee, gg) in bound_a[orig] if ee == e]
            ok &= len(matches) == 1 and matches[0] == g
    assert ok
