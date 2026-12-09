"""Engine-level tests: backward correctness, grad accumulation,
empty-expert batches, token conservation."""

import numpy as np

from moe_ep.comm import LocalComm
from moe_ep.config import Config
from moe_ep.engine import Engine


def small_cfg(**kw):
    base = dict(d_model=8, n_experts=4, d_hidden=12, vocab=6, top_k=2,
                tokens_per_microbatch=32, microbatches=2, steps=1,
                lr=0.0, seed=99, workers=1)
    base.update(kw)
    return Config(**base)


def test_backward_matches_finite_differences():
    cfg = small_cfg(capacity_factor=0.8)  # force some drops too
    eng = Engine(cfg, LocalComm())
    fwd = eng.forward_microbatch(0, 0)
    grads = eng.params.zero_grads()
    eng.backward_microbatch(fwd, grads)
    scale = 1.0 / fwd["kept_count"]

    def loss_of():
        f = eng.forward_microbatch(0, 0)
        return f["ce_sum"] / f["kept_count"]

    eps = 1e-6
    checks = [("Wh", eng.params.Wh, grads["Wh"]),
              ("Wr", eng.params.Wr, grads["Wr"]),
              ("W1", eng.params.experts[0]["W1"],
               grads["experts"][0]["W1"]),
              ("W2", eng.params.experts[1]["W2"],
               grads["experts"][1]["W2"])]
    for name, param, grad in checks:
        g = grad * scale
        idxs = [(0, 0), (1, param.shape[1] - 1), (param.shape[0] - 1, 2)]
        for idx in idxs:
            orig = param[idx]
            param[idx] = orig + eps
            lp = loss_of()
            param[idx] = orig - eps
            lm = loss_of()
            param[idx] = orig
            num = (lp - lm) / (2 * eps)
            assert abs(num - g[idx]) <= 1e-5 * max(1.0, abs(num)), (
                f"{name}{idx}: num={num:.8f} ana={g[idx]:.8f}")


def test_grad_accumulation_conservation():
    # Accumulated grads must equal the sum of per-microbatch grads,
    # scaled by 1/total_kept; loss must be count-conserving.
    cfg = small_cfg(tokens_per_microbatch=32, microbatches=4, steps=1,
                    lr=0.0, capacity_factor=0.8)
    eng = Engine(cfg, LocalComm())
    result = eng.train()
    h = result["history"][0]

    # Independent recomputation, microbatch by microbatch.
    eng2 = Engine(cfg, LocalComm())
    acc = eng2.params.zero_grads()
    ce_sum, kept_total = 0.0, 0
    for mb in range(cfg.microbatches):
        fwd = eng2.forward_microbatch(0, mb)
        eng2.backward_microbatch(fwd, acc)
        ce_sum += fwd["ce_sum"]
        kept_total += fwd["kept_count"]
    assert kept_total == h["kept"]
    assert abs(ce_sum / kept_total - h["loss"]) <= 1e-15
    for k in ("Wr", "br", "Wh", "bh"):
        assert np.array_equal(acc[k] / kept_total,
                              result["last_grads"][k])
    for e in acc["experts"]:
        for k in acc["experts"][e]:
            assert np.array_equal(
                acc["experts"][e][k] / kept_total,
                result["last_grads"]["experts"][e][k])


def test_empty_expert_end_to_end():
    cfg = small_cfg(steps=2, lr=0.05)
    eng = Engine(cfg, LocalComm())
    # Make expert 3 unreachable: huge negative router bias.
    eng.params.Wr[:, 3] = 0.0
    eng.params.br[3] = -1e6
    before = {k: v.copy() for k, v in eng.params.experts[3].items()}
    result = eng.train()
    after = eng.params.experts[3]
    for k in before:
        assert np.array_equal(before[k], after[k]), f"expert3 {k} changed"
        assert np.all(result["last_grads"]["experts"][3][k] == 0.0)
    for h in result["history"]:
        for load in h["loads"]:
            assert load["expert_loads"][3] == 0


def test_token_conservation_with_overflow():
    cfg = small_cfg(capacity_factor=0.5, tokens_per_microbatch=64,
                    microbatches=3, steps=2)
    result = Engine(cfg, LocalComm()).train()
    for h in result["history"]:
        assert h["kept"] + h["dropped"] == cfg.tokens_per_step
        assert len(h["dropped_ids"]) == h["dropped"]
        for load in h["loads"]:
            assert load["kept"] + load["dropped"] == load["total"]
            assert all(l <= load["capacity"] for l in load["expert_loads"])
