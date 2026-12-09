"""Distributed parity: 2/4/8 workers vs the single-machine reference,
and reproducibility across shard orders and repeated runs."""

import numpy as np
import pytest

from moe_ep.compare import compare_runs, max_rel_err
from moe_ep.config import Config
from moe_ep.parallel import run_distributed, run_local


def parity_cfg(**kw):
    base = dict(d_model=16, n_experts=8, d_hidden=24, vocab=8, top_k=2,
                capacity_factor=0.75,  # force capacity overflow + drops
                tokens_per_microbatch=64, microbatches=2, steps=2,
                lr=0.05, seed=2024, workers=1)
    base.update(kw)
    return Config(**base)


@pytest.fixture(scope="module")
def reference():
    return run_local(parity_cfg(), collect_logits=True)


@pytest.mark.parametrize("workers", [2, 4, 8])
def test_distributed_matches_reference(reference, workers, tmp_path):
    cfg = parity_cfg(workers=workers)
    result = run_distributed(cfg, out_dir=str(tmp_path),
                             collect_logits=True)
    report = compare_runs(reference, result, tol=1e-6)
    assert report["ok"], "; ".join(report["errors"][:8])


def test_exact_zero_error(reference, tmp_path):
    # The design targets bit-exact parity; verify the strongest claim.
    cfg = parity_cfg(workers=4)
    result = run_distributed(cfg, out_dir=str(tmp_path),
                             collect_logits=True)
    worst = 0.0
    for k in ("Wr", "br", "Wh", "bh"):
        worst = max(worst, max_rel_err(reference["final_shared"][k],
                                       result["final_shared"][k]))
    for e in reference["final_experts"]:
        for k in ("W1", "b1", "W2", "b2"):
            worst = max(worst, max_rel_err(
                reference["final_experts"][e][k],
                result["final_experts"][e][k]))
    assert worst == 0.0, f"expected bit-exact parity, got {worst:.3e}"


@pytest.mark.parametrize("order", ["strided", "reversed"])
def test_shard_order_reproducible(reference, order, tmp_path):
    cfg = parity_cfg(workers=4, shard_order=order)
    result = run_distributed(cfg, out_dir=str(tmp_path),
                             collect_logits=True)
    # Routing outcomes identical to the contiguous reference.
    for h_ref, h_oth in zip(reference["history"], result["history"]):
        assert h_ref["dropped_ids"] == h_oth["dropped_ids"]
        assert h_ref["loads"] == h_oth["loads"]
        assert h_ref["loss"] == h_oth["loss"]
    # Final params bit-identical.
    for k in ("Wr", "br", "Wh", "bh"):
        assert np.array_equal(reference["final_shared"][k],
                              result["final_shared"][k])
    for e in reference["final_experts"]:
        for k in ("W1", "b1", "W2", "b2"):
            assert np.array_equal(reference["final_experts"][e][k],
                                  result["final_experts"][e][k])


def test_repeated_run_reproducible(tmp_path):
    cfg = parity_cfg(workers=8)
    r1 = run_distributed(cfg, out_dir=str(tmp_path / "a"))
    r2 = run_distributed(cfg, out_dir=str(tmp_path / "b"))
    assert r1["history"] == r2["history"]
    for k in ("Wr", "br", "Wh", "bh"):
        assert np.array_equal(r1["final_shared"][k], r2["final_shared"][k])
    for e in r1["final_experts"]:
        for k in ("W1", "b1", "W2", "b2"):
            assert np.array_equal(r1["final_experts"][e][k],
                                  r2["final_experts"][e][k])
