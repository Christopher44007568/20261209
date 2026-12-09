"""Comparison helpers: relative error reports between two runs."""

from __future__ import annotations

import numpy as np


def max_rel_err(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return float("inf")
    if a.size == 0:
        return 0.0
    denom = np.maximum(np.abs(a), 1e-30)
    return float(np.max(np.abs(a - b) / denom))


def compare_runs(ref: dict, other: dict, tol: float = 1e-6) -> dict:
    """Compare a distributed run against the single-machine reference."""
    report = {"ok": True, "errors": []}

    def check(name: str, err: float) -> None:
        if not err <= tol:
            report["ok"] = False
            report["errors"].append(f"{name}: rel err {err:.3e} > {tol:g}")

    # exact integer/statistics equality
    for h_ref, h_oth in zip(ref["history"], other["history"]):
        s = h_ref["step"]
        for key in ("kept", "dropped", "dropped_ids", "loads"):
            if h_ref[key] != h_oth[key]:
                report["ok"] = False
                report["errors"].append(
                    f"step {s}: {key} mismatch "
                    f"({h_ref[key]!r} != {h_oth[key]!r})")
        check(f"step {s} loss", max_rel_err(
            np.asarray([h_ref["loss"]]), np.asarray([h_oth["loss"]])))

    # kept-token logits
    for e_ref, e_oth in zip(ref["kept_logits"], other["kept_logits"]):
        ids_r = e_ref.get("ids", e_ref.get("pos"))
        ids_o = e_oth.get("ids", e_oth.get("pos"))
        if not np.array_equal(ids_r, ids_o):
            report["ok"] = False
            report["errors"].append("kept token ids mismatch")
            continue
        check("kept logits", max_rel_err(e_ref["logits"], e_oth["logits"]))

    # parameter gradients of the final step
    for k in ("Wr", "br", "Wh", "bh"):
        check(f"grad {k}", max_rel_err(ref["last_grads"]["shared"][k],
                                       other["last_grads"]["shared"][k]))
    for e in ref["last_grads"]["experts"]:
        for k in ("W1", "b1", "W2", "b2"):
            check(f"grad expert{e}.{k}",
                  max_rel_err(ref["last_grads"]["experts"][e][k],
                              other["last_grads"]["experts"][e][k]))

    # final parameters
    for k in ("Wr", "br", "Wh", "bh"):
        check(f"param {k}", max_rel_err(ref["final_shared"][k],
                                        other["final_shared"][k]))
    for e in ref["final_experts"]:
        for k in ("W1", "b1", "W2", "b2"):
            check(f"param expert{e}.{k}",
                  max_rel_err(ref["final_experts"][e][k],
                              other["final_experts"][e][k]))
    return report
