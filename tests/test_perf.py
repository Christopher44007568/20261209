"""Fast smoke that the fused path is structurally faster than the unfused
stage-wise baseline.  The enforced 1.8x gate with the realistic
N=2048/C=50257/W=4 grid is run by ``scripts/run_checks.sh`` via
``python -m fused_weighted_ce.benchmark --check`` (measured ~2.6x).
"""

from __future__ import annotations

from fused_weighted_ce.benchmark import benchmark_single_process


def test_fused_beats_unfused_on_small_grid():
    report = benchmark_single_process(
        num_rows=256, vocab_size=2048, iters=12, warmup=3, threads=4
    )
    assert report["speedup_total"] > 1.3, report["speedup_total"]
    assert report["fused"]["total"] < report["unfused"]["total"]
