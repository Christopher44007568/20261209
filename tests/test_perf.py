"""GPU acceptance: steady-state throughput and peak memory vs FP32."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="perf acceptance requires CUDA",
)


def test_throughput_and_memory_vs_fp32():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
    import bench

    device = "cuda"
    x, y = bench.make_data(20, 64, 128, 512, 8192, device)
    results = {}
    for name in ("fp32", "amp"):
        model = bench.make_model(8192, 512, 2048, 8, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        fn = (bench.run_fp32_baseline if name == "fp32" else
              lambda m, o, xx, yy: bench.run_mptrainer(m, o, xx, yy, 4))
        results[name] = bench.measure(fn, model, optimizer, x, y, 4, 16)
        del model, optimizer
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    (t32, m32), (tamp, mamp) = results["fp32"], results["amp"]
    assert tamp >= 1.3 * t32, f"speedup {tamp / t32:.2f}x < 1.3x"
    assert mamp <= 0.8 * m32, f"peak memory {mamp / m32:.2f}x > 0.8x"
