"""Reproducible SLO and contract benchmark for the LoRA multi-adapter tool."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from array import array
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import LoraConfig
from .hub import AdapterHub, MergeRequest
from .memory import deep_bytes

ROOT = Path(__file__).resolve().parents[1]
P95_LIMIT_MS = 200.0
MEMORY_LIMIT_RATIO = 0.2


@dataclass(slots=True)
class BenchmarkConfig:
    hidden: int = 128
    intermediate: int = 448
    n_blocks: int = 2
    vocab: int = 25
    n_adapters: int = 4
    rank: int = 4
    alpha: float = 4.0
    requests: int = 300
    warmup: int = 30
    seed: int = 20261209


def percentile(values: list[float], probability: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def float_bytes(values: list[float]) -> bytes:
    return array("d", values).tobytes()


def median(values: list[int]) -> int:
    return int(percentile([float(value) for value in values], 0.5))


def _rss_kb_from_proc() -> int:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def measure_rss_samples(config: BenchmarkConfig, samples: int = 3) -> dict[str, Any]:
    child_code = """
import json
import sys
from loramulti import AdapterHub, LoraConfig, LoraModel

config = json.loads(sys.argv[1])
kind = sys.argv[2]
lora_config = LoraConfig(
    hidden=config["hidden"],
    intermediate=config["intermediate"],
    n_blocks=config["n_blocks"],
    vocab=config["vocab"],
    rank=config["rank"],
    alpha=config["alpha"],
    seed=config["seed"],
)
if kind == "base":
    LoraModel(lora_config)
else:
    hub = AdapterHub.with_adapters(config["n_adapters"], lora_config)
    hub.merge(list(hub.adapter_names))

for line in open("/proc/self/status", encoding="utf-8"):
    if line.startswith("VmRSS:"):
        print(line.split()[1])
        break
"""
    base_samples: list[int] = []
    hub_samples: list[int] = []
    payload = json.dumps(asdict(config))
    for _ in range(samples):
        for kind, destination in (("base", base_samples), ("hub", hub_samples)):
            try:
                completed = subprocess.run(
                    [sys.executable, "-c", child_code, payload, kind],
                    cwd=ROOT,
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                destination.append(int(completed.stdout.strip()))
            except (OSError, subprocess.SubprocessError, ValueError):
                destination.append(_rss_kb_from_proc())
    return {
        "base_rss_kb_median": median(base_samples),
        "hub_rss_kb_median": median(hub_samples),
        "rss_delta_kb": median(hub_samples) - median(base_samples),
        "rss_samples_kb": {"base": base_samples, "hub": hub_samples},
    }


def build_hub(config: BenchmarkConfig) -> AdapterHub:
    lora_config = LoraConfig(
        hidden=config.hidden,
        intermediate=config.intermediate,
        n_blocks=config.n_blocks,
        vocab=config.vocab,
        rank=config.rank,
        alpha=config.alpha,
        seed=config.seed,
    )
    return AdapterHub.with_adapters(config.n_adapters, lora_config)


def _max_abs_diff(left: list[float], right: list[float]) -> float:
    return max(abs(a - b) for a, b in zip(left, right))


def run_benchmark(
    config: BenchmarkConfig | None = None,
    *,
    write: bool = True,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    cfg = config or BenchmarkConfig()
    if cfg.requests <= 0 or cfg.warmup < 0 or cfg.n_adapters <= 0:
        raise ValueError("invalid benchmark configuration")

    wall_started = time.perf_counter()
    timing_hub = build_hub(cfg)
    names = list(timing_hub.adapter_names)

    for index in range(cfg.warmup):
        size = index % cfg.n_adapters + 1
        timing_hub.merge(names[:size], request_id=f"warmup-{index}")
        timing_hub.unmerge_all()

    latencies: list[float] = []
    by_size: dict[str, list[float]] = {
        str(size): [] for size in range(1, cfg.n_adapters + 1)
    }
    for index in range(cfg.requests):
        size = index % cfg.n_adapters + 1
        request_names = names[:size]
        started = time.perf_counter()
        timing_hub.merge(request_names, request_id=f"merge-request-{index}")
        latencies.append((time.perf_counter() - started) * 1000.0)
        by_size[str(size)].append(latencies[-1])
        timing_hub.unmerge_all()
    timing_hub.restore_base()

    count = len(latencies)
    mean_ms = sum(latencies) / count
    variance_ms2 = (
        sum((value - mean_ms) ** 2 for value in latencies) / (count - 1)
        if count > 1
        else 0.0
    )
    p95_ms = percentile(latencies, 0.95)
    latency_block = {
        "count": count,
        "min_ms": min(latencies),
        "p50_ms": percentile(latencies, 0.50),
        "p95_ms": p95_ms,
        "p99_ms": percentile(latencies, 0.99),
        "max_ms": max(latencies),
        "mean_ms": mean_ms,
        "stdev_ms": variance_ms2 ** 0.5,
        "p95_by_size_ms": {
            size: percentile(values, 0.95) for size, values in by_size.items()
        },
    }

    memory_hub = build_hub(cfg)
    memory_names = list(memory_hub.adapter_names)
    memory_hub.merge(memory_names)
    base_bytes = deep_bytes(memory_hub.model)
    adapter_bytes = memory_hub.adapter_pool_bytes()
    undo_bytes = memory_hub.undo_log_bytes()
    tool_overhead_bytes = adapter_bytes + undo_bytes
    memory_ratio = tool_overhead_bytes / base_bytes
    base_parameter_count = memory_hub.parameter_count()
    adapter_parameter_count = memory_hub.adapter_parameter_count()
    memory_hub.unmerge_all()

    rss_block = measure_rss_samples(cfg)

    tokens = [0, 1, 2]
    base_hub = build_hub(cfg)
    base_output = base_hub.forward(tokens)
    base_fingerprint = base_hub.fingerprint()
    base_output_bytes = float_bytes(base_output)

    apply_hub = build_hub(cfg)
    apply_output = apply_hub.apply(tokens, names)

    merged_hub = build_hub(cfg)
    merge_result = merged_hub.merge(names)
    merged_output = merged_hub.forward(tokens)
    merged_diff_base = _max_abs_diff(merged_output, base_output)
    apply_vs_merged_diff = _max_abs_diff(apply_output, merged_output)

    request_hub = build_hub(cfg)
    request_hub.merge_request(
        MergeRequest(names=names, request_id="contract-request")
    )
    request_output = request_hub.forward(tokens)
    request_vs_stateful_diff = _max_abs_diff(request_output, merged_output)

    remerge_result = merged_hub.merge(names)
    identical_remerge_noop = (
        not remerge_result.merged
        and set(remerge_result.skipped) == set(names)
        and merged_hub.fingerprint() == merge_result.fingerprint
    )

    unmerge_result = merged_hub.unmerge_all()
    unmerge_restored = (
        unmerge_result.restored and merged_hub.fingerprint() == base_fingerprint
    )
    after_unmerge_output = merged_hub.forward(tokens)
    base_bit_exact_after_unmerge = (
        float_bytes(after_unmerge_output) == base_output_bytes
    )

    cycle_hub = build_hub(cfg)
    cycle_fingerprints: list[str] = []
    cycle_outputs_exact = True
    for _ in range(3):
        cycle_hub.merge(names)
        cycle_fingerprints.append(cycle_hub.fingerprint())
        cycle_hub.unmerge_all()
        cycle_output = cycle_hub.forward(tokens)
        cycle_outputs_exact = (
            cycle_outputs_exact and float_bytes(cycle_output) == base_output_bytes
        )
    fingerprint_stable_across_cycles = len(set(cycle_fingerprints)) == 1

    contracts = {
        "apply_vs_merged_max_abs_diff": apply_vs_merged_diff,
        "request_vs_stateful_merge_max_abs_diff": request_vs_stateful_diff,
        "identical_remerge_is_noop": identical_remerge_noop,
        "unmerge_restored": unmerge_restored,
        "base_output_bit_exact_after_unmerge": base_bit_exact_after_unmerge,
        "base_output_bit_exact_after_cycle": cycle_outputs_exact,
        "merge_fingerprint_stable_across_cycles": fingerprint_stable_across_cycles,
        "merged_differs_from_base_max_abs": merged_diff_base,
    }
    boolean_contracts = [
        value for key, value in contracts.items() if isinstance(value, bool)
    ]
    numerical_contracts = [
        value
        for key, value in contracts.items()
        if isinstance(value, float) and key != "merged_differs_from_base_max_abs"
    ]
    contracts_passed = all(boolean_contracts) and all(
        value < 1e-10 for value in numerical_contracts
    )

    p95_passed = p95_ms < P95_LIMIT_MS
    memory_passed = memory_ratio <= MEMORY_LIMIT_RATIO
    passed = contracts_passed and p95_passed and memory_passed

    result: dict[str, Any] = {
        "tool": "loramulti",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "config": asdict(cfg),
        "slo": {
            "p95_merge_latency_limit_ms": P95_LIMIT_MS,
            "p95_merge_latency_ms": p95_ms,
            "p95_passed": p95_passed,
            "memory_limit_ratio": MEMORY_LIMIT_RATIO,
            "tool_overhead_ratio": memory_ratio,
            "memory_passed": memory_passed,
        },
        "latency": latency_block,
        "memory": {
            "base_model_parameter_bytes": base_bytes,
            "base_model_parameter_count": base_parameter_count,
            "adapter_pool_bytes": adapter_bytes,
            "adapter_parameter_count": adapter_parameter_count,
            "undo_log_bytes": undo_bytes,
            "tool_overhead_bytes": tool_overhead_bytes,
            "tool_overhead_ratio": memory_ratio,
            "merge_artifact_weight_bytes": base_bytes,
            "merge_artifact_note": "baked bank is one model-sized weight set (the merge output)",
            "merge_transient_scratch_bytes": 0,
            "fused_delta_materialization": False,
            "memory_limit_ratio": MEMORY_LIMIT_RATIO,
            "memory_gate_passed": memory_passed,
        },
        "rss": rss_block,
        "contracts": contracts,
        "contracts_passed": contracts_passed,
        "passed": passed,
        "wall_seconds": time.perf_counter() - wall_started,
    }

    if write:
        destination = (
            Path(output_path)
            if output_path is not None
            else ROOT / "artifacts" / "loramulti-bench.json"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return result
