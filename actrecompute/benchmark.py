"""Reproducible equivalence, memory and runtime benchmark."""

from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass
from typing import Any, Optional

from .config import ModelConfig, TrainConfig
from .trainer import RecomputeTrainer
from .planning import SELECTIVE, SAVE_ALL, UNIFORM

MEMORY_REDUCTION_TARGET = 0.30
TIME_RATIO_LIMIT = 1.40


@dataclass
class ModeReport:
    mode: str
    options: dict[str, Any]
    steps: int
    warmup: int
    total_seconds: float
    median_step_seconds: float
    cpu_seconds: float
    peak_total_bytes: int
    peak_dynamic_bytes: int
    losses: list[float]
    parameter_digest: str
    counters: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parameter_digest(trainer: RecomputeTrainer) -> str:
    total = 0.0
    for layer in trainer.model.layers:
        for row in layer.weight:
            for value in row:
                total += value
        for value in layer.bias:
            total += value
    return f"{total:.12g}"


def run_mode(
    model_config: ModelConfig,
    mode: str,
    *,
    warmup: int = 2,
    steps: int = 5,
    learning_rate: float = 1.0e-3,
    window: int = 4,
    save_budget: int = 4,
) -> ModeReport:
    options: dict[str, Any] = {}
    if mode == UNIFORM:
        options["window"] = window
    elif mode == SELECTIVE:
        options["save_budget"] = save_budget
    config = TrainConfig(
        model=model_config,
        mode=mode,
        learning_rate=learning_rate,
        window=window,
        save_budget=save_budget,
    )
    trainer = RecomputeTrainer(config)
    if warmup > 0:
        trainer.run(warmup)

    step_times: list[float] = []
    cpu_times: list[float] = []
    results = []
    peak_total = 0
    peak_dynamic = 0
    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    for _ in range(steps):
        step_wall_start = time.perf_counter()
        step_cpu_start = time.process_time()
        result = trainer.train_step()
        step_times.append(time.perf_counter() - step_wall_start)
        cpu_times.append(time.process_time() - step_cpu_start)
        results.append(result)
        peak_total = max(peak_total, result.memory["peak_total_bytes"])
        peak_dynamic = max(peak_dynamic, result.memory["peak_dynamic_bytes"])
    wall_total = time.perf_counter() - wall_start
    cpu_total = time.process_time() - cpu_start

    return ModeReport(
        mode=mode,
        options=options,
        steps=steps,
        warmup=warmup,
        total_seconds=wall_total,
        median_step_seconds=statistics.median(step_times),
        cpu_seconds=cpu_total,
        peak_total_bytes=peak_total,
        peak_dynamic_bytes=peak_dynamic,
        losses=[result.loss for result in results],
        parameter_digest=_parameter_digest(trainer),
        counters=trainer.totals,
    )


def _run_interleaved_round(
    model_config: ModelConfig,
    repeat: int,
    *,
    warmup: int,
    steps: int,
    window: int,
    save_budget: int,
) -> dict[str, Any]:
    specs = [
        ("save_all", SAVE_ALL, {}),
        ("uniform", UNIFORM, {"window": window}),
        ("selective", SELECTIVE, {"save_budget": save_budget}),
    ]
    trainers: dict[str, RecomputeTrainer] = {}
    samples: dict[str, dict[str, Any]] = {}
    for name, mode, options in specs:
        config = TrainConfig(
            model=model_config,
            mode=mode,
            learning_rate=1.0e-3,
            window=window,
            save_budget=save_budget,
        )
        trainer = RecomputeTrainer(config)
        if warmup:
            trainer.run(warmup)
        trainers[name] = trainer
        samples[name] = {
            "options": options,
            "wall_times": [],
            "cpu_times": [],
            "results": [],
            "peak_total": 0,
            "peak_dynamic": 0,
        }

    for step in range(steps):
        order = [name for name, _, _ in specs]
        if step % 2 == 1:
            order.reverse()
        for name in order:
            trainer = trainers[name]
            sample = samples[name]
            wall_start = time.perf_counter()
            cpu_start = time.process_time()
            result = trainer.train_step()
            sample["wall_times"].append(time.perf_counter() - wall_start)
            sample["cpu_times"].append(time.process_time() - cpu_start)
            sample["results"].append(result)
            sample["peak_total"] = max(
                sample["peak_total"], result.memory["peak_total_bytes"]
            )
            sample["peak_dynamic"] = max(
                sample["peak_dynamic"], result.memory["peak_dynamic_bytes"]
            )

    modes: dict[str, ModeReport] = {}
    for name, mode, _ in specs:
        sample = samples[name]
        wall_times = sample["wall_times"]
        cpu_times = sample["cpu_times"]
        modes[name] = ModeReport(
            mode=mode,
            options=sample["options"],
            steps=steps,
            warmup=warmup,
            total_seconds=sum(wall_times),
            median_step_seconds=statistics.median(wall_times),
            cpu_seconds=sum(cpu_times),
            peak_total_bytes=sample["peak_total"],
            peak_dynamic_bytes=sample["peak_dynamic"],
            losses=[result.loss for result in sample["results"]],
            parameter_digest=_parameter_digest(trainers[name]),
            counters=trainers[name].totals,
        )

    baseline = modes["save_all"]
    round_report: dict[str, Any] = {
        "repeat": repeat,
        "measurement": "interleaved-paired-steps",
        "modes": {name: report.as_dict() for name, report in modes.items()},
        "comparisons": {},
    }
    for name in ("uniform", "selective"):
        report = modes[name]
        round_report["comparisons"][name] = {
            "memory_reduction_total": 1.0 - report.peak_total_bytes / baseline.peak_total_bytes,
            "memory_reduction_dynamic": 1.0 - report.peak_dynamic_bytes / baseline.peak_dynamic_bytes,
            "wall_time_ratio_total": report.total_seconds / baseline.total_seconds,
            "median_step_time_ratio": report.median_step_seconds / baseline.median_step_seconds,
            "cpu_time_ratio": report.cpu_seconds / baseline.cpu_seconds,
            "losses_exact": report.losses == baseline.losses,
            "parameter_digest_match": report.parameter_digest == baseline.parameter_digest,
        }
    return round_report


def run_comparison(
    model_config: Optional[ModelConfig] = None,
    *,
    warmup: int = 2,
    steps: int = 5,
    repeats: int = 1,
    window: int = 4,
    save_budget: int = 4,
) -> dict[str, Any]:
    model_config = model_config or ModelConfig()
    rounds = []
    for repeat in range(max(1, repeats)):
        rounds.append(
            _run_interleaved_round(
                model_config,
                repeat,
                warmup=warmup,
                steps=steps,
                window=window,
                save_budget=save_budget,
            )
        )

    aggregate = _aggregate_rounds(rounds)
    checks = evaluate_report(aggregate)
    return {
        "tool": "actrecompute",
        "thresholds": {
            "memory_reduction_min": MEMORY_REDUCTION_TARGET,
            "time_ratio_max": TIME_RATIO_LIMIT,
        },
        "model_config": model_config.as_dict(),
        "warmup": warmup,
        "steps": steps,
        "repeats": repeats,
        "rounds": rounds,
        "aggregate": aggregate,
        "checks": checks,
        "passed": bool(checks["passed"]),
    }


def _aggregate_rounds(rounds: list[dict[str, Any]]) -> dict[str, Any]:
    names = ("uniform", "selective")
    aggregated: dict[str, Any] = {}
    for name in names:
        memory_values = [r["comparisons"][name]["memory_reduction_total"] for r in rounds]
        time_values = [r["comparisons"][name]["wall_time_ratio_total"] for r in rounds]
        median_time_values = [r["comparisons"][name]["median_step_time_ratio"] for r in rounds]
        cpu_values = [r["comparisons"][name]["cpu_time_ratio"] for r in rounds]
        exact = all(r["comparisons"][name]["losses_exact"] for r in rounds)
        digest = all(r["comparisons"][name]["parameter_digest_match"] for r in rounds)
        aggregated[name] = {
            "memory_reduction_total_min": min(memory_values),
            "memory_reduction_total_median": statistics.median(memory_values),
            "wall_time_ratio_max": max(time_values),
            "wall_time_ratio_median": statistics.median(time_values),
            "median_step_time_ratio_max": max(median_time_values),
            "median_step_time_ratio_median": statistics.median(median_time_values),
            "cpu_time_ratio_median": statistics.median(cpu_values),
            "losses_exact": exact,
            "parameter_digest_match": digest,
        }
    return aggregated


def evaluate_report(report: dict[str, Any]) -> dict[str, Any]:
    aggregate = report.get("aggregate", report)
    strategy_checks = {}
    any_memory = False
    any_time = False
    any_exact = False
    for name, values in aggregate.items():
        if name not in ("uniform", "selective"):
            continue
        memory_ok = values["memory_reduction_total_min"] >= MEMORY_REDUCTION_TARGET
        time_ok = values["wall_time_ratio_median"] <= TIME_RATIO_LIMIT
        exact_ok = bool(values["losses_exact"] and values["parameter_digest_match"])
        strategy_checks[name] = {
            "memory_ok": memory_ok,
            "time_ok": time_ok,
            "exact_ok": exact_ok,
            "passed": memory_ok and time_ok and exact_ok,
        }
        any_memory |= memory_ok
        any_time |= time_ok
        any_exact |= exact_ok
    passed = any(check["passed"] for check in strategy_checks.values())
    return {
        "strategy_checks": strategy_checks,
        "memory_target_met": any_memory,
        "time_target_met": any_time,
        "numerical_equivalence_met": any_exact,
        "passed": passed,
    }
