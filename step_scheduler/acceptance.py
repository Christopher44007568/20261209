"""Executable acceptance checks for the scheduler contract."""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .accumulation import AccumulationRule
from .checkpoint import load_training_checkpoint, read_training_checkpoint, save_training_checkpoint
from .distributed import InlineWorkerPool, ThreadWorkerPool, run_windowed_training
from .events import ListEventSink, ScheduleEvent, StepEvent
from .optimizer import SGDWeightDecay
from .schedule import ScheduleConfig
from .scheduler import CancellationToken, MicroBatchResult, StepScheduler, TrainingCancelled
from .vectors import relative_l2_error, scaled
from .workload import (
    compute_gradient_sum,
    dynamic_sizes,
    initial_parameters,
    make_specs_from_sizes,
)

REL_TOLERANCE = 1e-6
OVERHEAD_RATIO_LIMIT = 0.05
RECOVERY_LIMIT_SECONDS = 0.5


@dataclass
class EquivalenceCaseResult:
    name: str
    rule: str
    limit: int
    batch_count: int
    expected_updates: int
    update_counts: Dict[str, int]
    decay_points: Dict[str, List[List[Any]]]
    max_relative_error: float
    exact_match: bool
    decay_count_matches: bool
    passed: bool
    failures: List[str] = field(default_factory=list)


@dataclass
class AcceptanceReport:
    passed: bool
    case_count: int
    equivalence_cases: List[Dict[str, Any]]
    recovery: Dict[str, Any]
    memory: Dict[str, Any]
    performance: Dict[str, Any]
    failures: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _event_signature(events: Sequence[object]) -> List[List[Any]]:
    signature: List[List[Any]] = []
    for event in events:
        if isinstance(event, ScheduleEvent):
            signature.append(
                ["schedule", event.kind, event.update_number, event.milestone,
                 event.old_value, event.new_value, event.trigger_count]
            )
        elif isinstance(event, StepEvent):
            signature.append(
                ["step", event.update_number, event.lr, event.weight_decay,
                 event.microbatches, event.samples, event.tail]
            )
    return signature


def _decay_points(events: Sequence[object]) -> List[List[Any]]:
    return [
        [event.kind, event.update_number, event.milestone, event.new_value]
        for event in events
        if isinstance(event, ScheduleEvent)
    ]


def run_equivalence_case(
    name: str,
    sizes: Sequence[int],
    rule: AccumulationRule,
    config: ScheduleConfig,
    *,
    dim: int = 8,
    seed: int = 20261209,
    thread_pools: Optional[Dict[int, ThreadWorkerPool]] = None,
) -> EquivalenceCaseResult:
    specs = make_specs_from_sizes(sizes, dim=dim, seed=seed)
    initial = initial_parameters(dim, seed=seed + 1)
    expected_updates = len(rule.plan_windows(specs))

    reference = run_windowed_training(
        specs, config, rule, initial, InlineWorkerPool(1)
    )
    topology_runs = {"reference-w1": reference}
    owned_pools: Dict[int, ThreadWorkerPool] = {}
    pools = thread_pools or {}
    try:
        for worker_count in (2, 4, 8):
            pool = pools.get(worker_count)
            if pool is None:
                pool = ThreadWorkerPool(worker_count)
                owned_pools[worker_count] = pool
            topology_runs[f"workers-w{worker_count}"] = run_windowed_training(
                specs, config, rule, initial, pool
            )
    finally:
        for pool in owned_pools.values():
            pool.close()

    failures: List[str] = []
    update_counts: Dict[str, int] = {}
    decay_points: Dict[str, List[List[Any]]] = {}
    max_error = 0.0
    exact_match = True

    reference_updates = reference.scheduler.completed_updates
    reference_decay = _decay_points(reference.events)
    update_counts["reference-w1"] = reference_updates
    decay_points["reference-w1"] = reference_decay

    if reference_updates != expected_updates:
        failures.append(
            f"reference updates {reference_updates} != planned windows {expected_updates}"
        )

    expected_lr_milestones = [m for m in config.lr_milestones if m <= expected_updates]
    expected_wd_milestones = [m for m in config.wd_milestones if m <= expected_updates]
    actual_lr_milestones = [
        event.milestone for event in reference.events
        if isinstance(event, ScheduleEvent) and event.kind == "lr_decay"
    ]
    actual_wd_milestones = [
        event.milestone for event in reference.events
        if isinstance(event, ScheduleEvent) and event.kind == "wd_decay"
    ]
    decay_count_matches = (
        actual_lr_milestones == expected_lr_milestones
        and actual_wd_milestones == expected_wd_milestones
    )
    if not decay_count_matches:
        failures.append(
            f"decay milestones lr={actual_lr_milestones} expected={expected_lr_milestones}; "
            f"wd={actual_wd_milestones} expected={expected_wd_milestones}"
        )

    reference_signature = _event_signature(reference.events)
    for topology_name, run in topology_runs.items():
        updates = run.scheduler.completed_updates
        update_counts[topology_name] = updates
        decay_points[topology_name] = _decay_points(run.events)
        error = relative_l2_error(run.final_parameters, reference.final_parameters)
        max_error = max(max_error, error)
        if run.final_parameters != reference.final_parameters:
            exact_match = False
        if updates != reference_updates:
            failures.append(f"{topology_name} updates {updates} != reference {reference_updates}")
        if decay_points[topology_name] != reference_decay:
            failures.append(f"{topology_name} decay trigger points differ from reference")
        if _event_signature(run.events) != reference_signature:
            failures.append(f"{topology_name} full schedule/step event order differs")
        if error >= REL_TOLERANCE:
            failures.append(
                f"{topology_name} relative parameter error {error:.3e} >= {REL_TOLERANCE:.0e}"
            )

    return EquivalenceCaseResult(
        name=name,
        rule=rule.mode,
        limit=rule.limit,
        batch_count=len(specs),
        expected_updates=expected_updates,
        update_counts=update_counts,
        decay_points=decay_points,
        max_relative_error=max_error,
        exact_match=exact_match,
        decay_count_matches=decay_count_matches,
        passed=not failures,
        failures=failures,
    )


def default_case_specs(quick: bool = False) -> List[tuple[str, Sequence[int], AccumulationRule]]:
    dynamic_32 = dynamic_sizes(32, seed=101, min_size=1, max_size=8)
    dynamic_24 = dynamic_sizes(24, seed=77, min_size=1, max_size=3)
    tail_17 = (
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 1, 2, 3, 4
    )
    if quick:
        return [
            ("dynamic-microbatches-k3", dynamic_24, AccumulationRule.microbatches(3)),
            ("dynamic-samples-quota", dynamic_32, AccumulationRule.samples(16)),
            ("tail-not-divisible", tail_17, AccumulationRule.microbatches(4)),
        ]
    return [
        ("micro-k1", dynamic_24, AccumulationRule.microbatches(1)),
        ("micro-k2", dynamic_24, AccumulationRule.microbatches(2)),
        ("micro-k3", dynamic_32, AccumulationRule.microbatches(3)),
        ("micro-k4-tail17", tail_17, AccumulationRule.microbatches(4)),
        ("micro-k5", dynamic_32, AccumulationRule.microbatches(5)),
        ("micro-k8", dynamic_32, AccumulationRule.microbatches(8)),
        ("samples-4", dynamic_24, AccumulationRule.samples(4)),
        ("samples-8", dynamic_32, AccumulationRule.samples(8)),
        ("samples-16", dynamic_32, AccumulationRule.samples(16)),
        ("samples-32", tail_17, AccumulationRule.samples(32)),
    ]


def run_equivalence_suite(quick: bool = False) -> List[EquivalenceCaseResult]:
    config = ScheduleConfig(
        initial_lr=0.04,
        lr_milestones=(2, 5, 8, 11),
        lr_decay_factor=0.1,
        initial_weight_decay=0.01,
        wd_milestones=(3, 7),
        wd_decay_factor=0.5,
    )
    pools = {worker_count: ThreadWorkerPool(worker_count) for worker_count in (2, 4, 8)}
    results: List[EquivalenceCaseResult] = []
    try:
        for index, (name, sizes, rule) in enumerate(default_case_specs(quick)):
            case_config = config if index % 2 == 0 else ScheduleConfig(
                initial_lr=0.02,
                lr_milestones=(3, 6, 9),
                lr_decay_factor=0.2,
                initial_weight_decay=0.02,
                wd_milestones=(4,),
                wd_decay_factor=0.25,
            )
            results.append(
                run_equivalence_case(
                    name,
                    sizes,
                    rule,
                    case_config,
                    seed=300 + index,
                    thread_pools=pools,
                )
            )
    finally:
        for pool in pools.values():
            pool.close()
    return results


def recovery_cancel_check(root: Path) -> Dict[str, Any]:
    dim = 8
    sizes = dynamic_sizes(24, seed=505, min_size=1, max_size=6)
    specs = make_specs_from_sizes(sizes, dim=dim, seed=505)
    config = ScheduleConfig(
        initial_lr=0.04,
        lr_milestones=(2, 5, 8),
        lr_decay_factor=0.1,
        initial_weight_decay=0.01,
        wd_milestones=(3, 7),
        wd_decay_factor=0.5,
    )
    rule = AccumulationRule.microbatches(3)
    initial = initial_parameters(dim, seed=11)
    reference = run_windowed_training(
        specs, config, rule, initial, InlineWorkerPool(1)
    )

    partial_sink = ListEventSink()
    token = CancellationToken()
    partial_optimizer = SGDWeightDecay(list(initial))
    partial_scheduler = StepScheduler(
        config, rule, partial_optimizer, partial_sink, token
    )
    stop_after = 7
    for index, spec in enumerate(specs[:stop_after]):
        gradient = compute_gradient_sum(spec.samples, partial_optimizer.parameters)
        partial_scheduler.record(
            MicroBatchResult(spec.sequence_id, spec.sample_count, gradient)
        )
        if index + 1 == stop_after:
            partial_scheduler.cancel("acceptance cancellation at micro-batch 7")

    with _assert_raises(TrainingCancelled):
        partial_scheduler.record(
            MicroBatchResult(999, 1, [0.0] * (dim + 1))
        )

    checkpoint_path = root / "cancel-recovery.json"
    save_training_checkpoint(checkpoint_path, partial_scheduler)
    checkpoint_payload = read_training_checkpoint(checkpoint_path)
    partial_updates = partial_scheduler.completed_updates
    partial_pending = partial_scheduler.pending_microbatches

    recovery_times: List[float] = []
    resume_summaries: List[Dict[str, Any]] = []
    combined_error = 0.0

    for attempt in range(2):
        resume_sink = ListEventSink()
        started = time.perf_counter()
        _, restored = load_training_checkpoint(
            checkpoint_path, event_sink=resume_sink
        )
        recovery_times.append(time.perf_counter() - started)

        assert restored.completed_updates == partial_updates
        assert restored.pending_microbatches == partial_pending
        assert restored.pending_samples == partial_scheduler.pending_samples

        if attempt == 0:
            for _ in range(3):
                restored.restore_state(checkpoint_payload["scheduler"])
                restored.optimizer.parameters[:] = checkpoint_payload["parameters"]
            assert restored.completed_updates == partial_updates
            assert restored.optimizer.parameters == checkpoint_payload["parameters"]

        start_index = restored.processed_microbatches
        for spec in specs[start_index:]:
            gradient = compute_gradient_sum(spec.samples, restored.optimizer.parameters)
            restored.record(
                MicroBatchResult(spec.sequence_id, spec.sample_count, gradient)
            )
        restored.finish()

        combined_events = list(partial_sink.events) + list(resume_sink.events)
        error = relative_l2_error(
            restored.optimizer.parameters, reference.final_parameters
        )
        combined_error = max(combined_error, error)
        if _event_signature(combined_events) != _event_signature(reference.events):
            raise AssertionError("recovered event sequence differs from reference")
        if restored.completed_updates != reference.scheduler.completed_updates:
            raise AssertionError("recovered update count differs from reference")
        resume_summaries.append(
            {
                "attempt": attempt + 1,
                "updates": restored.completed_updates,
                "relative_error": error,
                "decay_points": _decay_points(combined_events),
            }
        )

    median_recovery = statistics.median(recovery_times)
    max_recovery = max(recovery_times)
    return {
        "stop_after_microbatches": stop_after,
        "partial_updates": partial_updates,
        "partial_pending_microbatches": partial_pending,
        "reference_updates": reference.scheduler.completed_updates,
        "resume_attempts": resume_summaries,
        "combined_relative_error": combined_error,
        "recovery_seconds_median": median_recovery,
        "recovery_seconds_max": max_recovery,
        "recovery_limit_seconds": RECOVERY_LIMIT_SECONDS,
        "passed": (
            combined_error < REL_TOLERANCE
            and median_recovery < RECOVERY_LIMIT_SECONDS
            and max_recovery < RECOVERY_LIMIT_SECONDS
        ),
    }


class _assert_raises:
    def __init__(self, expected: type[BaseException]):
        self.expected = expected

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None or not issubclass(exc_type, self.expected):
            raise AssertionError(f"expected {self.expected.__name__}")
        return True


def memory_check(root: Path, dim: int = 4096) -> Dict[str, Any]:
    gradient_dim = dim + 1
    gradient = [0.002 * (((index * 31) % 17) - 8) / 8.0 for index in range(gradient_dim)]
    config = ScheduleConfig(lr_milestones=(10_000_000,))
    rule = AccumulationRule.microbatches(1)

    sizes: Dict[int, Path] = {}
    state_sizes: Dict[int, int] = {}
    for updates in (10, 500):
        parameters = initial_parameters(dim, seed=41)
        optimizer = SGDWeightDecay(parameters)
        scheduler = StepScheduler(config, rule, optimizer, ListEventSink())
        for sequence_id in range(updates):
            scheduler.record(MicroBatchResult(sequence_id, 16, gradient))
        path = root / f"memory-{updates}.json"
        save_training_checkpoint(path, scheduler)
        sizes[updates] = path
        state_sizes[updates] = len(json.dumps(scheduler.state_dict(), separators=(",", ":")))

    size_delta = abs(sizes[500].stat().st_size - sizes[10].stat().st_size)
    fixed_by_steps = size_delta < 4096
    return {
        "parameter_dimension": gradient_dim,
        "checkpoint_bytes_after_10_updates": sizes[10].stat().st_size,
        "checkpoint_bytes_after_500_updates": sizes[500].stat().st_size,
        "checkpoint_size_delta_bytes": size_delta,
        "state_json_bytes_after_10_updates": state_sizes[10],
        "state_json_bytes_after_500_updates": state_sizes[500],
        "fixed_state_observed": fixed_by_steps,
        "passed": fixed_by_steps,
    }


def performance_check(dim: int = 65536, updates: int = 200) -> Dict[str, Any]:
    gradient_dim = dim + 1
    gradient = [
        0.002 * (((index * 31) % 17) - 8) / 8.0
        for index in range(gradient_dim)
    ]
    average_gradient = scaled(gradient, 1.0 / 16.0)
    config = ScheduleConfig(
        initial_lr=0.01,
        lr_milestones=(50, 100, 150),
        lr_decay_factor=0.1,
        initial_weight_decay=0.01,
        wd_milestones=(75,),
        wd_decay_factor=0.5,
    )
    rule = AccumulationRule.microbatches(1)

    kernel_parameters = initial_parameters(dim, seed=5)
    kernel_optimizer = SGDWeightDecay(kernel_parameters)
    for _ in range(20):
        kernel_optimizer.step(average_gradient, 0.01, 0.01)
    kernel_times_ns: List[int] = []
    for _ in range(updates):
        started = time.perf_counter_ns()
        kernel_optimizer.step(average_gradient, 0.01, 0.01)
        kernel_times_ns.append(time.perf_counter_ns() - started)
    kernel_us = statistics.median(kernel_times_ns) / 1_000.0

    parameters = initial_parameters(dim, seed=5)
    optimizer = SGDWeightDecay(parameters)
    sink = ListEventSink()
    scheduler = StepScheduler(config, rule, optimizer, sink)
    for sequence_id in range(20):
        scheduler.record(MicroBatchResult(sequence_id, 16, gradient))

    bookkeeping_before = scheduler._bookkeeping_ns
    wall_before = time.perf_counter_ns()
    for sequence_id in range(20, 20 + updates):
        scheduler.record(MicroBatchResult(sequence_id, 16, gradient))
    wall_ns = time.perf_counter_ns() - wall_before
    bookkeeping_ns = scheduler._bookkeeping_ns - bookkeeping_before

    overhead_us_per_update = (bookkeeping_ns / updates) / 1_000.0
    ratio = overhead_us_per_update / kernel_us
    full_record_us = (wall_ns / updates) / 1_000.0
    return {
        "parameter_dimension": gradient_dim,
        "measured_updates": updates,
        "single_step_kernel_us_median": kernel_us,
        "scheduler_bookkeeping_us_per_update": overhead_us_per_update,
        "scheduler_overhead_ratio": ratio,
        "full_record_us_per_update_median_wall": full_record_us,
        "overhead_limit_ratio": OVERHEAD_RATIO_LIMIT,
        "passed": ratio < OVERHEAD_RATIO_LIMIT,
    }


def run_acceptance(quick: bool = False, root: Optional[Path] = None) -> AcceptanceReport:
    temporary_root: Optional[tempfile.TemporaryDirectory] = None
    if root is None:
        temporary_root = tempfile.TemporaryDirectory(prefix="step-scheduler-acceptance-")
        root = Path(temporary_root.name)
    failures: List[str] = []

    try:
        cases = run_equivalence_suite(quick=quick)
    except Exception as exc:  # noqa: BLE001 - report all acceptance sections
        cases = []
        failures.append(f"equivalence suite failed: {type(exc).__name__}: {exc}")

    case_dicts = [asdict(case) for case in cases]
    for case in cases:
        if not case.passed:
            failures.extend(f"{case.name}: {detail}" for detail in case.failures)

    try:
        recovery = recovery_cancel_check(root)
        if not recovery.get("passed", False):
            failures.append("recovery/cancel checks did not meet time or equivalence gates")
    except Exception as exc:  # noqa: BLE001
        recovery = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
        failures.append(f"recovery/cancel check failed: {recovery['error']}")

    try:
        memory = memory_check(root, dim=2048 if quick else 4096)
        if not memory.get("passed", False):
            failures.append("checkpoint state size grew with update count")
    except Exception as exc:  # noqa: BLE001
        memory = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
        failures.append(f"memory check failed: {memory['error']}")

    try:
        performance = performance_check(dim=16384 if quick else 65536)
        if not performance.get("passed", False):
            failures.append(
                f"scheduler overhead ratio {performance['scheduler_overhead_ratio']:.4%} "
                "exceeded 5%"
            )
    except Exception as exc:  # noqa: BLE001
        performance = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
        failures.append(f"performance check failed: {performance['error']}")

    if temporary_root is not None:
        temporary_root.cleanup()

    return AcceptanceReport(
        passed=not failures,
        case_count=len(cases),
        equivalence_cases=case_dicts,
        recovery=recovery,
        memory=memory,
        performance=performance,
        failures=failures,
    )


def format_human_report(report: AcceptanceReport) -> str:
    lines = [
        "Step scheduler acceptance",
        f"status: {'PASS' if report.passed else 'FAIL'}",
        f"equivalence cases: {report.case_count}",
    ]
    for case in report.equivalence_cases:
        topologies = ", ".join(
            f"{name}={count}" for name, count in case["update_counts"].items()
        )
        lines.append(
            f"  [{'OK' if case['passed'] else 'FAIL'}] {case['name']} "
            f"rule={case['rule']}:{case['limit']} batches={case['batch_count']} "
            f"updates={case['expected_updates']} max_rel_err="
            f"{case['max_relative_error']:.3e} exact={case['exact_match']} "
            f"decay={case['decay_count_matches']} ({topologies})"
        )
    recovery = report.recovery
    lines.append(
        f"recovery: updates {recovery.get('partial_updates')}->"
        f"{recovery.get('reference_updates')}, rel_err="
        f"{recovery.get('combined_relative_error', float('nan')):.3e}, "
        f"load_median={recovery.get('recovery_seconds_median', float('nan'))*1000:.2f}ms"
    )
    memory = report.memory
    lines.append(
        f"memory: checkpoint delta={memory.get('checkpoint_size_delta_bytes')} bytes "
        f"between {memory.get('checkpoint_bytes_after_10_updates')} and "
        f"{memory.get('checkpoint_bytes_after_500_updates')} bytes"
    )
    perf = report.performance
    lines.append(
        f"performance: kernel={perf.get('single_step_kernel_us_median', float('nan')):.1f}us, "
        f"bookkeeping={perf.get('scheduler_bookkeeping_us_per_update', float('nan')):.3f}us, "
        f"ratio={perf.get('scheduler_overhead_ratio', float('nan')):.4%}"
    )
    if report.failures:
        lines.append("failures:")
        lines.extend(f"  - {failure}" for failure in report.failures)
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run step-scheduler acceptance checks")
    parser.add_argument("--json", action="store_true", help="emit the full report as JSON")
    parser.add_argument("--quick", action="store_true", help="run a smaller fast matrix")
    args = parser.parse_args(argv)
    report = run_acceptance(quick=args.quick)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(format_human_report(report))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
