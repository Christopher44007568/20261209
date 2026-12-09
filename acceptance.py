"""End-to-end acceptance harness for the asynchronous parameter service.

Run with ``python3 acceptance.py``.  Every acceptance criterion from the
delivery brief is checked and a structured report is written to
``artifacts/acceptance_report.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

from async_param_service import (
    DeterministicSimulator,
    FullBatchQuadratic,
    IntegrityGuard,
    LossOscillationGuard,
    ParameterServer,
    fixed_delta_workload,
    relative_distance,
    run_threaded,
    straggler_duration,
    synchronous_reference,
    vector,
)
from async_param_service.vectors import axpy

STALENESS_LEVELS = (0, 2, 4)
WORKERS = 8
ROUNDS = 400
DIM = 8
ACCURACY_TOL = 1e-4
SPEEDUP_TARGET = 1.6


def check_accuracy_and_throughput() -> dict:
    workload = FullBatchQuadratic.create(dim=DIM, samples=20, seed=99)
    initial = vector(size=DIM, fill=0.1)
    duration = straggler_duration(seed=11)
    reference = synchronous_reference(
        initial, workload, WORKERS, ROUNDS
    )
    rows = []
    baseline_makespan = None
    for staleness in STALENESS_LEVELS:
        result = DeterministicSimulator(
            initial,
            staleness,
            WORKERS,
            ROUNDS,
            workload.delta,
            duration_fn=duration,
            workload_for_loss=workload,
        ).run()
        deviation = relative_distance(result.params, reference.params)
        if staleness == 0:
            baseline_makespan = result.makespan
            speedup = 1.0
        else:
            speedup = baseline_makespan / result.makespan
        rows.append(
            {
                "staleness": staleness,
                "relative_deviation": deviation,
                "accuracy_ok": deviation <= ACCURACY_TOL,
                "makespan": result.makespan,
                "throughput": result.throughput,
                "speedup_vs_strict_sync": speedup,
                "speedup_ok": staleness == 0 or speedup >= SPEEDUP_TARGET,
                "blocked_commits": result.blocked_events,
                "applied": result.applied,
            }
        )
    return {
        "rows": rows,
        "all_accuracy_ok": all(row["accuracy_ok"] for row in rows),
        "all_speedup_ok": all(row["speedup_ok"] for row in rows),
    }


def check_fixed_delta_exactness() -> dict:
    workload = fixed_delta_workload(DIM, WORKERS, ROUNDS, seed=3)
    expected = vector(size=DIM)
    for delta in workload.deltas:
        axpy(expected, delta)
    duration = straggler_duration(seed=11)
    rows = []
    for staleness in STALENESS_LEVELS:
        counters = [0] * WORKERS

        def delta_fn(worker, round_index, params, counters=counters):
            index = worker * ROUNDS + round_index
            counters[worker] += 1
            return workload.deltas[index]

        result = DeterministicSimulator(
            vector(size=DIM),
            staleness,
            WORKERS,
            ROUNDS,
            delta_fn,
            duration_fn=duration,
        ).run()
        deviation = relative_distance(result.params, expected)
        rows.append(
            {
                "staleness": staleness,
                "relative_deviation": deviation,
                "exact_ok": deviation <= 1e-12,
            }
        )
    return {"rows": rows, "all_exact_ok": all(r["exact_ok"] for r in rows)}


def check_memory_budget() -> dict:
    rows = []
    for dim in (3, 8, 32, 128):
        for staleness in STALENESS_LEVELS:
            server = ParameterServer(vector(size=dim), staleness=staleness)
            for update_id in range(2000):
                snapshot = server.snapshot()
                server.push_delta(
                    update_id,
                    snapshot.epoch,
                    snapshot.version,
                    [0.0] * dim,
                )
            slots = server.memory_slots()
            rows.append(
                {
                    "dim": dim,
                    "staleness": staleness,
                    "slots": slots,
                    "within_budget": server.within_memory_budget(),
                }
            )
    return {
        "rows": rows,
        "all_within_budget": all(row["within_budget"] for row in rows),
    }


def check_threaded_integrity() -> dict:
    workload = FullBatchQuadratic.create(dim=DIM, samples=20, seed=99)
    initial = vector(size=DIM, fill=0.1)
    server = ParameterServer(initial, staleness=2)
    guard = IntegrityGuard()
    stats = run_threaded(
        server,
        guard,
        workers=WORKERS,
        updates_per_worker=100,
        delta_fn=lambda worker_id, params: workload.delta(
            worker_id, 0, params
        ),
    )
    return {
        "applied": stats.applied,
        "duplicates": stats.duplicates,
        "stale_retries": stats.stale_retries,
        "reconciled": (
            stats.applied + stats.duplicates + stats.epoch_skips
            == WORKERS * 100
        ),
        "guard_valid": guard.valid,
        "server_metrics": vars(server.metrics),
        "memory_within_budget": server.within_memory_budget(),
        "max_in_flight_bounded": stats.max_in_flight <= WORKERS,
    }


def check_loss_guard() -> dict:
    oscillating = LossOscillationGuard(window=6, relative_tolerance=1e-3)
    tripped = False
    for value in (1.0, 0.9, 1.1, 0.85, 1.05, 0.8, 1.0):
        try:
            oscillating.observe(value)
        except Exception:
            tripped = True
            break
    converging = LossOscillationGuard(window=6, relative_tolerance=1e-3)
    converging_ok = True
    for value in (10.0, 8.0, 6.4, 5.1, 4.1, 3.3, 2.6, 2.1, 1.7, 1.4):
        try:
            converging.observe(value)
        except Exception:
            converging_ok = False
            break
    return {
        "oscillation_tripped": tripped,
        "converging_run_valid": converging_ok and converging.valid,
    }


def main() -> int:
    report = {
        "accuracy_and_throughput": check_accuracy_and_throughput(),
        "fixed_delta_exactness": check_fixed_delta_exactness(),
        "memory_budget": check_memory_budget(),
        "threaded_integrity": check_threaded_integrity(),
        "loss_guard": check_loss_guard(),
    }
    passed = (
        report["accuracy_and_throughput"]["all_accuracy_ok"]
        and report["accuracy_and_throughput"]["all_speedup_ok"]
        and report["fixed_delta_exactness"]["all_exact_ok"]
        and report["memory_budget"]["all_within_budget"]
        and report["threaded_integrity"]["reconciled"]
        and report["threaded_integrity"]["guard_valid"]
        and report["threaded_integrity"]["memory_within_budget"]
        and report["threaded_integrity"]["max_in_flight_bounded"]
        and report["loss_guard"]["oscillation_tripped"]
        and report["loss_guard"]["converging_run_valid"]
    )
    report["passed"] = passed
    out = Path("artifacts/acceptance_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("\nACCEPTANCE:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
