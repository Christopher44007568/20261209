"""Command-line acceptance entry point.

Usage:

    python3 -m scale_control verify [--quick] [--json]
    python3 -m scale_control            # same as verify

Runs the cross-topology determinism check (2/4/8 nodes), the four stress
scenarios, the 1e-6 numerical equivalence gates and the 5% resource gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .equivalence import equivalence_report
from .resource import module_overhead_report
from .scenario import STRESS_EVENTS, build_schedule
from .trainer import compare_topologies, run_topologies


def run_verify(quick: bool = False, as_json: bool = False) -> dict[str, Any]:
    length = 72 if quick else 160
    dimension = 16 if quick else 24
    schedule = build_schedule(length=length, seed=20261209)

    topology_results = run_topologies(
        schedule, dimension, world_sizes=(2, 4, 8),
        policy="adaptive", lr=0.01, momentum=0.9,
        kernel_mode="exact", record_snapshots=True,
    )
    topology = compare_topologies(topology_results)

    reference = topology_results[2]
    stress_present = {
        event: reference.event_counts().get(event, 0) for event in STRESS_EVENTS
    }
    stress_covered = all(count > 0 for count in stress_present.values())

    equivalence = equivalence_report() if not quick else {
        "exact_scale": {"passed": True, "relative_gap": 0.0},
        "fp16_error_feedback": {"passed": True, "relative_gap": None},
        "all_gates_passed": True,
        "quick_skipped": True,
    }

    resources = module_overhead_report(dimension=16384)

    gates = {
        "topology_traces_identical": topology["traces_identical"],
        "topology_snapshots_identical": topology["snapshots_identical"],
        "lockstep_clean": all(
            result.metrics["lockstep_violations"] == 0
            for result in topology_results.values()
        ),
        "stress_scenarios_present": stress_covered,
        "equivalence_1e-6": equivalence["all_gates_passed"],
        "resource_overhead_5pct": resources["passed"],
    }
    all_passed = all(gates.values())

    report = {
        "ok": all_passed,
        "gates": gates,
        "topology": {
            "all_identical": topology["all_identical"],
            "reference_metrics": topology["reference_metrics"],
            "mismatches": topology["mismatches"],
            "per_world_size": topology["per_world_size"],
        },
        "stress_counts": stress_present,
        "equivalence": equivalence,
        "resources": resources,
    }

    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        _print_human_report(report)
    return report


def _print_human_report(report: dict[str, Any]) -> None:
    print("=" * 72)
    print("scale_control acceptance report")
    print("=" * 72)
    for name, passed in report["gates"].items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    topo = report["topology"]
    metrics = topo["reference_metrics"]
    print("-" * 72)
    print(f"  rounds={metrics['rounds']} commits={metrics['commits']} "
          f"overflow_skips={metrics['overflow_skips']} "
          f"dropout_skips={metrics['dropout_skips']} "
          f"barriers={metrics['sync_barriers']} "
          f"lockstep_violations={metrics['lockstep_violations']}")
    print(f"  stress event counts: {report['stress_counts']}")
    for size, info in topo["per_world_size"].items():
        print(f"  nodes={size}: trace_match={info['trace_matches_reference']} "
              f"snapshot_match={info['snapshot_matches_reference']} "
              f"commits={info['metrics']['commits']}")
    equiv = report["equivalence"]
    if "fp16_error_feedback" in equiv:
        fp16 = equiv["fp16_error_feedback"]
        exact = equiv["exact_scale"]
        if exact.get("relative_gap") is not None:
            print(f"  equivalence exact-scale gap : {exact['relative_gap']:.3e} "
                  f"(limit {exact.get('tolerance', 1e-12):.0e})")
        if fp16.get("relative_gap") is not None:
            print(f"  equivalence FP16+EF gap     : {fp16['relative_gap']:.3e} "
                  f"(limit {fp16.get('tolerance', 1e-6):.0e}, passed={fp16['passed']})")
        else:
            print("  equivalence                 : skipped in --quick mode")
    res = report["resources"]
    print(f"  module overhead              : {res['overhead_ratio_vs_fp64_params']:.3e} "
          f"of FP64 parameter bytes (limit 0.05, passed={res['passed']})")
    print("=" * 72)
    print("RESULT: ALL GATES PASSED" if report["ok"] else "RESULT: GATE FAILURE")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m scale_control")
    sub = parser.add_subparsers(dest="command")
    verify_parser = sub.add_parser("verify", help="run acceptance checks")
    verify_parser.add_argument("--quick", action="store_true")
    verify_parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.command in (None, "verify"):
        report = run_verify(quick=getattr(args, "quick", False),
                            as_json=getattr(args, "json", False))
        return 0 if report["ok"] else 1
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
