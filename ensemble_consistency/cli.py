"""JSON batch adapter for the ensemble aggregator."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from .aggregator import EnsembleAggregator
from .model import EnsembleSnapshot, SubmissionStatus


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ensemble_consistency",
        description="Aggregate deterministic multi-member probability reports.",
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="-",
        help="input JSON file, or - for stdin (default)",
    )
    parser.add_argument(
        "--pretty", action="store_true", help="indent JSON output"
    )
    args = parser.parse_args(argv)

    try:
        payload = _read_payload(args.input)
        snapshot = aggregate_payload(payload)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    json.dump(
        snapshot.to_dict(),
        sys.stdout,
        ensure_ascii=False,
        sort_keys=True,
        indent=2 if args.pretty else None,
        separators=None if args.pretty else (",", ":"),
    )
    sys.stdout.write("\n")
    return 0


def aggregate_payload(payload: Any) -> EnsembleSnapshot:
    """Build a snapshot from a declarative JSON-compatible payload."""

    if not isinstance(payload, dict):
        raise TypeError("input must be a JSON object")
    members = _required(payload, "members")
    labels = _required(payload, "labels")
    reports = _required(payload, "reports")
    if not isinstance(reports, list):
        raise TypeError("reports must be an array")
    threshold = payload.get("consistency_threshold", 0.8)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("consistency_threshold must be a number")

    aggregator = EnsembleAggregator(
        members,
        labels,
        consistency_threshold=float(threshold),
    )
    for index, report in enumerate(reports):
        if not isinstance(report, dict):
            raise TypeError(f"reports[{index}] must be an object")
        try:
            member_id = report["member_id"]
            version = report["version"]
        except KeyError as exc:
            raise ValueError(f"reports[{index}] is missing {exc.args[0]!r}") from exc
        abstain = report.get("abstain", False)
        if not isinstance(abstain, bool):
            raise TypeError(f"reports[{index}].abstain must be a boolean")
        outcome = aggregator.submit(
            member_id,
            version,
            report.get("probabilities"),
            abstain=abstain,
        )
        if outcome.status is SubmissionStatus.UNKNOWN_MEMBER:
            raise ValueError(
                f"reports[{index}] has unknown member_id {member_id!r}"
            )
    return aggregator.snapshot()


def _read_payload(path: str) -> Any:
    if path == "-":
        return json.load(sys.stdin)
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _required(payload: dict[str, Any], key: str) -> Any:
    if key not in payload:
        raise ValueError(f"input is missing {key!r}")
    return payload[key]
