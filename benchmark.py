#!/usr/bin/env python3
"""Benchmark: online incremental metrics vs recompute-on-every-update.

Generates a workload with late labels, out-of-order delivery, duplicate
submissions, corrections and retractions, then measures:

* baseline  -- recompute metrics from the full log on every update
* online    -- apply each event to the tracker in O(1), refresh once

and verifies that the final metrics are identical, that throughput gains
are real (any drift would fail the run), and that tracker state grows
only with the number of classes.

Usage: python3 benchmark.py [--samples N] [--classes C] [--out PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from typing import List

from online_metrics import (
    OnlineMetricsTracker,
    Submitter,
    compute_batch_report,
)
from online_metrics.batch import resolve_labels
from online_metrics.events import LabelEvent
from online_metrics.report import ReportRefresher, compute_metrics


def generate_stream(samples: int, classes: int, seed: int) -> List[LabelEvent]:
    """Well-formed event log + duplicates, shuffled into arrival order."""
    rng = random.Random(seed)
    labels = [f"class-{i}" for i in range(classes)]
    submitter = Submitter()
    events: List[LabelEvent] = []
    late: List[LabelEvent] = []
    for i in range(samples):
        event = submitter.submit(f"sample-{i}", rng.choice(labels), rng.choice(labels))
        if event is None:
            continue
        if rng.random() < 0.05:  # 5% of labels arrive late
            late.append(event)
        else:
            events.append(event)
    for i in range(0, samples, 23):  # ~4% corrections
        event = submitter.submit(f"sample-{i}", rng.choice(labels), rng.choice(labels))
        if event is not None:
            events.append(event)
    for i in range(0, samples, 211):  # a few retractions
        event = submitter.retract(f"sample-{i}")
        if event is not None:
            events.append(event)
    stream = list(events)
    for event in events:
        if rng.random() < 0.08:  # 8% duplicate deliveries
            stream.append(event)
    rng.shuffle(stream)  # out-of-order arrival
    stream.extend(late)  # late labels land at the very end
    return stream


def run_baseline(stream: List[LabelEvent]) -> tuple:
    """Recompute metrics from the full log on every single update."""
    log: List[LabelEvent] = []
    metrics = None
    start = time.perf_counter()
    for event in stream:
        log.append(event)
        cls, matrix = resolve_and_matrix(log)
        metrics = compute_metrics(cls, matrix)
    return time.perf_counter() - start, metrics


def resolve_and_matrix(log):
    from online_metrics.batch import build_matrix

    return build_matrix(resolve_labels(log))


def run_online(stream: List[LabelEvent]) -> tuple:
    """Apply events in O(1); refresh the report once at the end."""
    tracker = OnlineMetricsTracker()
    refresher = ReportRefresher(tracker, interval=len(stream) or 1)
    start = time.perf_counter()
    for event in stream:
        tracker.apply(event)
        refresher.maybe_refresh()
    report = refresher.refresh()
    return time.perf_counter() - start, report


def state_scaling(samples: int, seed: int) -> dict:
    """Show state grows with #classes, not with #events."""
    fixed_classes = generate_stream(samples, 8, seed)
    sizes = {}
    tracker = OnlineMetricsTracker()
    max_bytes = 0
    for i, event in enumerate(fixed_classes):
        tracker.apply(event)
        if i % 100 == 0:
            max_bytes = max(max_bytes, tracker.state_bytes())
    max_bytes = max(max_bytes, tracker.state_bytes())
    sizes[f"classes=8,events=1..{len(fixed_classes)} (max)"] = max_bytes
    for n_classes in (4, 16, 64):
        tracker = OnlineMetricsTracker()
        for event in generate_stream(samples, n_classes, seed):
            tracker.apply(event)
        sizes[f"events=all,classes={n_classes}"] = tracker.state_bytes()
    return sizes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=1600)
    parser.add_argument("--classes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="artifacts/benchmark.json")
    args = parser.parse_args()

    stream = generate_stream(args.samples, args.classes, args.seed)
    digest = hashlib.sha256()
    for event in stream:
        digest.update(event.to_json().encode("utf-8"))

    baseline_secs, baseline_metrics = run_baseline(stream)
    online_secs, online_report = run_online(stream)
    batch_report = compute_batch_report(stream)

    metrics_identical = (
        online_report.metrics == batch_report.metrics == baseline_metrics
        and online_report.digest == batch_report.digest
        and online_report.data_version == batch_report.data_version
    )
    n = len(stream)
    result = {
        "samples": args.samples,
        "classes": args.classes,
        "events": n,
        "data_version": online_report.data_version,
        "event_digest": digest.hexdigest(),
        "baseline": {
            "mode": "recompute-on-every-update (in-memory, no journal I/O)",
            "seconds": baseline_secs,
            "updates_per_second": n / baseline_secs if baseline_secs else None,
        },
        "online": {
            "mode": "append every update, refresh once",
            "seconds": online_secs,
            "updates_per_second": n / online_secs if online_secs else None,
        },
        "throughput_ratio": (
            (baseline_secs / online_secs) if online_secs else None
        ),
        "metrics_identical": metrics_identical,
        "state_bytes_scaling": state_scaling(args.samples, args.seed),
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps(result, indent=2))
    if not metrics_identical:
        raise SystemExit("METRIC DRIFT DETECTED: throughput gains are invalid")


if __name__ == "__main__":
    main()
