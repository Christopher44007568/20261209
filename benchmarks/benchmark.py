"""Reproducible acceptance benchmark for the drift detector."""

from __future__ import annotations

import random
import statistics
import time
from typing import Dict, List

from drift_detector import DriftDetector, detect_drift


WARMUP = 384
STATIONARY_TRIALS = 200
STATIONARY_LENGTH = 20_000
DELAY_TRIALS = 100
DELAY_SHIFT = 1.0


def false_positive_rate() -> float:
    false_alarms = 0
    for seed in range(STATIONARY_TRIALS):
        rng = random.Random(20_000 + seed)
        detector = DriftDetector()
        for _ in range(STATIONARY_LENGTH):
            if detector.update(rng.gauss(0.0, 1.0)):
                false_alarms += 1
                break
    return false_alarms / STATIONARY_TRIALS


def detection_delays() -> List[int]:
    delays: List[int] = []
    for seed in range(DELAY_TRIALS):
        rng = random.Random(30_000 + seed)
        detector = DriftDetector()
        for _ in range(WARMUP + 100):
            detector.update(rng.gauss(0.0, 1.0))
        for delay in range(300):
            if detector.update(rng.gauss(DELAY_SHIFT, 1.0)):
                delays.append(delay)
                break
    return delays


def chunk_invariance() -> Dict[int, List[int]]:
    rng = random.Random(40_000)
    stream = (
        [rng.gauss(0.0, 1.0) for _ in range(WARMUP + 200)]
        + [rng.gauss(1.5, 1.0) for _ in range(800)]
        + [rng.gauss(-0.5, 1.0) for _ in range(800)]
    )
    sizes = (1, 17, 64, 513, 4096)
    return {size: detect_drift(stream, chunk_size=size) for size in sizes}


def main() -> None:
    started = time.perf_counter()
    fpr = false_positive_rate()
    delays = detection_delays()
    chunked = chunk_invariance()

    unique_alarm_sets = {tuple(alarms) for alarms in chunked.values()}
    print(f"stationary trials:       {STATIONARY_TRIALS}")
    print(f"stationary stream length:{STATIONARY_LENGTH}")
    print(f"false-positive rate:     {fpr:.4%}")
    print(f"step shift:              {DELAY_SHIFT:g} sigma")
    print(f"delay trials:            {len(delays)}/{DELAY_TRIALS}")
    print(f"delay median:            {statistics.median(delays):.1f}")
    print(f"delay p95:               {sorted(delays)[int(0.95 * len(delays))]}")
    print(f"delay max:               {max(delays)}")
    print(f"chunk alarm sets equal:  {len(unique_alarm_sets) == 1}")
    print(f"state slots are scalars: {len(DriftDetector.__slots__)} scalar fields")
    print(f"elapsed:                 {time.perf_counter() - started:.2f}s")


if __name__ == "__main__":
    main()
