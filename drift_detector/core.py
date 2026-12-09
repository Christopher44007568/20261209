"""Deterministic two-sided CUSUM drift detector.

The detector freezes its reference moments after a fixed warm-up period.
Its state consists of a fixed number of floats and counters, independent of
the number of processed samples.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Iterator, List, Optional


class DriftDetector:
    """Detect changes in the mean of a scalar stream.

    Parameters
    ----------
    warmup:
        Number of initial samples used to estimate the reference mean and
        standard deviation. No alarm can be raised during this period.
    drift:
        CUSUM allowance in standard-deviation units. ``0.25`` is tuned for
        changes of roughly half a standard deviation or more.
    threshold:
        Two-sided CUSUM alarm threshold in standard-deviation units.
    relearn:
        Number of samples used to rebuild the reference after an alarm.
        Setting this to zero keeps the original reference and re-arms the
        same CUSUM immediately.
    """

    __slots__ = (
        "_warmup",
        "_drift",
        "_threshold",
        "_relearn",
        "_index",
        "_alarm_count",
        "_warm_count",
        "_warm_mean",
        "_warm_m2",
        "_mean",
        "_std",
        "_ready",
        "_hi",
        "_lo",
        "_relearn_left",
        "_relearn_count",
        "_relearn_mean",
        "_relearn_m2",
    )

    def __init__(
        self,
        *,
        warmup: int = 384,
        drift: float = 0.25,
        threshold: float = 36.0,
        relearn: int = 64,
    ) -> None:
        if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 16:
            raise ValueError("warmup must be an integer >= 16")
        if isinstance(relearn, bool) or not isinstance(relearn, int) or relearn < 0:
            raise ValueError("relearn must be an integer >= 0")
        if not math.isfinite(drift) or drift < 0:
            raise ValueError("drift must be a finite number >= 0")
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("threshold must be a finite number > 0")

        self._warmup = warmup
        self._drift = float(drift)
        self._threshold = float(threshold)
        self._relearn = relearn

        self._index = -1
        self._alarm_count = 0
        self._warm_count = 0
        self._warm_mean = 0.0
        self._warm_m2 = 0.0
        self._mean = 0.0
        self._std = 0.0
        self._ready = False
        self._hi = 0.0
        self._lo = 0.0
        self._relearn_left = 0
        self._relearn_count = 0
        self._relearn_mean = 0.0
        self._relearn_m2 = 0.0

    @property
    def index(self) -> int:
        """Index of the most recently consumed sample, or ``-1``."""
        return self._index

    @property
    def alarm_count(self) -> int:
        """Total number of alarms raised."""
        return self._alarm_count

    @property
    def baseline_mean(self) -> Optional[float]:
        """Frozen reference mean, or ``None`` before warm-up completes."""
        return self._mean if self._ready else None

    @property
    def baseline_std(self) -> Optional[float]:
        """Frozen reference standard deviation."""
        return self._std if self._ready else None

    @property
    def cusum(self) -> tuple[float, float]:
        """Current positive and negative CUSUM values."""
        return (self._hi, self._lo)

    @property
    def ready(self) -> bool:
        """Whether the detector has completed its initial warm-up."""
        return self._ready

    def update(self, value: float) -> bool:
        """Consume one sample and return whether an alarm was raised."""
        try:
            x = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"sample is not numeric: {value!r}") from exc
        if not math.isfinite(x):
            raise ValueError(f"sample must be finite, got {value!r}")

        self._index += 1

        if not self._ready:
            self._add_warmup(x)
            return False

        if self._relearn_left:
            self._add_relearn(x)
            return False

        return self._monitor(x)

    def feed(self, values: Iterable[float]) -> List[int]:
        """Consume a chunk and return the absolute indices of new alarms.

        Alarm indices are global stream offsets, so concatenating results from
        different chunk sizes yields exactly the same sequence.
        """
        alarms: List[int] = []
        for value in values:
            if self.update(value):
                alarms.append(self._index)
        return alarms

    def _add_warmup(self, x: float) -> None:
        self._warm_count += 1
        delta = x - self._warm_mean
        self._warm_mean += delta / self._warm_count
        self._warm_m2 += delta * (x - self._warm_mean)
        if self._warm_count == self._warmup:
            self._install_baseline(
                self._warm_mean,
                self._warm_m2,
                self._warm_count,
            )

    def _add_relearn(self, x: float) -> None:
        self._relearn_count += 1
        delta = x - self._relearn_mean
        self._relearn_mean += delta / self._relearn_count
        self._relearn_m2 += delta * (x - self._relearn_mean)
        self._relearn_left -= 1
        if self._relearn_left == 0:
            self._install_baseline(
                self._relearn_mean,
                self._relearn_m2,
                self._relearn_count,
            )

    def _install_baseline(self, mean: float, m2: float, count: int) -> None:
        variance = m2 / (count - 1) if count > 1 else 0.0
        scale = max(1.0, abs(mean))
        floor = 1e-12 * scale
        self._mean = mean
        self._std = max(math.sqrt(max(variance, 0.0)), floor)
        self._ready = True
        self._hi = 0.0
        self._lo = 0.0
        self._warm_count = 0
        self._warm_mean = 0.0
        self._warm_m2 = 0.0
        self._relearn_left = 0
        self._relearn_count = 0
        self._relearn_mean = 0.0
        self._relearn_m2 = 0.0

    def _monitor(self, x: float) -> bool:
        z = (x - self._mean) / self._std
        self._hi = max(0.0, self._hi + z - self._drift)
        self._lo = max(0.0, self._lo - z - self._drift)

        if self._hi < self._threshold and self._lo < self._threshold:
            return False

        self._alarm_count += 1
        self._hi = 0.0
        self._lo = 0.0
        if self._relearn == 1:
            self._install_baseline(x, 0.0, 1)
        elif self._relearn > 1:
            self._relearn_left = self._relearn - 1
            self._relearn_count = 1
            self._relearn_mean = x
            self._relearn_m2 = 0.0
        return True


def detect_drift(
    stream: Iterable[float],
    *,
    chunk_size: int = 256,
    **detector_kwargs: Any,
) -> List[int]:
    """Run a detector over a stream and return all alarm indices.

    ``chunk_size`` only controls how input is handed to the detector; it has
    no effect on detector state or alarm indices.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")

    detector = DriftDetector(**detector_kwargs)
    alarms: List[int] = []
    iterator = iter(stream)
    while True:
        chunk = list(_take(iterator, chunk_size))
        if not chunk:
            break
        alarms.extend(detector.feed(chunk))
    return alarms


def _take(iterator: Iterator[float], count: int) -> Iterator[float]:
    """Yield at most ``count`` items from an iterator."""
    for _ in range(count):
        try:
            yield next(iterator)
        except StopIteration:
            return

