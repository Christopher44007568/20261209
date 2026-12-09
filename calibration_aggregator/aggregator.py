"""Core implementation of the calibration aggregation engine."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from math import fsum, isnan
from threading import RLock
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class BucketStats:
    """Aggregated statistics for a single score bucket.

    Buckets use left-closed, right-open intervals ``[lo, hi)`` except the
    final bucket, which is closed on both sides ``[lo, hi]``.
    """

    index: int
    lower: float
    upper: float
    count: int
    score_sum: float
    label_sum: float
    empirical_rate: float = float("nan")
    mean_score: float = float("nan")
    calibrated_rate: float = float("nan")

    @property
    def is_empty(self) -> bool:
        return self.count == 0


def _validate_boundaries(boundaries: Sequence[float]) -> List[float]:
    values = [float(edge) for edge in boundaries]
    if len(values) < 2:
        raise ValueError("at least two boundary edges are required")
    if any(values[i] >= values[i + 1] for i in range(len(values) - 1)):
        raise ValueError("boundaries must be strictly increasing")
    return values


def monotonicity_violations(rates: Sequence[float]) -> int:
    """Count indices where ``rates[i] > rates[i + 1]``.

    NaN entries (for example unfillable empty buckets with no data at all)
    are ignored rather than counted as violations.
    """
    violations = 0
    previous: Optional[float] = None
    for rate in rates:
        if rate is None or isnan(rate):
            continue
        if previous is not None and rate < previous:
            violations += 1
        previous = rate
    return violations


def ece(stats: Iterable[BucketStats]) -> float:
    """Expected calibration error over non-empty buckets.

    Weighted mean of ``|empirical positive rate - mean predicted score|``
    using each bucket's sample share as the weight. Empty buckets carry no
    evidence and are excluded.
    """
    rows = [row for row in stats if row.count > 0]
    total = sum(row.count for row in rows)
    if total == 0:
        return float("nan")
    gap_sum = fsum(
        row.count * abs(row.empirical_rate - row.mean_score) for row in rows
    )
    return gap_sum / total


class CalibrationAggregator:
    """Incremental calibration aggregator with mutable bucket boundaries."""

    def __init__(self, boundaries: Sequence[float]):
        self._lock = RLock()
        self._boundaries = _validate_boundaries(boundaries)
        # sample_id -> (score, label); tuple storage keeps the rebin loop tight
        self._samples: Dict[object, Tuple[float, int]] = {}
        self._reset_buckets()

    def _reset_buckets(self) -> None:
        bucket_count = len(self._boundaries) - 1
        self._counts = [0] * bucket_count
        self._score_sums = [0.0] * bucket_count
        self._label_sums = [0.0] * bucket_count

    @property
    def boundaries(self) -> Tuple[float, ...]:
        with self._lock:
            return tuple(self._boundaries)

    @property
    def bucket_count(self) -> int:
        return len(self._boundaries) - 1

    def __len__(self) -> int:
        with self._lock:
            return len(self._samples)

    def __contains__(self, sample_id: object) -> bool:
        with self._lock:
            return sample_id in self._samples

    def bucket_index(self, score: float) -> int:
        """Return the bucket index for ``score`` under current boundaries."""
        score = float(score)
        edges = self._boundaries
        if score < edges[0] or score > edges[-1]:
            raise ValueError(
                f"score {score} is outside boundary range "
                f"[{edges[0]}, {edges[-1]}]"
            )
        index = bisect_right(edges, score) - 1
        if index == len(edges) - 1:
            index -= 1
        return index

    @staticmethod
    def _check_sample(score: float, label: int) -> Tuple[float, int]:
        score = float(score)
        label = int(label)
        if label not in (0, 1):
            raise ValueError("label must be 0 or 1")
        return score, label

    def add_sample(self, sample_id: object, score: float, label: int) -> bool:
        """Insert or replace a sample by ID.

        Returns ``True`` if an existing sample was replaced, ``False`` for a
        new insertion. Repeated IDs therefore never double-count evidence.
        """
        score, label = self._check_sample(score, label)
        with self._lock:
            previous = self._samples.get(sample_id)
            if previous is not None:
                previous_score, previous_label = previous
                old_index = self.bucket_index(previous_score)
                self._counts[old_index] -= 1
                self._score_sums[old_index] -= previous_score
                self._label_sums[old_index] -= previous_label
            new_index = self.bucket_index(score)
            self._counts[new_index] += 1
            self._score_sums[new_index] += score
            self._label_sums[new_index] += label
            self._samples[sample_id] = (score, label)
            return previous is not None

    def add_samples(
        self, rows: Iterable[Tuple[object, float, int]]
    ) -> int:
        """Upsert many samples; returns the number of replaced samples."""
        replaced = 0
        with self._lock:
            for sample_id, score, label in rows:
                if self.add_sample(sample_id, score, label):
                    replaced += 1
        return replaced

    def remove_sample(self, sample_id: object) -> bool:
        """Delete a sample by ID; returns ``False`` when the ID is unknown."""
        with self._lock:
            previous = self._samples.pop(sample_id, None)
            if previous is None:
                return False
            previous_score, _ = previous
            index = self.bucket_index(previous_score)
            self._counts[index] -= 1
            self._score_sums[index] -= previous_score
            self._label_sums[index] -= previous[1]
            return True

    def clear(self) -> None:
        with self._lock:
            self._samples.clear()
            self._reset_buckets()

    def set_boundaries(self, boundaries: Sequence[float]) -> None:
        """Change bucket edges and re-index every retained sample.

        Sample IDs, scores and labels survive the change; only the bucket
        assignment is rebuilt, including handling of newly empty buckets.
        """
        new_edges = _validate_boundaries(boundaries)
        with self._lock:
            self._boundaries = new_edges
            self._reset_buckets()
            counts = self._counts
            score_sums = self._score_sums
            label_sums = self._label_sums
            edges = new_edges
            last_bucket = len(edges) - 2
            locate = bisect_right
            for score, sample_label in self._samples.values():
                index = locate(edges, score) - 1
                if index > last_bucket:
                    index = last_bucket
                counts[index] += 1
                score_sums[index] += score
                label_sums[index] += sample_label

    @staticmethod
    def _isotonic_block_rates(
        empirical: Sequence[float], counts: Sequence[int]
    ) -> List[float]:
        """Weighted pool-adjacent-violators algorithm on non-empty buckets.

        Each non-empty bucket starts as a block with its empirical positive
        rate weighted by its sample count. Adjacent violating blocks are
        pooled until rates are non-decreasing. Returns one rate per bucket;
        empty (zero-weight) positions stay NaN and are later interpolated.
        """
        blocks: List[List[float]] = []
        for index, (rate, weight) in enumerate(zip(empirical, counts)):
            if weight == 0:
                continue
            weighted_sum = rate * weight
            total_weight = weight
            start = index
            end = index + 1
            while (
                blocks
                and blocks[-1][0] / blocks[-1][1]
                > weighted_sum / total_weight
            ):
                prior_sum, prior_weight, prior_start, _ = blocks.pop()
                weighted_sum += prior_sum
                total_weight += prior_weight
                start = int(prior_start)
            blocks.append([weighted_sum, total_weight, start, end])
        aligned: List[float] = [float("nan")] * len(empirical)
        for weighted_sum, total_weight, start, end in blocks:
            block_rate = weighted_sum / total_weight
            for member in range(int(start), int(end)):
                aligned[member] = block_rate
        return aligned

    @staticmethod
    def _fill_empty_buckets(
        observed: Mapping[int, float], bucket_count: int
    ) -> List[float]:
        """Interpolate empty buckets while preserving monotonicity.

        Observed anchors are isotonic block rates at non-empty bucket
        indices. Interior gaps use linear interpolation between neighboring
        anchors; leading/trailing gaps are filled with the nearest anchor.
        With non-decreasing anchors this output is non-decreasing.
        """
        rates = [float("nan")] * bucket_count
        anchors = sorted(observed.items())
        if not anchors:
            return rates
        first_index, first_rate = anchors[0]
        last_index, last_rate = anchors[-1]
        for index in range(first_index):
            rates[index] = first_rate
        for index in range(last_index + 1, bucket_count):
            rates[index] = last_rate
        for (left_index, left_rate), (right_index, right_rate) in zip(
            anchors, anchors[1:]
        ):
            rates[left_index] = left_rate
            gap = right_index - left_index
            for step in range(1, gap):
                fraction = step / gap
                rates[left_index + step] = (
                    left_rate + (right_rate - left_rate) * fraction
                )
        rates[last_index] = last_rate
        return rates

    def _build_stats(self) -> List[BucketStats]:
        empirical: List[float] = [float("nan")] * self.bucket_count
        for index in range(self.bucket_count):
            if self._counts[index] > 0:
                empirical[index] = (
                    self._label_sums[index] / self._counts[index]
                )
        aligned = self._isotonic_block_rates(empirical, self._counts)
        observed: Dict[int, float] = {}
        for index, count in enumerate(self._counts):
            if count > 0:
                observed[index] = aligned[index]
        calibrated = self._fill_empty_buckets(observed, self.bucket_count)

        rows: List[BucketStats] = []
        edges = self._boundaries
        for index in range(self.bucket_count):
            count = self._counts[index]
            mean_score = (
                self._score_sums[index] / count if count else float("nan")
            )
            rows.append(
                BucketStats(
                    index=index,
                    lower=edges[index],
                    upper=edges[index + 1],
                    count=count,
                    score_sum=self._score_sums[index],
                    label_sum=self._label_sums[index],
                    empirical_rate=empirical[index],
                    mean_score=mean_score,
                    calibrated_rate=calibrated[index],
                )
            )
        return rows

    def bucket_stats(self) -> List[BucketStats]:
        """Return a snapshot of per-bucket statistics.

        ``calibrated_rate`` is the monotone PAVA rate for non-empty buckets
        and an interpolated value for empty buckets.
        """
        with self._lock:
            return self._build_stats()

    def calibrated_rates(self) -> List[float]:
        """Monotone calibrated rate per bucket (one entry per bucket)."""
        with self._lock:
            return [row.calibrated_rate for row in self._build_stats()]

    def expected_calibration_error(self) -> float:
        """Weighted ECE across non-empty buckets as a fraction in [0, 1]."""
        with self._lock:
            return ece(self._build_stats())

    def monotonicity_violations(self) -> int:
        """Number of descending adjacent pairs in calibrated rates."""
        with self._lock:
            return monotonicity_violations(
                [row.calibrated_rate for row in self._build_stats()]
            )

    def snapshot(self) -> Dict[str, object]:
        """Serializable snapshot useful for logging or test assertions."""
        with self._lock:
            rows = self._build_stats()
            return {
                "boundaries": list(self._boundaries),
                "sample_count": len(self._samples),
                "buckets": [
                    {
                        "index": row.index,
                        "lower": row.lower,
                        "upper": row.upper,
                        "count": row.count,
                        "mean_score": row.mean_score,
                        "empirical_rate": row.empirical_rate,
                        "calibrated_rate": row.calibrated_rate,
                    }
                    for row in rows
                ],
                "ece": ece(rows),
                "monotonicity_violations": monotonicity_violations(
                    [row.calibrated_rate for row in rows]
                ),
            }
