"""Streaming covariance accumulator with arbitrary-order merges."""

from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence

from ._state import (
    KahanSum,
    PairStats,
    UniStats,
    is_missing,
    merge_pair,
    merge_uni,
)

PAIRWISE = "pairwise"
LISTWISE = "listwise"
_POLICIES = (PAIRWISE, LISTWISE)


class CovarianceAccumulator:
    """Online mean / variance / covariance over ``k`` variables.

    Parameters
    ----------
    k:
        Number of variables.
    nan_policy:
        ``"pairwise"`` uses every jointly observed row per variable pair;
        ``"listwise"`` drops a whole row when any entry is missing.
    offsets:
        Optional reference levels per variable. Supplying the approximate
        mean keeps precision high when raw values have a huge offset. When
        omitted the first observed value of each variable becomes its
        origin automatically.
    """

    def __init__(
        self,
        k: int,
        nan_policy: str = PAIRWISE,
        offsets: Optional[Sequence[float]] = None,
    ) -> None:
        if not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer")
        if nan_policy not in _POLICIES:
            raise ValueError(f"nan_policy must be one of {_POLICIES}")
        if offsets is not None and len(offsets) != k:
            raise ValueError("offsets must have length k")
        self.k = k
        self.nan_policy = nan_policy
        self._rows = 0
        self._missing = [0] * k
        self._origins_fixed = offsets is not None
        origins = list(offsets) if offsets is not None else [0.0] * k
        self._uni = [UniStats.empty(o) for o in origins]
        self._pairs: dict[tuple[int, int], PairStats] = {}
        for i in range(k):
            for j in range(i + 1, k):
                self._pairs[(i, j)] = PairStats.empty(origins[i], origins[j])

    # ------------------------------------------------------------------ #
    # Ingestion
    # ------------------------------------------------------------------ #
    def _ensure_origin(self, index: int, value: float) -> None:
        if not self._origins_fixed and self._uni[index].n == 0:
            origin = float(value)
            self._uni[index].origin = origin
            for (a, b), track in self._pairs.items():
                if a == index:
                    track.origin_a = origin
                elif b == index:
                    track.origin_b = origin

    def update(self, row: Sequence) -> "CovarianceAccumulator":
        """Incorporate one observation row; ``None`` or ``NaN`` = missing."""
        if len(row) != self.k:
            raise ValueError(f"row must have length {self.k}")
        values: list[Optional[float]] = []
        for value in row:
            if is_missing(value):
                values.append(None)
                continue
            number = float(value)
            if not math.isfinite(number):
                raise ValueError("only finite values or missing are accepted")
            values.append(number)

        self._rows += 1
        observed = [i for i, v in enumerate(values) if v is not None]
        for i in range(self.k):
            if values[i] is None:
                self._missing[i] += 1

        if self.nan_policy == LISTWISE and len(observed) < self.k:
            return self

        for i in observed:
            self._ensure_origin(i, values[i])
        for i in observed:
            self._uni[i].update(values[i] - self._uni[i].origin)
        for pos, i in enumerate(observed):
            for j in observed[pos + 1:]:
                track = self._pairs[(i, j)]
                track.update(
                    values[i] - track.origin_a,
                    values[j] - track.origin_b,
                )
        return self

    def update_many(self, rows: Iterable[Sequence]) -> "CovarianceAccumulator":
        for row in rows:
            self.update(row)
        return self

    # ------------------------------------------------------------------ #
    # Merging
    # ------------------------------------------------------------------ #
    def merge(self, other: "CovarianceAccumulator") -> "CovarianceAccumulator":
        """Return a new accumulator combining ``self`` and ``other``.

        Neither input is mutated. Repeated merges in any tree order produce
        the same state up to floating-point rounding (well below 1e-8).
        """
        self._check_compatible(other)
        result = self._empty_like()
        result._rows = self._rows + other._rows
        result._missing = [a + b for a, b in zip(self._missing, other._missing)]
        for i in range(self.k):
            result._uni[i] = merge_uni(self._uni[i], other._uni[i])
        for key, track_a in self._pairs.items():
            result._pairs[key] = merge_pair(track_a, other._pairs[key])
        return result

    def _check_compatible(self, other: "CovarianceAccumulator") -> None:
        if not isinstance(other, CovarianceAccumulator):
            raise TypeError("other must be a CovarianceAccumulator")
        if other.k != self.k:
            raise ValueError("accumulators must have the same k")
        if other.nan_policy != self.nan_policy:
            raise ValueError("accumulators must use the same nan_policy")

    def _empty_like(self) -> "CovarianceAccumulator":
        offsets = [track.origin for track in self._uni]
        return CovarianceAccumulator(self.k, self.nan_policy, offsets)

    def __add__(self, other: "CovarianceAccumulator") -> "CovarianceAccumulator":
        return self.merge(other)

    # ------------------------------------------------------------------ #
    # Counts and locations
    # ------------------------------------------------------------------ #
    @property
    def rows(self) -> int:
        """Total rows ingested, including fully or partially missing ones."""
        return self._rows

    def count(self, i: int) -> int:
        """Number of non-missing observations for variable ``i``."""
        return self._uni[i].n

    def missing_count(self, i: int) -> int:
        self._check_index(i)
        return self._missing[i]

    def pair_count(self, i: int, j: int) -> int:
        a, b = self._ordered(i, j)
        return self._pairs[(a, b)].n

    def mean(self, i: int) -> float:
        track = self._uni[i]
        if track.n == 0:
            return math.nan
        return track.origin + track.mean

    def means(self) -> list[float]:
        return [self.mean(i) for i in range(self.k)]

    # ------------------------------------------------------------------ #
    # Dispersion
    # ------------------------------------------------------------------ #
    def variance(self, i: int, ddof: int = 1) -> float:
        track = self._uni[i]
        if track.n <= ddof:
            return math.nan
        m2 = track.m2.value()
        noise = 1e-14 * track.n * max(1.0, abs(track.mean) ** 2)
        if m2 <= noise:
            return 0.0
        return m2 / (track.n - ddof)

    def std(self, i: int, ddof: int = 1) -> float:
        value = self.variance(i, ddof)
        return math.sqrt(value) if not math.isnan(value) else math.nan

    def covariance(self, i: int, j: int, ddof: int = 1) -> float:
        if i == j:
            return self.variance(i, ddof)
        a, b = self._ordered(i, j)
        track = self._pairs[(a, b)]
        if track.n <= ddof:
            return math.nan
        return track.com.value() / (track.n - ddof)

    def correlation(self, i: int, j: int) -> float:
        if i == j:
            return 1.0 if self._uni[i].n > 0 else math.nan
        a, b = self._ordered(i, j)
        track = self._pairs[(a, b)]
        if track.n < 2:
            return math.nan
        sxx = track.m2_a.value()
        syy = track.m2_b.value()
        scale_a = track.n * abs(track.mean_a) ** 2
        scale_b = track.n * abs(track.mean_b) ** 2
        if sxx <= 1e-14 * max(1.0, scale_a) or syy <= 1e-14 * max(1.0, scale_b):
            return math.nan
        denom = sxx * syy
        clipped = max(-1.0, min(1.0, track.com.value() / math.sqrt(denom)))
        return clipped

    def covariance_matrix(self, ddof: int = 1) -> list[list[float]]:
        return [
            [self.covariance(i, j, ddof) for j in range(self.k)]
            for i in range(self.k)
        ]

    def correlation_matrix(self) -> list[list[float]]:
        return [
            [self.correlation(i, j) for j in range(self.k)]
            for i in range(self.k)
        ]

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict:
        return {
            "k": self.k,
            "nan_policy": self.nan_policy,
            "rows": self._rows,
            "missing": list(self._missing),
            "origins_fixed": self._origins_fixed,
            "uni": [
                {
                    "n": t.n,
                    "origin": t.origin,
                    "mean": t.mean,
                    "m2": t.m2.to_dict(),
                }
                for t in self._uni
            ],
            "pairs": [
                {
                    "i": key[0],
                    "j": key[1],
                    "n": t.n,
                    "origin_a": t.origin_a,
                    "origin_b": t.origin_b,
                    "mean_a": t.mean_a,
                    "mean_b": t.mean_b,
                    "m2_a": t.m2_a.to_dict(),
                    "m2_b": t.m2_b.to_dict(),
                    "com": t.com.to_dict(),
                }
                for key, t in self._pairs.items()
            ],
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "CovarianceAccumulator":
        acc = cls.__new__(cls)
        acc.k = payload["k"]
        acc.nan_policy = payload["nan_policy"]
        acc._rows = payload["rows"]
        acc._missing = list(payload["missing"])
        acc._origins_fixed = payload["origins_fixed"]
        acc._uni = []
        for item in payload["uni"]:
            acc._uni.append(
                UniStats(
                    item["n"],
                    item["origin"],
                    item["mean"],
                    KahanSum.from_dict(item["m2"]),
                )
            )
        acc._pairs = {}
        for item in payload["pairs"]:
            acc._pairs[(item["i"], item["j"])] = PairStats(
                item["n"],
                item["origin_a"],
                item["origin_b"],
                item["mean_a"],
                item["mean_b"],
                KahanSum.from_dict(item["m2_a"]),
                KahanSum.from_dict(item["m2_b"]),
                KahanSum.from_dict(item["com"]),
            )
        return acc

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _check_index(self, index: int) -> None:
        if not 0 <= index < self.k:
            raise IndexError(f"variable index {index} out of range")

    def _ordered(self, i: int, j: int) -> tuple[int, int]:
        self._check_index(i)
        self._check_index(j)
        return (i, j) if i < j else (j, i)


def merge(
    first: CovarianceAccumulator, *others: CovarianceAccumulator
) -> CovarianceAccumulator:
    """Merge several accumulators left to right without mutating inputs."""
    result = first
    for other in others:
        result = result.merge(other)
    return result

