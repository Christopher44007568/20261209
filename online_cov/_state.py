"""Numeric primitives: compensated summation and low-level moment tracks."""

from __future__ import annotations

import math
from dataclasses import dataclass


class KahanSum:
    """Compensated summation; merging two instances is associative up to
    machine rounding because the carried corrections are preserved."""

    __slots__ = ("s", "c")

    def __init__(self, s: float = 0.0, c: float = 0.0) -> None:
        self.s = float(s)
        self.c = float(c)

    def add(self, x: float) -> None:
        y = x - self.c
        t = self.s + y
        self.c = (t - self.s) - y
        self.s = t

    def value(self) -> float:
        return self.s

    def to_dict(self) -> dict:
        return {"s": self.s, "c": self.c}

    @classmethod
    def from_dict(cls, d: dict) -> "KahanSum":
        return cls(d["s"], d["c"])


def add_compensated(target: KahanSum, source: KahanSum) -> None:
    """Fold another compensated sum into ``target``."""
    target.add(source.s)
    target.add(source.c)


@dataclass(slots=True)
class UniStats:
    """Welford track for one variable: mean of (x - origin) and M2."""

    n: int
    origin: float
    mean: float
    m2: KahanSum

    @classmethod
    def empty(cls, origin: float) -> "UniStats":
        return cls(0, origin, 0.0, KahanSum())

    def update(self, centered: float) -> None:
        self.n += 1
        delta = centered - self.mean
        self.mean += delta / self.n
        delta2 = centered - self.mean
        self.m2.add(delta * delta2)

    def rebase(self, origin: float) -> None:
        """Shift the reference origin; M2 is translation invariant."""
        if origin != self.origin:
            self.mean += self.origin - origin
            self.origin = origin


@dataclass(slots=True)
class PairStats:
    """Welford track for one variable pair over jointly observed rows."""

    n: int
    origin_a: float
    origin_b: float
    mean_a: float
    mean_b: float
    m2_a: KahanSum
    m2_b: KahanSum
    com: KahanSum

    @classmethod
    def empty(cls, origin_a: float, origin_b: float) -> "PairStats":
        return cls(0, origin_a, origin_b, 0.0, 0.0,
                   KahanSum(), KahanSum(), KahanSum())

    def update(self, centered_a: float, centered_b: float) -> None:
        self.n += 1
        da = centered_a - self.mean_a
        db = centered_b - self.mean_b
        self.mean_a += da / self.n
        self.mean_b += db / self.n
        da2 = centered_a - self.mean_a
        db2 = centered_b - self.mean_b
        self.m2_a.add(da * da2)
        self.m2_b.add(db * db2)
        self.com.add(da * db2)

    def rebase(self, origin_a: float, origin_b: float) -> None:
        if origin_a != self.origin_a:
            self.mean_a += self.origin_a - origin_a
            self.origin_a = origin_a
        if origin_b != self.origin_b:
            self.mean_b += self.origin_b - origin_b
            self.origin_b = origin_b


def merge_uni(a: UniStats, b: UniStats) -> UniStats:
    """Parallel Welford combination for two univariate tracks."""
    if a.n == 0:
        return UniStats(b.n, b.origin, b.mean,
                        KahanSum(b.m2.s, b.m2.c))
    if b.n == 0:
        return UniStats(a.n, a.origin, a.mean,
                        KahanSum(a.m2.s, a.m2.c))
    b.rebase(a.origin)
    n_total = a.n + b.n
    delta = b.mean - a.mean
    mean = a.mean + (b.n / n_total) * delta
    m2 = KahanSum(a.m2.s, a.m2.c)
    add_compensated(m2, b.m2)
    m2.add(delta * delta * (a.n * b.n / n_total))
    return UniStats(n_total, a.origin, mean, m2)


def merge_pair(a: PairStats, b: PairStats) -> PairStats:
    """Parallel Welford combination for two bivariate tracks."""
    if a.n == 0:
        return PairStats(b.n, b.origin_a, b.origin_b, b.mean_a, b.mean_b,
                         KahanSum(b.m2_a.s, b.m2_a.c),
                         KahanSum(b.m2_b.s, b.m2_b.c),
                         KahanSum(b.com.s, b.com.c))
    if b.n == 0:
        return PairStats(a.n, a.origin_a, a.origin_b, a.mean_a, a.mean_b,
                         KahanSum(a.m2_a.s, a.m2_a.c),
                         KahanSum(a.m2_b.s, a.m2_b.c),
                         KahanSum(a.com.s, a.com.c))
    b.rebase(a.origin_a, a.origin_b)
    n_total = a.n + b.n
    da = b.mean_a - a.mean_a
    db = b.mean_b - a.mean_b
    weight = a.n * b.n / n_total
    mean_a = a.mean_a + (b.n / n_total) * da
    mean_b = a.mean_b + (b.n / n_total) * db
    m2_a = KahanSum(a.m2_a.s, a.m2_a.c)
    m2_b = KahanSum(a.m2_b.s, a.m2_b.c)
    com = KahanSum(a.com.s, a.com.c)
    add_compensated(m2_a, b.m2_a)
    add_compensated(m2_b, b.m2_b)
    add_compensated(com, b.com)
    m2_a.add(da * da * weight)
    m2_b.add(db * db * weight)
    com.add(da * db * weight)
    return PairStats(n_total, a.origin_a, a.origin_b, mean_a, mean_b,
                     m2_a, m2_b, com)


def is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))

