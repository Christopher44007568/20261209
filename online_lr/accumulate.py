"""Compensated summation primitives.

Neumaier summation keeps a running total plus a correction term that
captures the rounding error lost when adding numbers of very different
magnitude.  It is used for every online sufficient-statistic accumulator so
that long streams do not lose precision relative to a one-shot batch fit.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CompensatedSum:
    """Scalar Neumaier compensated accumulator."""

    total: float = 0.0
    correction: float = 0.0

    def add(self, value: float) -> None:
        total = self.total + value
        if abs(self.total) >= abs(value):
            self.correction += (self.total - total) + value
        else:
            self.correction += (value - total) + self.total
        self.total = total

    def value(self) -> float:
        return self.total + self.correction

    def to_dict(self) -> dict:
        return {"total": self.total, "correction": self.correction}

    @classmethod
    def from_dict(cls, data: dict) -> "CompensatedSum":
        return cls(total=float(data["total"]), correction=float(data["correction"]))


def neumaier_sum(values) -> float:
    """Return the compensated sum of an iterable of floats."""
    acc = CompensatedSum()
    for value in values:
        acc.add(float(value))
    return acc.value()
