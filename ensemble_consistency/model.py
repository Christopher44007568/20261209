"""Public data types for deterministic ensemble aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence


class SubmissionStatus(str, Enum):
    """Result of ingesting one report."""

    ACCEPTED = "accepted"
    DUPLICATE = "duplicate"
    CONFLICT_IGNORED = "conflict_ignored"
    STALE = "stale"
    UNKNOWN_MEMBER = "unknown_member"


class CompletionStatus(str, Enum):
    """How many active members have delivered a report."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    EMPTY = "empty"


class ConsistencyStatus(str, Enum):
    """Interpretation of the cross-member consistency score."""

    UNANIMOUS = "unanimous"
    CONSISTENT = "consistent"
    DIVERGENT = "divergent"
    INSUFFICIENT = "insufficient"


@dataclass(frozen=True, slots=True)
class SubmissionResult:
    """Idempotent outcome returned by :meth:`EnsembleAggregator.submit`."""

    status: SubmissionStatus
    member_id: str
    version: int
    current_version: int | None
    accepted: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "member_id": self.member_id,
            "version": self.version,
            "current_version": self.current_version,
            "accepted": self.accepted,
        }


@dataclass(frozen=True, slots=True)
class MemberSnapshot:
    """A single member's winning report at snapshot time."""

    member_id: str
    version: int
    abstain: bool
    probabilities: tuple[float, ...] | None

    def to_dict(self, labels: Sequence[str]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "version": self.version,
            "abstain": self.abstain,
        }
        if self.probabilities is not None:
            payload["probabilities"] = {
                label: _rounded(probability)
                for label, probability in zip(labels, self.probabilities, strict=True)
            }
        return payload


@dataclass(frozen=True, slots=True)
class EnsembleSnapshot:
    """Reproducible, immutable aggregation result."""

    labels: tuple[str, ...]
    active_members: tuple[str, ...]
    members: tuple[MemberSnapshot, ...]
    missing_members: tuple[str, ...]
    reported_count: int
    abstained_count: int
    participating_count: int
    completion_status: CompletionStatus
    deadline_exhausted: bool
    consistency_status: ConsistencyStatus
    consistency_score: float | None
    consistency_threshold: float
    mean_total_variation: float | None
    normalized_js_divergence: float | None
    top_label: str | None
    top_probability: float | None
    probabilities: tuple[float, ...] | None
    abstention_rate: float
    version_skew: bool

    @property
    def version_map(self) -> dict[str, int]:
        return {member.member_id: member.version for member in self.members}

    @property
    def coverage(self) -> float:
        if not self.active_members:
            return 1.0
        return self.reported_count / len(self.active_members)

    def to_dict(self) -> dict[str, Any]:
        probabilities: dict[str, float] | None = None
        if self.probabilities is not None:
            probabilities = {
                label: probability
                for label, probability in zip(
                    self.labels, self.probabilities, strict=True
                )
            }
        return {
            "completion_status": self.completion_status.value,
            "deadline_exhausted": self.deadline_exhausted,
            "member_summary": {
                "active": len(self.active_members),
                "reported": self.reported_count,
                "participating": self.participating_count,
                "abstained": self.abstained_count,
                "missing": list(self.missing_members),
                "coverage": _rounded(self.coverage),
                "version_skew": self.version_skew,
            },
            "versions": self.version_map,
            "consensus": {
                "status": self.consistency_status.value,
                "score": _optional_rounded(self.consistency_score),
                "threshold": _rounded(self.consistency_threshold),
                "top_label": self.top_label,
                "top_probability": _optional_rounded(self.top_probability),
            },
            "divergence": {
                "normalized_js": _optional_rounded(self.normalized_js_divergence),
                "mean_total_variation": _optional_rounded(
                    self.mean_total_variation
                ),
            },
            "probabilities": (
                None
                if probabilities is None
                else {
                    label: _rounded(value)
                    for label, value in probabilities.items()
                }
            ),
            "abstention_rate": _rounded(self.abstention_rate),
            "members": {
                member.member_id: member.to_dict(self.labels)
                for member in self.members
            },
        }


def _rounded(value: float) -> float:
    rounded = round(value, 12)
    return 0.0 if rounded == 0.0 else rounded


def _optional_rounded(value: float | None) -> float | None:
    return None if value is None else _rounded(value)
