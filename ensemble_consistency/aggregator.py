"""Thread-safe deterministic ensemble aggregator."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any

from .metrics import (
    consistency_status,
    mean_probabilities,
    mean_total_variation,
    normalized_js_divergence,
)
from .model import (
    CompletionStatus,
    EnsembleSnapshot,
    MemberSnapshot,
    SubmissionResult,
    SubmissionStatus,
)


@dataclass(frozen=True, slots=True)
class _WinningReport:
    version: int
    abstain: bool
    probabilities: tuple[float, ...] | None
    digest: bytes


class EnsembleAggregator:
    """Aggregate one winning report per active member.

    Each member retains only its highest observed version.  A lower-version
    report is rejected even if it arrives after newer data.  Conflicting
    payloads at the same version are resolved by the lexicographically smallest
    SHA-256 payload digest, which makes the final state independent of arrival
    order.  Exact duplicates are true no-ops.
    """

    def __init__(
        self,
        member_ids: Sequence[str],
        labels: Sequence[str],
        *,
        consistency_threshold: float = 0.8,
    ) -> None:
        active = _validated_names(member_ids, "member id")
        canonical_labels = _validated_names(labels, "label")
        if not canonical_labels:
            raise ValueError("labels must contain at least one value")
        if isinstance(consistency_threshold, bool) or not isinstance(
            consistency_threshold, (int, float)
        ):
            raise TypeError("consistency_threshold must be a number")
        threshold = float(consistency_threshold)
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("consistency_threshold must be in [0, 1]")

        self._active_members = tuple(sorted(active))
        self._active_set = frozenset(active)
        self._labels = tuple(sorted(canonical_labels))
        self._threshold = threshold
        self._states: dict[str, _WinningReport] = {}
        self._condition = threading.Condition(threading.RLock())

    @property
    def labels(self) -> tuple[str, ...]:
        return self._labels

    @property
    def active_members(self) -> tuple[str, ...]:
        return self._active_members

    @property
    def retained_report_count(self) -> int:
        """Persistent report count; never exceeds active member count."""

        with self._condition:
            return len(self._states)

    def submit(
        self,
        member_id: str,
        version: int,
        probabilities: Mapping[str, float] | Sequence[float] | None = None,
        *,
        abstain: bool = False,
    ) -> SubmissionResult:
        """Ingest a report idempotently and return its deterministic outcome."""

        if not isinstance(member_id, str) or not member_id:
            raise ValueError("member_id must be a non-empty string")
        if isinstance(version, bool) or not isinstance(version, int):
            raise TypeError("version must be an integer")
        if version < 0:
            raise ValueError("version must be non-negative")
        if member_id not in self._active_set:
            return SubmissionResult(
                SubmissionStatus.UNKNOWN_MEMBER,
                member_id,
                version,
                None,
                False,
            )

        vector = self._canonical_probabilities(probabilities, abstain)
        digest = self._payload_digest(member_id, version, abstain, vector)
        incoming = _WinningReport(version, abstain, vector, digest)

        with self._condition:
            current = self._states.get(member_id)
            if current is None:
                self._states[member_id] = incoming
                self._condition.notify_all()
                return SubmissionResult(
                    SubmissionStatus.ACCEPTED,
                    member_id,
                    version,
                    version,
                    True,
                )
            if version < current.version:
                return SubmissionResult(
                    SubmissionStatus.STALE,
                    member_id,
                    version,
                    current.version,
                    False,
                )
            if version == current.version:
                if digest == current.digest:
                    return SubmissionResult(
                        SubmissionStatus.DUPLICATE,
                        member_id,
                        version,
                        current.version,
                        False,
                    )
                if digest < current.digest:
                    self._states[member_id] = incoming
                    return SubmissionResult(
                        SubmissionStatus.ACCEPTED,
                        member_id,
                        version,
                        version,
                        True,
                    )
                return SubmissionResult(
                    SubmissionStatus.CONFLICT_IGNORED,
                    member_id,
                    version,
                    current.version,
                    False,
                )

            self._states[member_id] = incoming
            self._condition.notify_all()
            return SubmissionResult(
                SubmissionStatus.ACCEPTED,
                member_id,
                version,
                version,
                True,
            )

    ingest = submit
    add_report = submit

    def snapshot(
        self,
        *,
        deadline: float | None = None,
        wait_seconds: float | None = None,
    ) -> EnsembleSnapshot:
        """Build an immutable snapshot.

        ``deadline`` is absolute time from :func:`time.monotonic`.  Alternatively
        pass a non-negative relative ``wait_seconds``.  Waiting ends as soon as
        every active member has reported, or when the deadline expires.
        """

        if deadline is not None and wait_seconds is not None:
            raise ValueError("pass either deadline or wait_seconds, not both")
        if wait_seconds is not None:
            if isinstance(wait_seconds, bool) or not isinstance(
                wait_seconds, (int, float)
            ):
                raise TypeError("wait_seconds must be a number")
            if not math.isfinite(wait_seconds) or wait_seconds < 0:
                raise ValueError("wait_seconds must be finite and non-negative")
            deadline = time.monotonic() + wait_seconds
        elif deadline is not None:
            if isinstance(deadline, bool) or not isinstance(
                deadline, (int, float)
            ):
                raise TypeError("deadline must be a number")
            if not math.isfinite(deadline):
                raise ValueError("deadline must be finite")

        timed_out = False
        with self._condition:
            if deadline is not None:
                while len(self._states) < len(self._active_members):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        timed_out = True
                        break
                    self._condition.wait(remaining)
                if len(self._states) == len(self._active_members):
                    timed_out = False
            retained = tuple(sorted(self._states.items()))

        return self._build_snapshot(retained, timed_out)

    aggregate = snapshot
    finalize = snapshot

    def reset(self) -> None:
        """Drop retained reports while preserving active membership."""

        with self._condition:
            self._states.clear()
            self._condition.notify_all()

    def _canonical_probabilities(
        self,
        probabilities: Mapping[str, float] | Sequence[float] | None,
        abstain: bool,
    ) -> tuple[float, ...] | None:
        if abstain:
            if probabilities is not None and len(probabilities) > 0:
                raise ValueError("abstaining reports must not carry probabilities")
            return None
        if probabilities is None:
            raise ValueError("non-abstaining reports require probabilities")

        if isinstance(probabilities, Mapping):
            if set(probabilities) != set(self._labels):
                raise ValueError("probability labels must match ensemble labels")
            values = [probabilities[label] for label in self._labels]
        elif isinstance(probabilities, Sequence) and not isinstance(
            probabilities, (str, bytes)
        ):
            if len(probabilities) != len(self._labels):
                raise ValueError("probability vector length must match labels")
            values = list(probabilities)
        else:
            raise TypeError("probabilities must be a mapping or numeric sequence")

        checked: list[float] = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError("probabilities must contain real numbers")
            numeric = float(value)
            if not math.isfinite(numeric) or numeric < 0.0:
                raise ValueError("probabilities must be finite and non-negative")
            checked.append(numeric)
        total = math.fsum(checked)
        if total <= 0.0 or not math.isfinite(total):
            raise ValueError("probabilities must have a positive finite sum")
        return tuple(value / total for value in checked)

    def _payload_digest(
        self,
        member_id: str,
        version: int,
        abstain: bool,
        probabilities: tuple[float, ...] | None,
    ) -> bytes:
        tokens: list[Any] = [member_id, version, abstain]
        if probabilities is not None:
            tokens.append(tuple(value.hex() for value in probabilities))
        payload = json.dumps(
            tokens, ensure_ascii=True, separators=(",", ":"), sort_keys=True
        ).encode("ascii")
        return hashlib.sha256(payload).digest()

    def _build_snapshot(
        self,
        retained: tuple[tuple[str, _WinningReport], ...],
        deadline_exhausted: bool,
    ) -> EnsembleSnapshot:
        members = tuple(
            MemberSnapshot(
                member_id=member_id,
                version=report.version,
                abstain=report.abstain,
                probabilities=report.probabilities,
            )
            for member_id, report in retained
        )
        reported_ids = {member.member_id for member in members}
        missing = tuple(
            member_id
            for member_id in self._active_members
            if member_id not in reported_ids
        )
        participating = tuple(
            member.probabilities
            for member in members
            if member.probabilities is not None
        )
        abstained_count = sum(member.abstain for member in members)
        probability_count = len(participating)

        probabilities: tuple[float, ...] | None = None
        total_variation: float | None = None
        js_divergence: float | None = None
        top_label: str | None = None
        top_probability: float | None = None
        if probability_count:
            mean = mean_probabilities(participating, len(self._labels))
            probabilities = mean
            top_index = max(
                range(len(self._labels)),
                key=lambda index: (mean[index], -index),
            )
            top_label = self._labels[top_index]
            top_probability = mean[top_index]
            if probability_count >= 2:
                total_variation = mean_total_variation(participating, mean)
                js_divergence = normalized_js_divergence(participating, mean)

        if probability_count >= 2:
            score = max(0.0, min(1.0, 1.0 - total_variation))
        else:
            score = None
        consensus = consistency_status(
            probability_count, total_variation, self._threshold
        )

        if not retained:
            completion = CompletionStatus.EMPTY
        elif missing:
            completion = CompletionStatus.PARTIAL
        else:
            completion = CompletionStatus.COMPLETE

        versions = {member.version for member in members}
        return EnsembleSnapshot(
            labels=self._labels,
            active_members=self._active_members,
            members=members,
            missing_members=missing,
            reported_count=len(members),
            abstained_count=abstained_count,
            participating_count=probability_count,
            completion_status=completion,
            deadline_exhausted=deadline_exhausted,
            consistency_status=consensus,
            consistency_score=score,
            consistency_threshold=self._threshold,
            mean_total_variation=total_variation,
            normalized_js_divergence=js_divergence,
            top_label=top_label,
            top_probability=top_probability,
            probabilities=probabilities,
            abstention_rate=(
                abstained_count / len(members) if members else 0.0
            ),
            version_skew=len(versions) > 1,
        )


ConsensusAggregator = EnsembleAggregator


def _validated_names(values: Sequence[str], what: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{what}s must be a sequence, not a single string")
    names = tuple(values)
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"{what}s must be non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError(f"{what}s must be unique")
    return names
