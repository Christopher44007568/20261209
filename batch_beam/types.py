"""Core data types shared by the baseline and batched executors."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Beam:
    """A single hypothesis.

    ``score`` is the cumulative log-probability produced by
    :func:`batch_beam.search.log_softmax`; ``finished`` beams emitted EOS and
    are never expanded again.
    """

    tokens: tuple[int, ...]
    score: float
    finished: bool = False


@dataclass(frozen=True, slots=True)
class Request:
    """One beam-search request.

    ``request_id`` may be any hashable value and does not need to be sorted or
    contiguous; results are always keyed by the original id.
    """

    request_id: object
    prompt: tuple[int, ...]
    beam_width: int
    max_new_tokens: int
    eos_token_id: int | None = None

    def __post_init__(self) -> None:
        if self.beam_width <= 0:
            raise ValueError("beam_width must be positive")
        if self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")


@dataclass(frozen=True, slots=True)
class BeamResult:
    """Final hypotheses for one request.

    ``sequences[k]`` and ``scores[k]`` are aligned; both are ordered by
    descending score with a deterministic lexicographic tie-break.
    """

    request_id: object
    sequences: tuple[tuple[int, ...], ...]
    scores: tuple[float, ...]
