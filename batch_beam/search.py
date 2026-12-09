"""Shared beam-search primitives.

Both the single-request baseline and the batched executor call exactly these
functions, so their pruned hypotheses and tie-breaking are guaranteed to be
identical for identical scorer output.
"""

from __future__ import annotations

import heapq
import math

from batch_beam.types import Beam


def log_softmax(logits: list[float] | tuple[float, ...]) -> list[float]:
    """Numerically stable log-softmax using compensated summation.

    The computation is deterministic and branch-free with respect to the
    vocabulary order, so callers get bit-for-bit identical probabilities.
    """

    peak = max(logits)
    exps = [math.exp(value - peak) for value in logits]
    normaliser = math.log(math.fsum(exps))
    return [value - peak - normaliser for value in logits]


def _heap_item(candidate: Beam) -> tuple[float, tuple[int, ...], bool]:
    # ``heapq`` is a min-heap; the smallest item is the candidate with the
    # lowest score (largest ``-score``) and then the largest token tuple.
    return (-candidate.score, candidate.tokens, candidate.finished)


def _push_top_k(
    heap: list[tuple[float, tuple[int, ...], bool]],
    candidate: Beam,
    beam_width: int,
) -> None:
    item = _heap_item(candidate)
    if len(heap) < beam_width:
        heapq.heappush(heap, item)
    elif item < heap[0]:
        heapq.heapreplace(heap, item)


def _offer_top_k(
    heap: list[tuple[float, tuple[int, ...], bool]],
    base_tokens: tuple[int, ...],
    token_id: int,
    score: float,
    finished: bool,
    beam_width: int,
) -> None:
    """Stream a candidate into the bounded heap without eager tuple churn.

    The extended token tuple is only materialised when the candidate actually
    displaces the current worst item, so vocabulary-sized eviction traffic
    never allocates.
    """

    neg_score = -score
    if len(heap) < beam_width:
        tokens = base_tokens + (token_id,)
        heapq.heappush(heap, (neg_score, tokens, finished))
        return
    if neg_score < heap[0][0] or (
        neg_score == heap[0][0]
        and base_tokens + (token_id,) < heap[0][1]
    ):
        tokens = base_tokens + (token_id,)
        heapq.heapreplace(heap, (neg_score, tokens, finished))


def expand_and_prune(
    beams: list[Beam],
    logits_per_beam: list[list[float]],
    beam_width: int,
    eos_token_id: int | None,
) -> list[Beam]:
    """Expand every live beam over the vocabulary and keep the top ``beam_width``.

    ``logits_per_beam[i]`` is the raw scorer output for ``beams[i]``.  Finished
    beams are carried forward untouched and compete with the new candidates.
    """

    if len(beams) != len(logits_per_beam):
        raise ValueError("one logits row is required per beam")

    heap: list[tuple[float, tuple[int, ...], bool]] = []
    for beam, logits in zip(beams, logits_per_beam):
        if beam.finished:
            _push_top_k(heap, beam, beam_width)
            continue
        log_probs = log_softmax(logits)
        for token_id, log_prob in enumerate(log_probs):
            _offer_top_k(
                heap,
                beam.tokens,
                token_id,
                beam.score + log_prob,
                token_id == eos_token_id,
                beam_width,
            )

    ordered = sorted(heap)
    return [
        Beam(tokens=tokens, score=-neg_score, finished=finished)
        for neg_score, tokens, finished in ordered
    ]


def finalize(
    beams: list[Beam], beam_width: int
) -> tuple[tuple[tuple[int, ...], ...], tuple[float, ...]]:
    """Return the top ``beam_width`` hypotheses as aligned (sequences, scores)."""

    heap: list[tuple[float, tuple[int, ...], bool]] = []
    for beam in beams:
        _push_top_k(heap, beam, beam_width)
    ranked = [
        Beam(tokens=tokens, score=-neg_score, finished=finished)
        for neg_score, tokens, finished in sorted(heap)
    ]
    sequences = tuple(beam.tokens for beam in ranked)
    scores = tuple(beam.score for beam in ranked)
    return sequences, scores
