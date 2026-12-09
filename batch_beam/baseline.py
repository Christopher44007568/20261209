"""Single-request reference beam search.

Every expansion triggers one scorer invocation per live beam, which is the
naive baseline the batched executor is compared against.
"""

from __future__ import annotations

from batch_beam.scorer import Scorer
from batch_beam.search import expand_and_prune, finalize
from batch_beam.types import Beam, BeamResult, Request


def _as_tuple(prompt: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    return tuple(prompt)


class BaselineBeamSearch:
    def __init__(self, scorer: Scorer) -> None:
        self.scorer = scorer

    def search(self, request: Request) -> BeamResult:
        """Run one request, scoring each beam independently."""

        prompt = _as_tuple(request.prompt)
        beams: list[Beam] = [Beam(tokens=prompt, score=0.0)]
        for _ in range(request.max_new_tokens):
            live = [beam for beam in beams if not beam.finished]
            if not live:
                break
            logits_per_beam = [
                self.scorer.score_single(beam.tokens) for beam in live
            ]
            beams = expand_and_prune(
                live,
                logits_per_beam,
                request.beam_width,
                request.eos_token_id,
            )

        sequences, scores = finalize(beams, request.beam_width)
        return BeamResult(request.request_id, sequences, scores)

    def run_all(
        self, requests: list[Request]
    ) -> dict[object, BeamResult]:
        """Process requests sequentially, one scorer call per beam per step."""

        results: dict[object, BeamResult] = {}
        for request in requests:
            results[request.request_id] = self.search(request)
        return results
