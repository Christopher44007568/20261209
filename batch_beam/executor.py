"""Batched beam-search executor.

The batch is split into *waves* of at most ``max_active_requests`` requests.
Inside a wave every active beam of every request is gathered into a single
:meth:`Scorer.score_many` call per step (optionally split into micro-batches),
then rows are sliced back to their owning request and pruned with the same
primitives as :class:`~batch_beam.baseline.BaselineBeamSearch`.

Waves bound peak memory: only the beams of one wave are ever resident, while
per-step batching still amortises the scorer's fixed dispatch cost.  Waves do
not change any hypothesis, so results are identical for any wave size.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from threading import Event
from typing import Union

from batch_beam.scorer import Scorer
from batch_beam.search import expand_and_prune, finalize
from batch_beam.types import Beam, BeamResult, Request

CancelCheck = Union[Callable[[object], bool], "CancelToken", None]


class CancelToken:
    """Thread-safe cancellation handle, usable directly as a cancel check.

    Pass an instance to :meth:`BatchBeamSearch.run_all` and call
    :meth:`cancel` from any thread; the executor observes it at step
    boundaries so a request is never cancelled mid-extension.
    """

    def __init__(
        self, cancelled_ids: set[object] | frozenset[object] | None = None
    ) -> None:
        self._event = Event()
        self._cancelled_ids: set[object] = set(cancelled_ids or ())

    def cancel(self, request_id: object | None = None) -> None:
        """Cancel one id, or the whole batch when ``request_id`` is None."""

        if request_id is None:
            self._event.set()
        else:
            self._cancelled_ids.add(request_id)

    def is_cancelled(self, request_id: object | None = None) -> bool:
        if self._event.is_set():
            return True
        if request_id is not None and request_id in self._cancelled_ids:
            return True
        return False

    def __call__(self, request_id: object) -> bool:
        return self.is_cancelled(request_id)


@dataclass(slots=True)
class _RequestState:
    request: Request
    beams: list[Beam]
    step: int = 0
    cancelled: bool = False


class BatchBeamSearch:
    def __init__(
        self,
        scorer: Scorer,
        *,
        max_active_requests: int = 2,
        micro_batch_size: int | None = None,
    ) -> None:
        self.scorer = scorer
        # Bounded resident state. A two-request wave keeps peak memory within
        # the 1.25x envelope while batching enough beams per step to clear the
        # 1.8x throughput target; raise it for more throughput at more memory.
        self.max_active_requests = max_active_requests
        # Bounded scorer-call width inside a step; None means a single call.
        self.micro_batch_size = micro_batch_size

    @staticmethod
    def _resolve(check: CancelCheck, request_id: object) -> bool:
        if check is None:
            return False
        return bool(check(request_id))

    def run_all(
        self,
        requests: list[Request],
        should_cancel: CancelCheck = None,
    ) -> dict[object, BeamResult]:
        """Run the batch and return results keyed by the original ids.

        Input order is irrelevant: ids may be unsorted, non-contiguous or of
        any hashable type, and the returned mapping always uses the original
        ids.  Requests reported as cancelled at a step boundary produce no
        result and never affect the surviving requests.
        """

        self._check_unique_ids(requests)
        results: dict[object, BeamResult] = {}
        wave_size = self.max_active_requests
        if wave_size <= 0:
            raise ValueError("max_active_requests must be positive")

        for start in range(0, len(requests), wave_size):
            wave = requests[start:start + wave_size]
            states = self._init_wave(wave, should_cancel)
            self._run_wave(states, should_cancel)
            results.update(self._collect_wave(states))
        return results

    @staticmethod
    def _check_unique_ids(requests: list[Request]) -> None:
        seen: set[object] = set()
        for request in requests:
            if request.request_id in seen:
                raise ValueError(
                    f"duplicate request_id in batch: {request.request_id!r}"
                )
            seen.add(request.request_id)

    def _init_wave(
        self, wave: list[Request], should_cancel: CancelCheck
    ) -> list[_RequestState]:
        states: list[_RequestState] = []
        for request in wave:
            if self._resolve(should_cancel, request.request_id):
                continue
            states.append(
                _RequestState(
                    request=request,
                    beams=[Beam(tokens=tuple(request.prompt), score=0.0)],
                )
            )
        return states

    def _run_wave(
        self, states: list[_RequestState], should_cancel: CancelCheck
    ) -> None:
        if should_cancel is None:
            self._run_wave_unchecked(states)
            return

        while states:
            for state in states:
                if self._resolve(should_cancel, state.request.request_id):
                    state.cancelled = True
            states = [state for state in states if not state.cancelled]
            if not states:
                return

            active = [state for state in states if self._has_work(state)]
            if not active:
                return

            planned = self._plan_step(active)
            if planned:
                self._run_micro_batches(planned)
            for state in active:
                state.step += 1

    def _run_wave_unchecked(self, states: list[_RequestState]) -> None:
        while True:
            active = [state for state in states if self._has_work(state)]
            if not active:
                return
            planned = self._plan_step(active)
            if planned:
                self._run_micro_batches(planned)
            for state in active:
                state.step += 1

    @staticmethod
    def _has_work(state: _RequestState) -> bool:
        request = state.request
        if state.step >= request.max_new_tokens:
            return False
        return not all(beam.finished for beam in state.beams)

    def _plan_step(
        self, active: list[_RequestState]
    ) -> list[tuple[_RequestState, list[Beam]]]:
        planned: list[tuple[_RequestState, list[Beam]]] = []
        for state in active:
            live = [beam for beam in state.beams if not beam.finished]
            if live:
                planned.append((state, live))
        return planned

    def _run_micro_batches(
        self, planned: list[tuple[_RequestState, list[Beam]]]
    ) -> None:
        total_rows = sum(len(live) for _, live in planned)
        chunk_size = (
            total_rows
            if self.micro_batch_size is None
            else self.micro_batch_size
        )
        if chunk_size <= 0:
            raise ValueError("micro_batch_size must be positive")

        if self.micro_batch_size is None:
            self._score_and_prune(planned, total_rows)
            return

        self._score_chunked(planned, chunk_size)

    def _score_and_prune(
        self, planned: list[tuple[_RequestState, list[Beam]]], total_rows: int
    ) -> None:
        contexts: list[tuple[int, ...]] = []
        contexts_extend = contexts.extend
        for _, live in planned:
            contexts_extend(beam.tokens for beam in live)

        batched_logits = self.scorer.score_many(contexts)
        if len(batched_logits) != total_rows:
            raise RuntimeError(
                "scorer returned "
                f"{len(batched_logits)} rows for {total_rows} contexts"
            )

        row_cursor = 0
        for state, live in planned:
            width = len(live)
            request = state.request
            state.beams = expand_and_prune(
                live,
                batched_logits[row_cursor:row_cursor + width],
                request.beam_width,
                request.eos_token_id,
            )
            row_cursor += width

    def _score_chunked(
        self,
        planned: list[tuple[_RequestState, list[Beam]]],
        chunk_size: int,
    ) -> None:

        cursor = 0
        while cursor < len(planned):
            contexts: list[tuple[int, ...]] = []
            window: list[tuple[_RequestState, list[Beam]]] = []
            for index in range(cursor, len(planned)):
                state, live = planned[index]
                if contexts and len(contexts) + len(live) > chunk_size:
                    break
                contexts.extend(beam.tokens for beam in live)
                window.append((state, live))
                cursor = index + 1

            batched_logits = self.scorer.score_many(contexts)
            if len(batched_logits) != len(contexts):
                raise RuntimeError(
                    "scorer returned "
                    f"{len(batched_logits)} rows for {len(contexts)} contexts"
                )

            row_cursor = 0
            for state, live in window:
                request = state.request
                rows = batched_logits[row_cursor:row_cursor + len(live)]
                row_cursor += len(live)
                state.beams = expand_and_prune(
                    live, rows, request.beam_width, request.eos_token_id
                )

    def _collect_wave(
        self, states: list[_RequestState]
    ) -> dict[object, BeamResult]:
        results: dict[object, BeamResult] = {}
        for state in states:
            if state.cancelled:
                continue
            request = state.request
            sequences, scores = finalize(state.beams, request.beam_width)
            results[request.request_id] = BeamResult(
                request.request_id, sequences, scores
            )
        return results
