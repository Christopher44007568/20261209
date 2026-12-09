"""Scorer interface and a deterministic reference language model.

A real serving backend charges a fixed dispatch cost for every call plus a
per-prefix computation cost.  The baseline pays the dispatch cost once per
beam while the batched executor pays it once for the whole batch.  The toy
model reproduces that cost model with plain CPU work so the benchmark is
deterministic and needs no third-party dependency.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

MASK64 = (1 << 64) - 1


def splitmix64(state: int) -> tuple[int, int]:
    """SplitMix64 mixing step returning ``(next_state, random_word)``."""

    state = (state + 0x9E3779B97F4A7C15) & MASK64
    mixed = state
    mixed = ((mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    mixed = ((mixed ^ (mixed >> 27)) * 0x94D049BB133111EB) & MASK64
    mixed = mixed ^ (mixed >> 31)
    return state, mixed


def burn(units: int) -> None:
    """Spend ``units`` units of deterministic CPU work (a no-op at zero)."""

    accumulator = 0
    for index in range(units):
        accumulator = (accumulator * 1_000_003 + index + 1) & MASK64
    # Keep the loop live even under aggressive bytecode optimisers.
    if accumulator == MASK64 + 1:
        raise RuntimeError("unreachable")


@runtime_checkable
class Scorer(Protocol):
    """Scoring backend.

    ``score_many`` must return one logits row per input context, in the same
    order.  Implementations that cannot batch inherit the per-row fallback.
    """

    def score_single(self, context: tuple[int, ...]) -> list[float]:
        ...

    def score_many(
        self, contexts: list[tuple[int, ...]]
    ) -> list[list[float]]:
        ...


class BaseScorer:
    """Default :meth:`score_many` that simply dispatches one call per row."""

    def score_many(
        self, contexts: list[tuple[int, ...]]
    ) -> list[list[float]]:
        return [self.score_single(context) for context in contexts]


class ToyLanguageModelScorer(BaseScorer):
    """Deterministic n-gram style language model with a batched fast path.

    Logits for a context depend only on the context token ids, so the single
    and batched entry points produce bit-for-bit identical rows.  Each call
    pays ``dispatch_cost`` units once and every scored prefix pays
    ``prefix_cost`` units; batching therefore only removes repeated dispatch.
    """

    def __init__(
        self,
        vocab_size: int,
        *,
        seed: int = 20261209,
        temperature: float = 2.0,
        dispatch_cost: int = 3_000,
        prefix_cost: int = 900,
    ) -> None:
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        self.vocab_size = vocab_size
        self.seed = seed & MASK64
        self.temperature = temperature
        self.dispatch_cost = dispatch_cost
        self.prefix_cost = prefix_cost
        self.single_calls = 0
        self.batch_calls = 0
        self.rows_scored = 0
        self.work_units = 0

    def reset_counters(self) -> None:
        self.single_calls = 0
        self.batch_calls = 0
        self.rows_scored = 0
        self.work_units = 0

    def _spend(self, call_count: int, row_count: int) -> None:
        units = call_count * self.dispatch_cost + row_count * self.prefix_cost
        self.work_units += units
        burn(units)

    def _logits_for(self, context: tuple[int, ...]) -> list[float]:
        state = self.seed
        for token in context:
            state = (state ^ (token + 1)) & MASK64
            state, _ = splitmix64(state)
        logits: list[float] = []
        for _ in range(self.vocab_size):
            state, word = splitmix64(state)
            state, bias_word = splitmix64(state)
            bias = (bias_word & 0xFFFF) / 0xFFFF - 0.5
            logits.append((word / (1 << 64)) * self.temperature + bias)
        return logits

    def score_single(self, context: tuple[int, ...]) -> list[float]:
        self.single_calls += 1
        self.rows_scored += 1
        self._spend(1, 1)
        return self._logits_for(context)

    def score_many(
        self, contexts: list[tuple[int, ...]]
    ) -> list[list[float]]:
        if not contexts:
            return []
        self.batch_calls += 1
        self.rows_scored += len(contexts)
        # One dispatch for the entire batch; per-prefix work is unchanged.
        self._spend(1, len(contexts))
        return [self._logits_for(context) for context in contexts]


class FixedLogitsScorer(BaseScorer):
    """Scorer returning caller-supplied logits, useful for tie-break tests."""

    def __init__(
        self,
        logits_by_context: dict[tuple[int, ...], list[float]] | None = None,
        *,
        uniform_vocab_size: int | None = None,
    ) -> None:
        self.logits_by_context = logits_by_context or {}
        self.uniform_vocab_size = uniform_vocab_size

    def score_single(self, context: tuple[int, ...]) -> list[float]:
        if context in self.logits_by_context:
            return list(self.logits_by_context[context])
        if self.uniform_vocab_size is not None:
            return [0.0] * self.uniform_vocab_size
        raise KeyError(f"no fixed logits registered for {context!r}")

    def score_many(
        self, contexts: list[tuple[int, ...]]
    ) -> list[list[float]]:
        return [self.score_single(context) for context in contexts]
