"""End-to-end usage: out-of-order ids, cancellation and baseline parity."""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from batch_beam import (
    BaselineBeamSearch,
    BatchBeamSearch,
    CancelToken,
    Request,
    ToyLanguageModelScorer,
)


def main() -> None:
    # Ids are deliberately out of order, non-contiguous and mixed types.
    requests = [
        Request(request_id="zeta", prompt=(1, 2), beam_width=3, max_new_tokens=6, eos_token_id=0),
        Request(request_id=42, prompt=(3, 0, 2), beam_width=4, max_new_tokens=5, eos_token_id=0),
        Request(request_id=-7, prompt=(2,), beam_width=2, max_new_tokens=7, eos_token_id=0),
        Request(
            request_id=(1, 0), prompt=(0, 0, 1), beam_width=3,
            max_new_tokens=4, eos_token_id=0,
        ),
    ]

    baseline = BaselineBeamSearch(ToyLanguageModelScorer(vocab_size=18)).run_all(requests)
    batched = BatchBeamSearch(ToyLanguageModelScorer(vocab_size=18)).run_all(requests)

    for request in requests:
        result = batched[request.request_id]
        expected = baseline[request.request_id]
        assert result.scores == expected.scores
        assert result.sequences == expected.sequences
        print(
            f"id={request.request_id!r:>8}  top={result.sequences[0]}  "
            f"score={result.scores[0]:.4f}"
        )

    token = CancelToken(cancelled_ids={42})
    after_cancel = BatchBeamSearch(ToyLanguageModelScorer(vocab_size=18)).run_all(
        requests, should_cancel=token
    )
    print("cancelled id 42; surviving ids:", sorted(map(str, after_cancel), key=str))


if __name__ == "__main__":
    main()
