"""Quick usage example for the reservoir sampling component."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from reservoir_sampling import ReservoirSampler


def main() -> None:
    # One logical stream of 20 records, fed in arbitrary chunk shapes.
    records = [f"record-{i}" for i in range(20)]

    sampler_a = ReservoirSampler(capacity=5, seed=20261209)
    for chunk in (records[:3], records[3:17], records[17:]):
        sampler_a.add_many(chunk)

    sampler_b = ReservoirSampler(capacity=5, seed=20261209)
    sampler_b.add_many(records)  # same stream, single chunk

    print("chunked feed :", sampler_a.sample())
    print("single feed  :", sampler_b.sample())
    assert sampler_a.sample() == sampler_b.sample()
    print("identical samples despite different chunking")


if __name__ == "__main__":
    main()
