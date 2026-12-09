"""CLI entry: python3 -m ftreduce --procs 4 --size 1000000 [--fail-rank 1]"""

import argparse
import math
import random
import time

from .coordinator import reduce_sum


def build_parser():
    parser = argparse.ArgumentParser(description="Fault-tolerant parallel sum")
    parser.add_argument("--procs", type=int, default=4, help="worker processes")
    parser.add_argument("--size", type=int, default=1_000_000, help="elements")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fail-rank", type=int, default=None,
                        help="worker rank that exits mid-reduction")
    return parser


def main():
    args = build_parser().parse_args()
    rng = random.Random(args.seed)
    data = [rng.uniform(-1000.0, 1000.0) for _ in range(args.size)]
    fail_spec = (args.fail_rank, 0.5) if args.fail_rank is not None else None

    start = time.monotonic()
    result = reduce_sum(data, args.procs, fail_spec=fail_spec)
    wall = time.monotonic() - start

    reference = math.fsum(data)
    print(f"procs={result.nprocs} size={args.size}")
    print(f"value={result.value!r}")
    print(f"abs_error_vs_fsum={abs(result.value - reference):.3e}")
    print(f"elements_committed={result.elements_committed}")
    print(f"recovered_shards={result.recovered_shards}")
    print(f"recovery_seconds={result.recovery_seconds:.4f}")
    print(f"wall_seconds={wall:.4f}")


if __name__ == "__main__":
    main()
