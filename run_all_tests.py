"""Run the full correctness / memory / norm / throughput gate in one process."""

from tests import (
    test_correctness,
    test_memory,
    test_norm_invariance,
    test_throughput,
)


def main():
    print(">> correctness (forward / input-grad / param-grad / dropout mask)")
    test_correctness.test_grid()
    test_correctness.test_boundary_tokens_preserved()

    print("\n>> norm statistics invariance")
    test_norm_invariance.test_norm_shard_invariance()

    print("\n>> activation working set (<40% for W>=3)")
    test_memory.test_working_set_ratio()
    test_memory.test_ragged_and_empty_tail()

    print("\n>> throughput gate (SP >= 1.4x memory-matched DP)")
    test_throughput.test_throughput_gate()

    print("\nALL GATES PASSED")


if __name__ == "__main__":
    main()
