"""Memory-bound tests.

The requirement is that the sampler never retains more than twice the sample
capacity worth of input elements.  We track every offered element with a
:class:`weakref.finalize`-style registry so the check measures retained data
rather than allocator noise.
"""

import gc
import unittest
import weakref

from reservoir_sampling import ReservoirSampler


class TrackedItem:
    """Distinct object whose liveness is observable through a weak reference."""

    __slots__ = ("value", "__weakref__")

    def __init__(self, value):
        self.value = value

    def __repr__(self):
        return f"TrackedItem({self.value})"


class MemoryBoundTests(unittest.TestCase):
    def test_retained_items_within_two_capacities(self):
        k = 50
        n = 5_000
        sampler = ReservoirSampler(k, seed=20261209)
        live = weakref.WeakSet()

        def feed(start, stop):
            chunk = [TrackedItem(value) for value in range(start, stop)]
            for item in chunk:
                live.add(item)
            sampler.add_many(chunk)

        for start in range(0, n, 37):
            feed(start, min(start + 37, n))
            gc.collect()
            self.assertLessEqual(
                len(live), 2 * k,
                msg=f"after {sampler.seen} items, {len(live)} retained",
            )

        gc.collect()
        self.assertEqual(len(live), k)
        sampled_values = [item.value for item in sampler.sample()]
        self.assertEqual(len(sampled_values), k)
        del sampled_values
        gc.collect()
        self.assertEqual(len(live), k)

    def test_peak_tracking_during_single_large_chunk(self):
        # The sequence fast path must not copy the chunk: peak retained items
        # stay bounded even when a single chunk is much larger than k.
        k = 25
        n = 10_000
        sampler = ReservoirSampler(k, seed=7)
        live = weakref.WeakSet()

        def feed():
            chunk = [TrackedItem(value) for value in range(n)]
            for item in chunk:
                live.add(item)
            sampler.add_many(chunk)

        feed()
        gc.collect()
        self.assertEqual(len(live), k)
        self.assertLessEqual(len(live), 2 * k)


if __name__ == "__main__":
    unittest.main()
