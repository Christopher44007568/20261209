"""Compensated floating-point summation (Neumaier variant of Kahan)."""


def neumaier_sum(values, start=0, stop=None):
    """Sum values[start:stop] with Neumaier compensation, in index order.

    Deterministic for a fixed (values, start, stop) triple, which is what
    makes shard partial sums reproducible across runs and recoveries.
    """
    if stop is None:
        stop = len(values)
    total = 0.0
    compensation = 0.0
    for i in range(start, stop):
        value = values[i]
        t = total + value
        if abs(total) >= abs(value):
            compensation += (total - t) + value
        else:
            compensation += (value - t) + total
        total = t
    return total + compensation
