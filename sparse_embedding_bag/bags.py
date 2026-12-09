"""Bag/offset parsing, missing-value handling, and deterministic coefficients."""

from __future__ import annotations

from array import array
from typing import Optional, Sequence

from .hashing import MISSING_ID


class BagData:
    """Compact, normalized bag input.

    ``coefficients[p]`` is the forward/backward multiplier for flat position p.
    It already contains the sum weight or mean normalization denominator.
    Missing positions have coefficient zero but are still represented by the
    reserved missing ID.
    """

    __slots__ = (
        "ids",
        "offsets",
        "coefficients",
        "num_bags",
        "missing_id",
        "mode",
    )

    def __init__(
        self,
        ids: array,
        offsets: array,
        coefficients: array,
        num_bags: int,
        missing_id: int = MISSING_ID,
        mode: str = "sum",
    ) -> None:
        self.ids = ids
        self.offsets = offsets
        self.coefficients = coefficients
        self.num_bags = num_bags
        self.missing_id = missing_id
        self.mode = mode


def as_float_array(values, code: str = "d", name: str = "values") -> array:
    """Convert flat or nested numeric input to a compact float array."""
    if isinstance(values, array):
        if values.typecode == code:
            return values
        return array(code, values)
    if values is None:
        raise ValueError(f"{name} must not be None")
    if isinstance(values, Sequence) and values and isinstance(values[0], Sequence) and not isinstance(values[0], (str, bytes)):
        result = array(code)
        for row in values:
            result.extend(float(item) for item in row)
        return result
    return array(code, (float(item) for item in values))


def _normalize_ids(ids, missing_id: int) -> array:
    if isinstance(ids, array):
        try:
            return array("q", ids)
        except (OverflowError, TypeError) as exc:
            raise ValueError("feature IDs must fit in signed 64-bit integers") from exc

    result = array("q")
    for value in ids:
        if value is None:
            result.append(int(missing_id))
            continue
        feature_id = int(value)
        if not -(1 << 63) <= feature_id < (1 << 63):
            raise ValueError("feature IDs must fit in signed 64-bit integers")
        result.append(feature_id)
    return result


def prepare_bag_data(
    ids,
    offsets: Sequence[int],
    weights: Optional[Sequence[float]] = None,
    mode: str = "sum",
    missing_id: int = MISSING_ID,
) -> BagData:
    """Validate ragged bag offsets and precompute per-occurrence coefficients."""
    if mode not in ("sum", "mean"):
        raise ValueError("mode must be 'sum' or 'mean'")
    missing_id = int(missing_id)

    offset_array = array("Q", (int(value) for value in offsets))
    if len(offset_array) < 2:
        raise ValueError("offsets must contain at least start and end")
    if int(offset_array[0]) != 0:
        raise ValueError("offsets[0] must be zero")
    for index in range(1, len(offset_array)):
        if int(offset_array[index]) < int(offset_array[index - 1]):
            raise ValueError("offsets must be nondecreasing")

    id_array = _normalize_ids(ids, missing_id)
    if int(offset_array[-1]) > len(id_array):
        raise ValueError("last offset exceeds number of flat IDs")

    weight_array = None
    if weights is not None:
        weight_array = as_float_array(weights, "d", "weights")
        if len(weight_array) != len(id_array):
            raise ValueError("weights length must match ids length")

    coefficients = array("d", [0.0]) * len(id_array)
    num_bags = len(offset_array) - 1

    for bag in range(num_bags):
        start = int(offset_array[bag])
        end = int(offset_array[bag + 1])

        if mode == "sum":
            for position in range(start, end):
                if int(id_array[position]) == missing_id:
                    continue
                coefficients[position] = (
                    1.0 if weight_array is None else float(weight_array[position])
                )
            continue

        if weight_array is None:
            valid_count = 0
            for position in range(start, end):
                if int(id_array[position]) != missing_id:
                    valid_count += 1
            if valid_count:
                scale = 1.0 / valid_count
                for position in range(start, end):
                    if int(id_array[position]) != missing_id:
                        coefficients[position] = scale
            continue

        total_weight = 0.0
        for position in range(start, end):
            if int(id_array[position]) != missing_id:
                total_weight += float(weight_array[position])
        if total_weight != 0.0:
            inverse_total = 1.0 / total_weight
            for position in range(start, end):
                if int(id_array[position]) != missing_id:
                    coefficients[position] = float(weight_array[position]) * inverse_total

    return BagData(id_array, offset_array, coefficients, num_bags, missing_id, mode)


class BagShard:
    """A independently executable group of bags with its upstream gradients."""

    def __init__(
        self,
        ids,
        offsets: Sequence[int],
        grad_output,
        dim: int,
        bag_indices: Optional[Sequence[int]] = None,
        weights: Optional[Sequence[float]] = None,
        mode: str = "sum",
        missing_id: int = MISSING_ID,
        name: str = "shard",
    ) -> None:
        self.name = str(name)
        self.dim = int(dim)
        self.data = prepare_bag_data(ids, offsets, weights, mode, missing_id)
        self.grad_output = as_float_array(grad_output, "d", "grad_output")
        expected = self.data.num_bags * self.dim
        if len(self.grad_output) != expected:
            raise ValueError(
                f"grad_output length {len(self.grad_output)} != "
                f"{self.data.num_bags} bags * {self.dim} dims"
            )
        if bag_indices is None:
            self.bag_indices = array("I", range(self.data.num_bags))
        else:
            self.bag_indices = array("I", (int(value) for value in bag_indices))
            if len(self.bag_indices) != self.data.num_bags:
                raise ValueError("bag_indices length must match number of bags")

    @classmethod
    def from_slice(
        cls,
        data: BagData,
        grad_output: array,
        bag_start: int,
        bag_end: int,
        dim: int,
        name: str,
    ) -> "BagShard":
        if not 0 <= bag_start <= bag_end <= data.num_bags:
            raise ValueError("invalid bag slice")
        id_start = int(data.offsets[bag_start])
        id_end = int(data.offsets[bag_end])
        local_offsets = array(
            "Q",
            (int(data.offsets[bag]) - id_start for bag in range(bag_start, bag_end + 1)),
        )
        slice_data = BagData(
            data.ids[id_start:id_end],
            local_offsets,
            data.coefficients[id_start:id_end],
            bag_end - bag_start,
            data.missing_id,
            data.mode,
        )
        shard = cls.__new__(cls)
        shard.name = name
        shard.dim = int(dim)
        shard.data = slice_data
        shard.grad_output = array(
            "d", grad_output[bag_start * dim : bag_end * dim]
        )
        shard.bag_indices = array("I", range(bag_start, bag_end))
        return shard


def split_into_shards(
    data: BagData,
    grad_output: array,
    dim: int,
    num_shards: int,
) -> list[BagShard]:
    """Split contiguous bags into roughly equal-count shards."""
    if num_shards <= 0:
        raise ValueError("num_shards must be positive")
    num_bags = data.num_bags
    if num_bags == 0:
        return []

    base, remainder = divmod(num_bags, num_shards)
    shards: list[BagShard] = []
    bag_start = 0
    for shard_index in range(num_shards):
        bag_count = base + (1 if shard_index < remainder else 0)
        bag_end = bag_start + bag_count
        if bag_count:
            shards.append(
                BagShard.from_slice(
                    data,
                    grad_output,
                    bag_start,
                    bag_end,
                    dim,
                    f"bags-{bag_start}-{bag_end}",
                )
            )
        bag_start = bag_end
    return shards
