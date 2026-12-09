"""Fused weighted cross-entropy for cross-shard (vocabulary-parallel) logits.

The package implements a single loss that bundles:

* per-sample weights (``sample_weight``),
* PyTorch-compatible label smoothing (``label_smoothing``),
* an ignore index (``ignore_index``),
* exact aggregation over logits sharded across a ``torch.distributed`` group,

while matching a single-machine full-vocabulary reference to well below
``1e-6`` for the loss, every per-class gradient and the effective counts.

Main entry points
-----------------
:class:`FusedWeightedCrossEntropyLoss`
    The fused ``nn.Module`` used by training loops.
:class:`VocabPartition`
    Description of how the ``C`` classes are split into contiguous shards.
:class:`UnfusedWeightedCrossEntropyLoss`
    The straightforward multi-stage reference implementation used by the
    speed/memory benchmark as the "unfused version".
:func:`fused_weighted_cross_entropy`
    Functional wrapper for one-off calls.
:mod:`fused_weighted_ce.reference`
    Single-machine oracle used by the test-suite.
:mod:`fused_weighted_ce.benchmark`
    Speed and memory comparison against the unfused baseline.
"""

from .loss import FusedWeightedCrossEntropyLoss, fused_weighted_cross_entropy
from .partition import VocabPartition
from .reference import (
    SingleMachineResult,
    single_machine_reference,
    smoothed_targets,
)
from .unfused import UnfusedWeightedCrossEntropyLoss

__all__ = [
    "FusedWeightedCrossEntropyLoss",
    "UnfusedWeightedCrossEntropyLoss",
    "VocabPartition",
    "fused_weighted_cross_entropy",
    "single_machine_reference",
    "smoothed_targets",
    "SingleMachineResult",
]

__version__ = "1.0.0"
