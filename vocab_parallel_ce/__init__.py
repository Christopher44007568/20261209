"""Vocabulary-parallel cross-entropy loss.

Exact distributed cross-entropy for vocabularies sharded across a
``torch.distributed`` process group, including uneven and empty shards.
"""

from .loss import VocabParallelCrossEntropyLoss
from .partition import VocabPartition

__all__ = ["VocabParallelCrossEntropyLoss", "VocabPartition"]
__version__ = "0.1.0"
