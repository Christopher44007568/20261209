"""Online classification metrics library.

Incremental, exactly-once accuracy / precision / recall over streams of
label events that may arrive late, out of order, duplicated, or as
corrections. Final metrics are identical to a one-shot batch computation;
state grows only with the number of classes.
"""

from .batch import compute_batch_report, resolve_labels
from .core import OnlineMetricsTracker, SequenceDedup
from .edge import Submitter
from .events import DigestChain, LabelEvent
from .journal import JournalWriter, recover
from .report import Report, ReportRefresher, compute_metrics

__all__ = [
    "DigestChain",
    "JournalWriter",
    "LabelEvent",
    "OnlineMetricsTracker",
    "Report",
    "ReportRefresher",
    "SequenceDedup",
    "Submitter",
    "compute_batch_report",
    "compute_metrics",
    "recover",
    "resolve_labels",
]

__version__ = "1.0.0"
