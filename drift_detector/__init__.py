"""Reproducible online drift detection with fixed memory."""

from .core import DriftDetector, detect_drift

__all__ = ["DriftDetector", "detect_drift"]
__version__ = "0.1.0"
