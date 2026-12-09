"""Explicit failure signals raised by the trainer.

The component never silently skips a batch or an optimizer step: every
degenerate condition either is handled deterministically (and logged) or
raises one of these errors.
"""


class EmptyWindowError(RuntimeError):
    """Raised when an optimizer step is requested but no micro-batch was
    accumulated since the last step (a programming error), or, in strict
    mode, when every micro-batch in the window was empty."""


class NonFiniteLossError(RuntimeError):
    """Raised when the loss or its gradient contains NaN/Inf and the
    trainer is in strict mode."""
