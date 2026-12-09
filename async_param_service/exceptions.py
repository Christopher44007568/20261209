"""Exception hierarchy for the asynchronous parameter service."""


class AsyncParamError(Exception):
    """Base class for every error raised by the package."""


class StaleUpdateError(AsyncParamError):
    """An update is older than the configured staleness bound."""


class DuplicateUpdateError(AsyncParamError):
    """An update with the same identity was already applied exactly once."""


class RollbackRejectedError(AsyncParamError):
    """A full-parameter write would move parameters back to an older epoch."""


class EpochExpiredError(AsyncParamError):
    """The update belongs to an epoch that was superseded by a switch."""


class IntegrityViolationError(AsyncParamError):
    """A run-invalidating integrity condition was detected."""


class ReplayCacheFullError(AsyncParamError):
    """The bounded replay cache cannot make room for a new identity."""
