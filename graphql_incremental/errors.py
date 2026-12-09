"""Public exception hierarchy for transport and incremental protocol errors."""


class IncrementalError(Exception):
    """Base class for all parser errors."""


class MultipartError(IncrementalError):
    """A multipart response is malformed."""


class MissingBoundary(MultipartError):
    """The Content-Type header or constructor did not provide a boundary."""


class InvalidBoundary(MultipartError):
    """A boundary or closing delimiter is malformed."""


class InvalidHeader(MultipartError):
    """A multipart part contains malformed headers."""


class HeaderTooLarge(MultipartError):
    """A multipart part header block exceeds the configured limit."""


class PartTooLarge(MultipartError):
    """An individual multipart part exceeds the configured limit."""


class TruncatedMultipart(MultipartError):
    """The byte stream ended before the closing multipart boundary."""


class PayloadError(IncrementalError):
    """A JSON payload is not a valid incremental GraphQL response."""


class InvalidJSONPayload(PayloadError):
    """A multipart body is not valid UTF-8 JSON."""


class InvalidPayloadShape(PayloadError):
    """A payload object has an invalid GraphQL incremental shape."""


class InvalidPath(PayloadError):
    """An incremental path contains an unsupported segment."""


class MissingIncrementalPatch(PayloadError):
    """A declared patch never delivered its data before completion."""

    def __init__(self, expected, delivered=()):
        self.expected = tuple(expected)
        self.delivered = tuple(delivered)
        missing = tuple(key for key in self.expected if key not in self.delivered)
        self.missing = missing
        super().__init__(
            "missing incremental patch data: " + repr(missing or self.expected)
        )


class IncompleteResponse(PayloadError):
    """The response ended while hasNext was still true."""


class StateError(IncrementalError):
    """The parser was fed after finishing or after a fatal error."""
