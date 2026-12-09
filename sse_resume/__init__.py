"""sse_resume: SSE decoding with exactly-once resume after reconnect."""

from .client import ResumeClient
from .decoder import Event, SSEDecoder
from .encoder import encode_comment, encode_event, encode_retry
from .log import EventLog, UnknownCursorError
from .transport import SimulatedLink, TrafficMeter

__all__ = [
    "Event",
    "SSEDecoder",
    "ResumeClient",
    "EventLog",
    "UnknownCursorError",
    "SimulatedLink",
    "TrafficMeter",
    "encode_event",
    "encode_comment",
    "encode_retry",
]

__version__ = "0.1.0"
