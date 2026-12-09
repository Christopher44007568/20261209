"""Minimal TCP scalar all-reduce used by the acceptance harness."""

from __future__ import annotations

import math
import socket
import struct
from contextlib import closing

_SCALAR = struct.Struct("!d")


def _recv_exact(connection: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = connection.recv(remaining)
        if not chunk:
            raise ConnectionError("connection closed during scalar exchange")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class TcpScalarAllReduce:
    """Worker side of a star-shaped, single-scalar all-reduce."""

    def __init__(self, host: str, port: int, *, timeout: float = 30.0) -> None:
        self._socket = socket.create_connection((host, port), timeout=timeout)
        self._socket.settimeout(timeout)
        self.bytes_sent = 0
        self.bytes_received = 0
        self.rounds = 0

    @property
    def protocol_bytes(self) -> int:
        return self.bytes_sent + self.bytes_received

    def all_reduce_sum(self, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("only finite scalars can be all-reduced")
        self._socket.sendall(_SCALAR.pack(value))
        self.bytes_sent += _SCALAR.size
        payload = _recv_exact(self._socket, _SCALAR.size)
        self.bytes_received += _SCALAR.size
        self.rounds += 1
        return _SCALAR.unpack(payload)[0]

    def close(self) -> None:
        self._socket.close()

    def __enter__(self) -> "TcpScalarAllReduce":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def serve_scalar_all_reduce(
    listener: socket.socket,
    world_size: int,
    *,
    timeout: float = 30.0,
) -> tuple[int, int]:
    """Accept workers in any order and return one identical sum to each.

    Returns aggregate ``(bytes_received, bytes_sent)`` on the server side.
    """
    if world_size < 1:
        raise ValueError("world_size must be positive")
    listener.settimeout(timeout)
    connections: list[socket.socket] = []
    values: list[float] = []
    bytes_received = 0
    bytes_sent = 0
    try:
        for _ in range(world_size):
            connection, _ = listener.accept()
            connection.settimeout(timeout)
            connections.append(connection)
        for connection in connections:
            payload = _recv_exact(connection, _SCALAR.size)
            bytes_received += _SCALAR.size
            values.append(_SCALAR.unpack(payload)[0])

        total = math.fsum(values)
        if not math.isfinite(total):
            raise ValueError("aggregate scalar is not finite")
        payload = _SCALAR.pack(total)
        for connection in connections:
            connection.sendall(payload)
            bytes_sent += _SCALAR.size
    finally:
        for connection in connections:
            with closing(connection):
                pass
    return bytes_received, bytes_sent
