"""Pull-compute-push workers with bounded retries and back-pressure."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable

from .bounded import InFlightRegistry
from .exceptions import (
    DuplicateUpdateError,
    EpochExpiredError,
    IntegrityViolationError,
    RollbackRejectedError,
    StaleUpdateError,
)
from .guards import IntegrityGuard
from .server import ParameterServer, Snapshot
from .vectors import Vector


DeltaFn = Callable[[int, Vector], Vector]
FullWriteFn = Callable[[int, Vector], Vector]


@dataclass
class WorkerConfig:
    worker_id: int
    updates: int
    max_push_retries: int = 4096


class Worker:
    """One compute worker bound to a parameter server.

    Every assigned update is either applied exactly once or accounted for in
    an explicit counter (duplicate redelivery, stale retry or epoch switch).
    Nothing is dropped silently.
    """

    def __init__(
        self,
        config: WorkerConfig,
        server: ParameterServer,
        delta_fn: DeltaFn,
        guard: IntegrityGuard,
        in_flight: InFlightRegistry,
        *,
        full_write_fn: FullWriteFn | None = None,
    ) -> None:
        self.config = config
        self._server = server
        self._delta_fn = delta_fn
        self._guard = guard
        self._in_flight = in_flight
        self._full_write_fn = full_write_fn
        self.applied = 0
        self.duplicates = 0
        self.stale_retries = 0
        self.rollbacks_blocked = 0
        self.epoch_skips = 0

    def run(self, stop_event: threading.Event | None = None) -> None:
        for update_index in range(self.config.updates):
            if stop_event is not None and stop_event.is_set():
                raise IntegrityViolationError(
                    "worker stopped before draining its assigned updates"
                )
            self._run_one(update_index)

    def _run_one(self, update_index: int) -> None:
        update_id = (self.config.worker_id, update_index)
        # Stable identity across retries: a redelivered push is recognized by
        # the replay cache and never accumulated twice.
        for _ in range(self.config.max_push_retries + 1):
            snapshot = self._server.snapshot()
            self._in_flight.acquire(update_id)
            try:
                accepted = self._push(update_id, snapshot)
            finally:
                self._in_flight.release(update_id)
            if accepted:
                self.applied += 1
                return
            self.stale_retries += 1
        raise IntegrityViolationError(
            f"worker {self.config.worker_id} update {update_index} exceeded "
            f"{self.config.max_push_retries} staleness retries"
        )

    def _push(self, update_id: object, snapshot: Snapshot) -> bool:
        """Return True when the update is settled; False means retry fresh."""
        if self._full_write_fn is not None:
            candidate = self._full_write_fn(
                self.config.worker_id, snapshot.params
            )
            push = lambda: self._server.push_full(
                update_id, snapshot.epoch, snapshot.version, candidate
            )
        else:
            delta = self._delta_fn(
                self.config.worker_id, snapshot.params
            )
            push = lambda: self._server.push_delta(
                update_id, snapshot.epoch, snapshot.version, delta
            )
        try:
            epoch, version = push()
        except DuplicateUpdateError:
            self.duplicates += 1
            return True
        except StaleUpdateError:
            return False
        except EpochExpiredError:
            # Explicitly accounted abandonment of old-epoch work.
            self.epoch_skips += 1
            return True
        except RollbackRejectedError as exc:
            self.rollbacks_blocked += 1
            self._guard.record_rollback_attempt(str(exc))
            return True
        self._guard.record_application(update_id, epoch, version)
        return True
