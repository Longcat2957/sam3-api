"""Explicit lifecycle state used by future readiness and recovery adapters."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ReadinessState(StrEnum):
    """States that determine whether the worker can accept new GPU jobs."""

    STARTING = "starting"
    READY = "ready"
    DRAINING = "draining"
    FAILED = "failed"


@dataclass(slots=True)
class RuntimeState:
    """Mutable in-process readiness state with explicit transition helpers.

    This class intentionally does not own a lock: the future application
    lifecycle will choose one concurrency boundary for FastAPI and GPU work.
    """

    readiness: ReadinessState = ReadinessState.STARTING
    reason: str | None = None

    @property
    def accepts_new_requests(self) -> bool:
        """Return whether a new GPU-bound request may enter the execution queue."""
        return self.readiness is ReadinessState.READY

    def mark_ready(self) -> None:
        """Mark startup/warm-up recovery as complete and clear a stale reason."""
        self.readiness = ReadinessState.READY
        self.reason = None

    def begin_draining(self, reason: str) -> None:
        """Stop admissions while a recoverable GPU fault is being cleaned up."""
        self.readiness = ReadinessState.DRAINING
        self.reason = reason

    def mark_failed(self, reason: str) -> None:
        """Record a terminal startup or CUDA failure before process exit."""
        self.readiness = ReadinessState.FAILED
        self.reason = reason
