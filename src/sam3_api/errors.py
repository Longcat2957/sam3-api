"""Typed application errors shared by future CLI and HTTP adapters."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ErrorCode(StrEnum):
    """Stable, transport-independent error identifiers."""

    CANCELLED = "cancelled"
    EXECUTION_TIMEOUT = "execution_timeout"
    QUEUE_TIMEOUT = "queue_timeout"
    INVALID_REQUEST = "invalid_request"
    CONFIGURATION_INVALID = "configuration_invalid"
    MODEL_UNAVAILABLE = "model_unavailable"
    REQUEST_REJECTED = "request_rejected"
    SESSION_NOT_FOUND = "session_not_found"
    SESSION_CONFLICT = "session_conflict"
    GPU_RECOVERING = "gpu_recovering"


@dataclass(eq=False, slots=True)
class Sam3ApiError(Exception):
    """Expected service failure with enough data for a future HTTP error body.

    Attributes:
        code: Stable machine-readable error identifier.
        message: Safe client-facing explanation.
        retryable: Whether a client can retry without changing its request.
        retry_after_seconds: Optional retry delay supplied by the runtime.
    """

    code: ErrorCode
    message: str
    retryable: bool = False
    retry_after_seconds: int | None = None

    def __post_init__(self) -> None:
        """Initialize the base exception message for normal exception handling."""
        Exception.__init__(self, self.message)


class TransientAdmissionError(Sam3ApiError):
    """A temporary pre-inference rejection that can be retried without replaying work."""
