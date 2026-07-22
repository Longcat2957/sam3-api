"""Bounded process-local sessions with compact numeric identifiers.

SAM 3 image embeddings and video tracker state are deliberately process-local:
they are released on a worker restart rather than being serialized or restored.
This manager provides the common lifecycle rules without tying them to HTTP or
to a particular GPU object type.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from sam3_api.errors import ErrorCode, Sam3ApiError


class SessionCapacityError(Sam3ApiError):
    """Raised when a bounded worker cannot admit another stateful session."""

    def __init__(self, max_sessions: int) -> None:
        """Create a retryable capacity error without exposing current session data."""
        super().__init__(
            code=ErrorCode.REQUEST_REJECTED,
            message=f"session capacity reached (limit: {max_sessions})",
            retryable=True,
            retry_after_seconds=1,
        )


class SessionNotFoundError(Sam3ApiError):
    """Raised when a numeric ID is absent, expired, or belongs to a restarted worker."""

    def __init__(self, session_id: int) -> None:
        """Create a stable not-found error for a validated numeric session ID."""
        super().__init__(
            code=ErrorCode.SESSION_NOT_FOUND,
            message=f"session {session_id} was not found or has expired",
        )


@dataclass(slots=True)
class ManagedSession[SessionValue]:
    """One value plus monotonic timestamps used for memory-safe TTL management."""

    session_id: int
    value: SessionValue
    created_at: float
    last_access_at: float

    def is_expired(self, now: float, ttl_seconds: int) -> bool:
        """Return whether the session's idle lifetime has elapsed."""
        return now - self.last_access_at >= ttl_seconds


class NumericSessionIdAllocator:
    """Generate compact, strictly increasing positive integer IDs per worker.

    Session state is deliberately process-local and discarded after a worker
    restart, so global uniqueness is neither required nor useful.  Starting at
    ``1`` makes IDs easy to index in logs, shell tools, and JSON clients while
    avoiding UUIDs and JavaScript-unsafe timestamp-sized integers.
    """

    def __init__(self, *, start_id: int = 1) -> None:
        """Initialize a testable positive signed-64-bit sequence."""
        if type(start_id) is not int or start_id <= 0 or start_id > 2**63 - 1:
            raise ValueError("start_id must be a positive signed 64-bit integer")
        self._next_id = start_id

    def next_id(self) -> int:
        """Return the next positive signed-int64-safe session identifier."""
        session_id = self._next_id
        if session_id > 2**63 - 1:
            raise OverflowError("numeric session ID counter exhausted")
        self._next_id += 1
        return session_id


class SessionStore[SessionValue]:
    """A lock-protected, bounded, TTL-aware in-memory session registry.

    The optional disposer is called outside the internal lock.  GPU/session
    cleanup can therefore release tensors or temporary files without blocking
    unrelated ID lookups, while the registry itself remains internally
    consistent.
    """

    def __init__(
        self,
        *,
        max_sessions: int,
        ttl_seconds: int,
        dispose: Callable[[SessionValue], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        id_allocator: NumericSessionIdAllocator | None = None,
    ) -> None:
        """Create an empty bounded session store with explicit lifetime policy."""
        if max_sessions <= 0 or ttl_seconds <= 0:
            raise ValueError("max_sessions and ttl_seconds must be positive")
        self._max_sessions = max_sessions
        self._ttl_seconds = ttl_seconds
        self._dispose = dispose
        self._clock = clock
        self._id_allocator = id_allocator or NumericSessionIdAllocator()
        self._sessions: dict[int, ManagedSession[SessionValue]] = {}
        self._lock = threading.RLock()

    @property
    def active_count(self) -> int:
        """Return a moment-in-time count without triggering TTL cleanup."""
        with self._lock:
            return len(self._sessions)

    def create(self, value: SessionValue) -> ManagedSession[SessionValue]:
        """Store a value and return its newly allocated numeric session record.

        Expired sessions are reaped before capacity is checked.  Their disposer
        runs after the mutation so a failed GPU cleanup never leaves an expired
        ID visible to a client.
        """
        expired = self._remove_expired()
        try:
            with self._lock:
                if len(self._sessions) >= self._max_sessions:
                    raise SessionCapacityError(self._max_sessions)
                now = self._clock()
                record = ManagedSession(
                    session_id=self._id_allocator.next_id(),
                    value=value,
                    created_at=now,
                    last_access_at=now,
                )
                self._sessions[record.session_id] = record
                return record
        finally:
            self._dispose_many(expired)

    def get(self, session_id: int) -> ManagedSession[SessionValue]:
        """Get and touch one active session, rejecting expired/restarted IDs."""
        _validate_session_id(session_id)
        expired = self._remove_expired()
        try:
            with self._lock:
                try:
                    record = self._sessions[session_id]
                except KeyError as error:
                    raise SessionNotFoundError(session_id) from error
                record.last_access_at = self._clock()
                return record
        finally:
            self._dispose_many(expired)

    def delete(self, session_id: int) -> ManagedSession[SessionValue]:
        """Remove a session and eagerly invoke its disposer exactly once."""
        _validate_session_id(session_id)
        with self._lock:
            record = self._sessions.pop(session_id, None)
        if record is None:
            raise SessionNotFoundError(session_id)
        self._dispose_many([record])
        return record

    def reap_expired(self) -> int:
        """Remove idle sessions and return the number whose cleanup was requested."""
        expired = self._remove_expired()
        self._dispose_many(expired)
        return len(expired)

    def close_all(self) -> int:
        """Remove every process-local session during graceful worker shutdown."""
        with self._lock:
            records = list(self._sessions.values())
            self._sessions.clear()
        self._dispose_many(records)
        return len(records)

    def _remove_expired(self) -> list[ManagedSession[SessionValue]]:
        """Atomically detach all expired records without running external cleanup."""
        now = self._clock()
        with self._lock:
            expired_ids = [
                session_id
                for session_id, record in self._sessions.items()
                if record.is_expired(now, self._ttl_seconds)
            ]
            return [self._sessions.pop(session_id) for session_id in expired_ids]

    def _dispose_many(self, records: list[ManagedSession[SessionValue]]) -> None:
        """Best-effort dispose detached values; registry invariants survive errors."""
        if self._dispose is None:
            return
        for record in records:
            try:
                self._dispose(record.value)
            except Exception:
                # Cleanup is operationally important but must not resurrect a
                # detached session or replace a caller's original API outcome.
                continue


def _validate_session_id(session_id: int) -> None:
    """Reject bool/non-positive/non-int64 values before an untrusted dictionary lookup."""
    if type(session_id) is not int or session_id <= 0 or session_id > 2**63 - 1:
        raise SessionNotFoundError(session_id if type(session_id) is int else -1)
