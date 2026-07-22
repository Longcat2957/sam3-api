"""Numeric ID, TTL, capacity, and cleanup behavior for process-local sessions."""

from __future__ import annotations

import pytest

from sam3_api.runtime.sessions import (
    NumericSessionIdAllocator,
    SessionCapacityError,
    SessionNotFoundError,
    SessionStore,
)


class MutableClock:
    """Deterministic monotonic clock for TTL tests."""

    def __init__(self) -> None:
        """Start from zero seconds."""
        self.now = 0.0

    def __call__(self) -> float:
        """Return the current test time."""
        return self.now


def test_numeric_ids_are_positive_sortable_and_do_not_use_uuid_shape() -> None:
    """External session IDs remain compact integers for easy indexing."""
    allocator = NumericSessionIdAllocator()

    identifiers = [allocator.next_id() for _ in range(3)]

    assert identifiers == [1, 2, 3]
    assert all(isinstance(identifier, int) for identifier in identifiers)


def test_store_reaps_idle_sessions_before_capacity_and_disposes_values() -> None:
    """TTL expiration frees limited GPU/CPU session slots before rejection."""
    clock = MutableClock()
    disposed: list[str] = []
    store = SessionStore[str](
        max_sessions=1,
        ttl_seconds=10,
        dispose=disposed.append,
        clock=clock,
        id_allocator=NumericSessionIdAllocator(),
    )
    first = store.create("first")
    clock.now = 10.0

    second = store.create("second")

    assert second.session_id > first.session_id
    assert disposed == ["first"]
    assert store.active_count == 1
    with pytest.raises(SessionNotFoundError):
        store.get(first.session_id)


def test_store_touches_access_and_enforces_capacity_for_live_sessions() -> None:
    """A read renews idle TTL while a still-live session blocks new admission."""
    clock = MutableClock()
    store = SessionStore[str](
        max_sessions=1,
        ttl_seconds=5,
        clock=clock,
        id_allocator=NumericSessionIdAllocator(),
    )
    record = store.create("value")
    clock.now = 4.0
    assert store.get(record.session_id).value == "value"
    with pytest.raises(SessionCapacityError):
        store.create("other")
    clock.now = 8.9
    assert store.get(record.session_id).value == "value"


def test_delete_and_close_all_call_disposer_once_per_detached_session() -> None:
    """Explicit deletion and worker shutdown leave no retained values behind."""
    disposed: list[str] = []
    store = SessionStore[str](
        max_sessions=3,
        ttl_seconds=30,
        dispose=disposed.append,
        id_allocator=NumericSessionIdAllocator(),
    )
    one = store.create("one")
    store.create("two")

    store.delete(one.session_id)

    assert store.close_all() == 1
    assert disposed == ["one", "two"]
    assert store.active_count == 0
