"""Unit coverage for readiness transitions without requiring a GPU."""

from __future__ import annotations

from sam3_api.runtime.state import ReadinessState, RuntimeState


def test_runtime_state_transitions_between_recovery_states() -> None:
    """Only ready workers admit a new GPU job."""
    state = RuntimeState()

    assert state.readiness is ReadinessState.STARTING
    assert not state.accepts_new_requests

    state.mark_ready()
    assert state.accepts_new_requests
    assert state.reason is None

    state.begin_draining("recoverable OOM")
    assert state.readiness is ReadinessState.DRAINING
    assert not state.accepts_new_requests

    state.mark_failed("CUDA probe failed")
    assert state.readiness is ReadinessState.FAILED
    assert state.reason == "CUDA probe failed"
