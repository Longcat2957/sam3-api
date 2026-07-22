"""No-GPU unit tests for admission and CUDA OOM/fatal recovery decisions."""

from __future__ import annotations

import pytest

from sam3_api.runtime.gpu import (
    FatalCudaContextError,
    GpuAdmissionError,
    GpuAdmissionPolicy,
    GpuRecoveryController,
    classify_cuda_fault,
)
from sam3_api.runtime.state import ReadinessState, RuntimeState


class FakeCuda:
    """Adjustable no-device facade for GPU policy tests."""

    def __init__(self, free: int = 100, total: int = 1000, reserved: int = 100) -> None:
        """Store deterministic memory counters."""
        self.free = free
        self.total = total
        self.reserved = reserved
        self.empty_cache_calls = 0

    def mem_get_info(self, device: object = None) -> tuple[int, int]:
        """Return configured free/total byte counts."""
        del device
        return self.free, self.total

    def memory_allocated(self, device: object = None) -> int:
        """Return a deterministic allocated count."""
        del device
        return 20

    def memory_reserved(self, device: object = None) -> int:
        """Return configured reserved byte count."""
        del device
        return self.reserved

    def empty_cache(self) -> None:
        """Record cache-clear calls."""
        self.empty_cache_calls += 1

    def synchronize(self, device: object = None) -> None:
        """Do nothing for a no-device probe."""
        del device


def test_admission_enforces_free_and_reserved_watermarks() -> None:
    """Requests are rejected before inference when a memory policy is closed."""
    state = RuntimeState()
    state.mark_ready()
    fake_cuda = FakeCuda(free=40, total=100, reserved=96)
    controller = GpuRecoveryController(
        state,
        cuda=fake_cuda,
        probe=lambda: None,
        admission_policy=GpuAdmissionPolicy(min_free_bytes=50, max_reserved_fraction=0.95),
    )

    with pytest.raises(GpuAdmissionError):
        controller.admit()


def test_single_oom_drains_cleans_probes_and_reopens_readiness() -> None:
    """A recoverable OOM releases request state without a manual restart."""
    state = RuntimeState()
    state.mark_ready()
    fake_cuda = FakeCuda()
    cleaned: list[str] = []
    controller = GpuRecoveryController(state, cuda=fake_cuda, probe=lambda: cleaned.append("probe"))

    controller.handle_failure(RuntimeError("CUDA out of memory"), lambda: cleaned.append("cleanup"))

    assert state.readiness is ReadinessState.READY
    assert cleaned == ["cleanup", "probe"]
    assert fake_cuda.empty_cache_calls == 1


def test_repeated_oom_and_illegal_access_become_fatal_restart_signals() -> None:
    """Untrusted/repeated CUDA failures never leave readiness falsely open."""
    state = RuntimeState()
    state.mark_ready()
    controller = GpuRecoveryController(
        state,
        cuda=FakeCuda(),
        probe=lambda: None,
        max_consecutive_ooms=1,
    )

    with pytest.raises(FatalCudaContextError):
        controller.handle_failure(RuntimeError("CUDA out of memory"), lambda: None)
    assert state.readiness is ReadinessState.FAILED

    state.mark_ready()
    with pytest.raises(FatalCudaContextError):
        controller.handle_failure(RuntimeError("CUDA illegal memory access"), lambda: None)
    assert state.readiness is ReadinessState.FAILED
    assert classify_cuda_fault(RuntimeError("CUDA illegal memory access")).value == "fatal_context"


def test_recovered_ooms_remain_consecutive_until_one_request_succeeds() -> None:
    """A cache probe alone must not let a repeating OOM loop survive forever."""
    state = RuntimeState()
    state.mark_ready()
    controller = GpuRecoveryController(
        state,
        cuda=FakeCuda(),
        probe=lambda: None,
        max_consecutive_ooms=2,
    )

    controller.handle_failure(RuntimeError("CUDA out of memory"), lambda: None)
    assert state.readiness is ReadinessState.READY
    with pytest.raises(FatalCudaContextError):
        controller.handle_failure(RuntimeError("CUDA out of memory"), lambda: None)
    assert state.readiness is ReadinessState.FAILED

    state.mark_ready()
    fresh_controller = GpuRecoveryController(
        state,
        cuda=FakeCuda(),
        probe=lambda: None,
        max_consecutive_ooms=2,
    )
    fresh_controller.handle_failure(RuntimeError("CUDA out of memory"), lambda: None)
    fresh_controller.record_success()
    fresh_controller.handle_failure(RuntimeError("CUDA out of memory"), lambda: None)
    assert state.readiness is ReadinessState.READY
