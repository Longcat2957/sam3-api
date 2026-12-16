"""GPU admission snapshots and conservative CUDA fault-recovery policy.

SAM 3 holds a large resident checkpoint, so GPU errors cannot be handled like
ordinary request validation failures.  A clean out-of-memory condition can be
drained, cleaned, probed, and reopened once.  CUDA context-corruption signals
and repeated OOMs become fatal errors for the process supervisor/Docker restart
policy; sessions are intentionally not restored after that restart.
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import torch

from sam3_api.errors import ErrorCode, TransientAdmissionError
from sam3_api.runtime.state import RuntimeState


class GpuFaultKind(StrEnum):
    """Operational categories with intentionally different recovery behavior."""

    RECOVERABLE_OOM = "recoverable_oom"
    FATAL_CONTEXT = "fatal_context"
    UNKNOWN = "unknown"


class GpuAdmissionError(TransientAdmissionError):
    """Raised before inference when VRAM admission policy rejects a new job."""

    def __init__(self, snapshot: GpuMemorySnapshot, required_free_bytes: int) -> None:
        """Create a retryable, non-sensitive response from a numeric memory snapshot."""
        super().__init__(
            code=ErrorCode.REQUEST_REJECTED,
            message=(
                "GPU admission rejected the request: insufficient free memory "
                f"({snapshot.free_bytes} < {required_free_bytes} bytes)"
            ),
            retryable=True,
            retry_after_seconds=1,
        )


class FatalCudaContextError(RuntimeError):
    """Signals that the current process must exit for a clean GPU-context restart."""


@dataclass(frozen=True, slots=True)
class GpuMemorySnapshot:
    """One device's free/total and allocator memory counters in bytes."""

    free_bytes: int
    total_bytes: int
    allocated_bytes: int
    reserved_bytes: int

    @property
    def utilization(self) -> float:
        """Return physical memory use fraction, safely handling a zero test fixture."""
        return 0.0 if self.total_bytes == 0 else 1.0 - (self.free_bytes / self.total_bytes)


@dataclass(frozen=True, slots=True)
class GpuAdmissionPolicy:
    """Static per-worker memory thresholds used before a GPU job is enqueued."""

    min_free_bytes: int = 1_024 * 1024 * 1024
    max_reserved_fraction: float = 0.94

    def __post_init__(self) -> None:
        """Reject unsafe/meaningless watermarks at configuration time."""
        if self.min_free_bytes < 0:
            raise ValueError("min_free_bytes must be non-negative")
        if not 0 < self.max_reserved_fraction <= 1:
            raise ValueError("max_reserved_fraction must be in (0, 1]")

    def accepts(self, snapshot: GpuMemorySnapshot, estimated_extra_bytes: int = 0) -> bool:
        """Return whether a request's declared incremental memory fits this snapshot."""
        if estimated_extra_bytes < 0:
            raise ValueError("estimated_extra_bytes must be non-negative")
        required_free = self.min_free_bytes + estimated_extra_bytes
        reserved_limit = int(snapshot.total_bytes * self.max_reserved_fraction)
        return snapshot.free_bytes >= required_free and snapshot.reserved_bytes <= reserved_limit


class CudaFacade(Protocol):
    """Minimal CUDA surface made injectable for deterministic recovery tests."""

    def mem_get_info(self, device: torch.device | str | None = None) -> tuple[int, int]:
        """Return free and total device memory in bytes."""

    def memory_allocated(self, device: torch.device | str | None = None) -> int:
        """Return allocated bytes for the active PyTorch allocator."""

    def memory_reserved(self, device: torch.device | str | None = None) -> int:
        """Return reserved bytes for the active PyTorch allocator."""

    def empty_cache(self) -> None:
        """Release unused allocator blocks after request/session cleanup."""

    def synchronize(self, device: torch.device | str | None = None) -> None:
        """Synchronize a probe kernel before declaring CUDA usable again."""


def classify_cuda_fault(error: BaseException) -> GpuFaultKind:
    """Classify CUDA failures conservatively from stable PyTorch error wording."""
    message = str(error).lower()
    if "out of memory" in message or "cuda oom" in message:
        return GpuFaultKind.RECOVERABLE_OOM
    fatal_markers = (
        "illegal memory access",
        "device-side assert",
        "cuda error: unknown",
        "cuda error: unspecified launch failure",
        "cuda driver error",
        "initialization error",
        "context is destroyed",
    )
    if any(marker in message for marker in fatal_markers):
        return GpuFaultKind.FATAL_CONTEXT
    return GpuFaultKind.UNKNOWN


class GpuRecoveryController:
    """Apply admission, OOM cleanup, probe, and fatal escalation for one GPU worker."""

    def __init__(
        self,
        runtime_state: RuntimeState,
        *,
        device: torch.device | str = "cuda",
        admission_policy: GpuAdmissionPolicy | None = None,
        max_consecutive_ooms: int = 2,
        cuda: CudaFacade | None = None,
        probe: Callable[[], None] | None = None,
    ) -> None:
        """Create a controller with injectable device calls for unit testing."""
        if max_consecutive_ooms <= 0:
            raise ValueError("max_consecutive_ooms must be positive")
        self._runtime_state = runtime_state
        self._device = torch.device(device)
        self._admission_policy = (
            GpuAdmissionPolicy() if admission_policy is None else admission_policy
        )
        self._max_consecutive_ooms = max_consecutive_ooms
        self._cuda = torch.cuda if cuda is None else cuda
        self._probe = self._native_probe if probe is None else probe
        self._consecutive_ooms = 0

    def snapshot(self) -> GpuMemorySnapshot:
        """Read allocator and driver memory counters without allocating a tensor."""
        free, total = self._cuda.mem_get_info(self._device)
        return GpuMemorySnapshot(
            free_bytes=free,
            total_bytes=total,
            allocated_bytes=self._cuda.memory_allocated(self._device),
            reserved_bytes=self._cuda.memory_reserved(self._device),
        )

    def admit(self, estimated_extra_bytes: int = 0) -> GpuMemorySnapshot:
        """Reject an input before dispatch when readiness/memory policy is closed."""
        if not self._runtime_state.accepts_new_requests:
            raise TransientAdmissionError(
                code=ErrorCode.GPU_RECOVERING,
                message="GPU worker is not accepting new requests",
                retryable=True,
                retry_after_seconds=1,
            )
        snapshot = self.snapshot()
        if not self._admission_policy.accepts(snapshot, estimated_extra_bytes):
            required_free = self._admission_policy.min_free_bytes + estimated_extra_bytes
            raise GpuAdmissionError(snapshot, required_free)
        return snapshot

    def handle_failure(self, error: BaseException, cleanup_request: Callable[[], None]) -> None:
        """Recover one OOM or escalate untrusted CUDA state to a fatal exception.

        ``cleanup_request`` must release request-local tensors and any failed
        session allocation before allocator cache cleanup.  It always runs before
        a fatal exception is raised, so the process does not intentionally retain
        model-independent buffers while its container restarts.
        """
        kind = classify_cuda_fault(error)
        if kind is not GpuFaultKind.RECOVERABLE_OOM:
            self._runtime_state.mark_failed(f"fatal CUDA fault: {kind.value}")
            _run_cleanup(cleanup_request)
            raise FatalCudaContextError(str(error)) from error

        # A successful recovery only proves that the CUDA context survived; it
        # does not make a repeating workload safe.  Retain this count until a
        # complete ordinary inference explicitly calls ``record_success``.
        self._consecutive_ooms += 1
        self._runtime_state.begin_draining("recovering from CUDA out-of-memory")
        _run_cleanup(cleanup_request)
        gc.collect()
        try:
            self._cuda.empty_cache()
            if self._consecutive_ooms >= self._max_consecutive_ooms:
                raise RuntimeError("consecutive OOM threshold reached")
            self._probe()
        except Exception as recovery_error:
            self._runtime_state.mark_failed("CUDA recovery probe failed")
            raise FatalCudaContextError(str(recovery_error)) from recovery_error
        self._runtime_state.mark_ready()

    def record_success(self) -> None:
        """Clear the repeated-OOM counter after a complete inference succeeds.

        The application layer calls this only after model execution and result
        serialization both finish.  It prevents two separate failed requests
        from being misclassified as independent just because the first CUDA
        cache probe happened to succeed.
        """
        self._consecutive_ooms = 0

    def _native_probe(self) -> None:
        """Run a tiny synchronous tensor operation to verify the CUDA context."""
        probe_tensor = torch.ones((1,), device=self._device)
        _ = probe_tensor + 1
        self._cuda.synchronize(self._device)


def _run_cleanup(cleanup: Callable[[], None]) -> None:
    """Run caller cleanup once, preserving the original recovery decision on failure."""
    try:
        cleanup()
    except Exception:
        # A cleanup failure cannot make a CUDA context more trustworthy. The
        # outer state transition/probe decides whether this worker survives.
        return
