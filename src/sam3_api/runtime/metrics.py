"""Dependency-light Prometheus text rendering for process and inference metrics.

The registry in this module intentionally writes Prometheus's plain-text
exposition format itself.  It keeps the service's operational surface small and
avoids letting request data turn into metric labels.  In particular, a caller
can record only the bounded enums defined below; session IDs, endpoint paths,
prompt text, and exception messages never enter a metric label.
"""

from __future__ import annotations

import math
import threading
import time
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum

from sam3_api.constants import PACKAGE_VERSION, UPSTREAM_SAM3_REVISION
from sam3_api.errors import ErrorCode
from sam3_api.runtime.config import RuntimeConfig
from sam3_api.runtime.state import RuntimeState

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
"""Prometheus's canonical content type for the plain-text exposition format."""


class RequestDomain(StrEnum):
    """Bounded inference domains permitted in request metric labels."""

    IMAGE = "image"
    VIDEO = "video"


class RequestOutcome(StrEnum):
    """Bounded request results permitted in request metric labels.

    These values describe stable operational classes, not individual HTTP
    routes or error text.  The application layer should map an API exception to
    one of these values before calling :meth:`MetricsRegistry.record_request`.
    """

    SUCCESS = "success"
    INVALID_REQUEST = "invalid_request"
    REJECTED = "rejected"
    GPU_RECOVERING = "gpu_recovering"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def is_error(self) -> bool:
        """Return whether this completed request should increment an error counter.

        A caller-requested cancellation is a completed control operation rather
        than a server fault, so it remains visible in request totals but does
        not increase ``sam3_api_request_errors_total``.
        """
        return self not in {RequestOutcome.SUCCESS, RequestOutcome.CANCELLED}


@dataclass(frozen=True, slots=True)
class GpuMemorySample:
    """One sampled CUDA memory snapshot used for GPU memory gauges.

    The registry does not import PyTorch or query a device itself.  A GPU-owning
    lifecycle or recovery adapter supplies these byte counters only after it
    has successfully sampled CUDA.
    """

    allocated_bytes: int
    reserved_bytes: int
    free_bytes: int

    def __post_init__(self) -> None:
        """Reject invalid byte counters before they can be exported as gauges."""
        _require_non_negative_int(self.allocated_bytes, name="allocated_bytes")
        _require_non_negative_int(self.reserved_bytes, name="reserved_bytes")
        _require_non_negative_int(self.free_bytes, name="free_bytes")


class MetricsRegistry:
    """Lock-protected, bounded-cardinality metrics for one worker process.

    All mutation and rendering takes the same re-entrant lock.  This permits a
    FastAPI event-loop thread, a serialized GPU worker, and cleanup callbacks
    to publish a coherent scrape without importing a Prometheus client library.
    Request labels are restricted to :class:`RequestDomain` and
    :class:`RequestOutcome`; arbitrary strings are rejected at runtime as an
    additional defense against cardinality leaks.
    """

    def __init__(self) -> None:
        """Initialize all bounded metric series with zero-valued state."""
        request_keys = tuple(
            (domain, outcome)
            for domain in RequestDomain
            for outcome in RequestOutcome
        )
        self._request_counts: dict[tuple[RequestDomain, RequestOutcome], int] = {
            key: 0 for key in request_keys
        }
        self._request_duration_seconds: dict[tuple[RequestDomain, RequestOutcome], float] = {
            key: 0.0 for key in request_keys
        }
        self._request_error_counts: dict[tuple[RequestDomain, RequestOutcome], int] = {
            key: 0 for key in request_keys if key[1].is_error
        }
        self._queue_depth = 0
        self._waiting = {"sync": 0, "async": 0}
        self._gpu_started: float | None = None
        self._jobs: Counter[str] = Counter()
        self._job_failures: Counter[str] = Counter()
        self._job_retries = 0
        self._active_sessions: dict[RequestDomain, int] = {
            domain: 0 for domain in RequestDomain
        }
        self._cuda_oom_count = 0
        self._cuda_recovery_count = 0
        self._cuda_fatal_count = 0
        self._gpu_memory: GpuMemorySample | None = None
        self._lock = threading.RLock()

    def record_request(
        self,
        domain: RequestDomain,
        outcome: RequestOutcome,
        duration_seconds: float,
    ) -> None:
        """Record one completed request and its elapsed monotonic duration.

        ``sam3_api_request_duration_seconds_total`` is a cumulative counter.
        Dividing its Prometheus rate by ``sam3_api_requests_total`` yields the
        mean request latency for a domain/outcome pair.
        """
        _require_request_domain(domain)
        _require_request_outcome(outcome)
        _require_non_negative_finite_float(duration_seconds, name="duration_seconds")
        key = (domain, outcome)
        with self._lock:
            self._request_counts[key] += 1
            self._request_duration_seconds[key] += duration_seconds
            if outcome.is_error:
                self._request_error_counts[key] += 1

    def set_queue_depth(self, depth: int) -> None:
        """Set the current bounded GPU queue depth gauge."""
        _require_non_negative_int(depth, name="depth")
        with self._lock:
            self._queue_depth = depth

    def set_gpu_load(self, sync: int, background: int, busy: bool) -> None:
        """Record waiting lanes separately from the one operation on the GPU."""
        with self._lock:
            self._waiting = {"sync": sync, "async": background}
            self._queue_depth = sync + background + int(busy)
            if not busy:
                self._gpu_started = None
            elif self._gpu_started is None:
                self._gpu_started = time.monotonic()

    def set_jobs(self, counts: Counter[str], failure: str | None = None) -> None:
        """Observe retained jobs and count terminal failures even after eviction."""
        with self._lock:
            self._jobs = counts
            if failure is not None:
                self._job_failures[failure] += 1

    def record_job_retry(self) -> None:
        """Count actual attempts after transient admission failures."""
        with self._lock:
            self._job_retries += 1

    def _scheduler_metrics(self) -> list[str]:
        elapsed = time.monotonic() - self._gpu_started if self._gpu_started is not None else 0
        lines = [
            "# TYPE sam3_api_gpu_running_seconds gauge\n",
            f"sam3_api_gpu_running_seconds {elapsed:.6f}\n",
            "# TYPE sam3_api_gpu_waiting gauge\n",
            *(f'sam3_api_gpu_waiting{{lane="{k}"}} {v}\n' for k, v in self._waiting.items()),
            "# TYPE sam3_api_job_retries_total counter\n",
            f"sam3_api_job_retries_total {self._job_retries}\n",
            "# TYPE sam3_api_jobs gauge\n",
        ]
        for state in ("queued", "running", "cancelling", "succeeded", "cancelled", "failed"):
            lines.append(f'sam3_api_jobs{{status="{state}"}} {self._jobs[state]}\n')
        lines.append("# TYPE sam3_api_job_failures_total counter\n")
        for code in [e.value for e in ErrorCode] + ["internal_error", "result_too_large"]:
            lines.append(
                f'sam3_api_job_failures_total{{code="{code}"}} {self._job_failures[code]}\n'
            )
        return lines

    def set_active_sessions(self, domain: RequestDomain, count: int) -> None:
        """Set the active numeric image or video session count for one domain."""
        _require_request_domain(domain)
        _require_non_negative_int(count, name="count")
        with self._lock:
            self._active_sessions[domain] = count

    def record_cuda_oom(self) -> None:
        """Increment the counter for CUDA out-of-memory failures."""
        with self._lock:
            self._cuda_oom_count += 1

    def record_cuda_recovery(self) -> None:
        """Increment the counter for completed recoverable CUDA cleanups."""
        with self._lock:
            self._cuda_recovery_count += 1

    def record_cuda_fatal(self) -> None:
        """Increment the counter for fatal CUDA-context restart decisions."""
        with self._lock:
            self._cuda_fatal_count += 1

    def set_gpu_memory(self, sample: GpuMemorySample) -> None:
        """Publish the latest successful GPU allocator/driver memory sample."""
        if not isinstance(sample, GpuMemorySample):
            raise ValueError("sample must be a GpuMemorySample")
        with self._lock:
            self._gpu_memory = sample

    def clear_gpu_memory(self) -> None:
        """Stop exporting stale GPU memory gauges after a failed CUDA sample."""
        with self._lock:
            self._gpu_memory = None

    def render_prometheus(self) -> bytes:
        """Render dynamic registry metrics in Prometheus's text exposition format."""
        with self._lock:
            lines = self._scheduler_metrics() + [
                "# HELP sam3_api_requests_total Completed requests by bounded "
                "domain and outcome.\n",
                "# TYPE sam3_api_requests_total counter\n",
            ]
            for domain in RequestDomain:
                for outcome in RequestOutcome:
                    key = (domain, outcome)
                    lines.append(
                        "sam3_api_requests_total"
                        f'{{domain="{domain.value}",outcome="{outcome.value}"}} '
                        f"{self._request_counts[key]}\n"
                    )

            lines.extend(
                (
                    "# HELP sam3_api_request_duration_seconds_total Cumulative request latency "
                    "by bounded domain and outcome.\n",
                    "# TYPE sam3_api_request_duration_seconds_total counter\n",
                )
            )
            for domain in RequestDomain:
                for outcome in RequestOutcome:
                    key = (domain, outcome)
                    lines.append(
                        "sam3_api_request_duration_seconds_total"
                        f'{{domain="{domain.value}",outcome="{outcome.value}"}} '
                        f"{self._request_duration_seconds[key]}\n"
                    )

            lines.extend(
                (
                    "# HELP sam3_api_request_errors_total Failed requests by bounded domain "
                    "and outcome.\n",
                    "# TYPE sam3_api_request_errors_total counter\n",
                )
            )
            for domain in RequestDomain:
                for outcome in RequestOutcome:
                    if not outcome.is_error:
                        continue
                    key = (domain, outcome)
                    lines.append(
                        "sam3_api_request_errors_total"
                        f'{{domain="{domain.value}",outcome="{outcome.value}"}} '
                        f"{self._request_error_counts[key]}\n"
                    )

            lines.extend(
                (
                    "# HELP sam3_api_gpu_queue_depth GPU jobs waiting or executing "
                    "in this worker.\n",
                    "# TYPE sam3_api_gpu_queue_depth gauge\n",
                    f"sam3_api_gpu_queue_depth {self._queue_depth}\n",
                    "# HELP sam3_api_sessions_active Process-local sessions by bounded domain.\n",
                    "# TYPE sam3_api_sessions_active gauge\n",
                )
            )
            for domain in RequestDomain:
                lines.append(
                    f'sam3_api_sessions_active{{domain="{domain.value}"}} '
                    f"{self._active_sessions[domain]}\n"
                )

            lines.extend(
                (
                    "# HELP sam3_api_cuda_ooms_total CUDA out-of-memory failures observed.\n",
                    "# TYPE sam3_api_cuda_ooms_total counter\n",
                    f"sam3_api_cuda_ooms_total {self._cuda_oom_count}\n",
                    "# HELP sam3_api_cuda_recoveries_total Completed recoverable CUDA cleanups.\n",
                    "# TYPE sam3_api_cuda_recoveries_total counter\n",
                    f"sam3_api_cuda_recoveries_total {self._cuda_recovery_count}\n",
                    "# HELP sam3_api_cuda_fatal_errors_total Fatal CUDA restart decisions.\n",
                    "# TYPE sam3_api_cuda_fatal_errors_total counter\n",
                    f"sam3_api_cuda_fatal_errors_total {self._cuda_fatal_count}\n",
                )
            )

            if self._gpu_memory is not None:
                lines.extend(
                    (
                        "# HELP sam3_api_gpu_memory_allocated_bytes PyTorch allocated "
                        "GPU memory.\n",
                        "# TYPE sam3_api_gpu_memory_allocated_bytes gauge\n",
                        "sam3_api_gpu_memory_allocated_bytes "
                        f"{self._gpu_memory.allocated_bytes}\n",
                        "# HELP sam3_api_gpu_memory_reserved_bytes PyTorch reserved GPU memory.\n",
                        "# TYPE sam3_api_gpu_memory_reserved_bytes gauge\n",
                        "sam3_api_gpu_memory_reserved_bytes "
                        f"{self._gpu_memory.reserved_bytes}\n",
                        "# HELP sam3_api_gpu_memory_free_bytes Driver-reported free GPU memory.\n",
                        "# TYPE sam3_api_gpu_memory_free_bytes gauge\n",
                        f"sam3_api_gpu_memory_free_bytes {self._gpu_memory.free_bytes}\n",
                    )
                )

            return "".join(lines).encode("utf-8")


def render_prometheus_metrics(
    config: RuntimeConfig,
    runtime_state: RuntimeState,
    *,
    registry: MetricsRegistry | None = None,
) -> bytes:
    """Render liveness and readiness gauges without importing model/CUDA code.

    Readiness is intentionally a live view of the mutable ``RuntimeState`` so
    scraping during recovery observes admission closure immediately.  A reason
    is not exposed as a label because error strings would create unbounded
    Prometheus label cardinality.
    """
    readiness = runtime_state.readiness.value
    ready_value = int(runtime_state.accepts_new_requests)
    service_mode = _escape_label_value(config.service_mode.value)
    package_version = _escape_label_value(PACKAGE_VERSION)
    code_revision = _escape_label_value(UPSTREAM_SAM3_REVISION)
    lines = (
        "# HELP sam3_api_process_live Whether the API worker can answer HTTP requests.\n",
        "# TYPE sam3_api_process_live gauge\n",
        "sam3_api_process_live 1\n",
        "# HELP sam3_api_runtime_ready Whether the worker accepts new inference requests.\n",
        "# TYPE sam3_api_runtime_ready gauge\n",
        f'sam3_api_runtime_ready{{service_mode="{service_mode}",readiness="{readiness}"}} '
        f"{ready_value}\n",
        "# HELP sam3_api_runtime_info Immutable code and configured service metadata.\n",
        "# TYPE sam3_api_runtime_info gauge\n",
        f'sam3_api_runtime_info{{package_version="{package_version}",'
        f'upstream_sam3_revision="{code_revision}"}} 1\n',
    )
    content = "".join(lines).encode("utf-8")
    if registry is None:
        return content
    return content + registry.render_prometheus()


def _escape_label_value(value: str) -> str:
    """Escape a Prometheus label value according to its text-format grammar."""
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _require_request_domain(domain: RequestDomain) -> None:
    """Reject arbitrary strings before they could become a metric label."""
    if not isinstance(domain, RequestDomain):
        raise ValueError("domain must be a RequestDomain")


def _require_request_outcome(outcome: RequestOutcome) -> None:
    """Reject arbitrary strings before they could become a metric label."""
    if not isinstance(outcome, RequestOutcome):
        raise ValueError("outcome must be a RequestOutcome")


def _require_non_negative_int(value: int, *, name: str) -> None:
    """Validate a non-boolean, non-negative integer gauge/counter input."""
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _require_non_negative_finite_float(value: float, *, name: str) -> None:
    """Validate a finite duration accepted by Prometheus's numeric text grammar."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative finite number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative finite number")
