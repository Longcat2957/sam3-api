"""Unit tests for the dependency-light, bounded Prometheus registry."""

from __future__ import annotations

import math
import threading
from typing import cast

import pytest

from sam3_api.runtime.config import RuntimeConfig
from sam3_api.runtime.metrics import (
    GpuMemorySample,
    MetricsRegistry,
    RequestDomain,
    RequestOutcome,
    render_prometheus_metrics,
)
from sam3_api.runtime.state import RuntimeState


def test_registry_renders_bounded_request_fault_and_gpu_metrics() -> None:
    """Counters and gauges expose only fixed domain/outcome label values."""
    registry = MetricsRegistry()
    registry.record_request(RequestDomain.IMAGE, RequestOutcome.SUCCESS, 0.125)
    registry.record_request(RequestDomain.VIDEO, RequestOutcome.GPU_RECOVERING, 0.5)
    registry.record_request(RequestDomain.VIDEO, RequestOutcome.CANCELLED, 0.25)
    registry.set_queue_depth(3)
    registry.set_active_sessions(RequestDomain.IMAGE, 7)
    registry.set_active_sessions(RequestDomain.VIDEO, 2)
    registry.record_cuda_oom()
    registry.record_cuda_recovery()
    registry.record_cuda_fatal()
    registry.set_gpu_memory(
        GpuMemorySample(allocated_bytes=101, reserved_bytes=202, free_bytes=303)
    )

    text = registry.render_prometheus().decode("utf-8")

    assert 'sam3_api_requests_total{domain="image",outcome="success"} 1' in text
    assert 'sam3_api_requests_total{domain="video",outcome="gpu_recovering"} 1' in text
    assert 'sam3_api_request_duration_seconds_total{domain="image",outcome="success"} 0.125' in text
    assert (
        'sam3_api_request_errors_total{domain="video",outcome="gpu_recovering"} 1'
        in text
    )
    assert 'sam3_api_request_errors_total{domain="video",outcome="cancelled"}' not in text
    assert "sam3_api_gpu_queue_depth 3" in text
    assert 'sam3_api_sessions_active{domain="image"} 7' in text
    assert 'sam3_api_sessions_active{domain="video"} 2' in text
    assert "sam3_api_cuda_ooms_total 1" in text
    assert "sam3_api_cuda_recoveries_total 1" in text
    assert "sam3_api_cuda_fatal_errors_total 1" in text
    assert "sam3_api_gpu_memory_allocated_bytes 101" in text
    assert "sam3_api_gpu_memory_reserved_bytes 202" in text
    assert "sam3_api_gpu_memory_free_bytes 303" in text


def test_gpu_memory_gauges_are_absent_until_sampled_and_can_be_cleared() -> None:
    """A worker never exports invented zero CUDA memory values before sampling."""
    registry = MetricsRegistry()

    assert "sam3_api_gpu_memory_allocated_bytes" not in registry.render_prometheus().decode()

    registry.set_gpu_memory(GpuMemorySample(allocated_bytes=1, reserved_bytes=2, free_bytes=3))
    assert "sam3_api_gpu_memory_allocated_bytes 1" in registry.render_prometheus().decode()

    registry.clear_gpu_memory()
    assert "sam3_api_gpu_memory_allocated_bytes" not in registry.render_prometheus().decode()


def test_registry_rejects_unbounded_labels_and_invalid_numeric_values() -> None:
    """Raw user data cannot enter labels and Prometheus values stay valid numbers."""
    registry = MetricsRegistry()
    unbounded_domain = cast(RequestDomain, "session-123456")
    unbounded_outcome = cast(RequestOutcome, "CUDA: detailed private error")

    with pytest.raises(ValueError, match="RequestDomain"):
        registry.record_request(unbounded_domain, RequestOutcome.SUCCESS, 0.0)
    with pytest.raises(ValueError, match="RequestOutcome"):
        registry.record_request(RequestDomain.IMAGE, unbounded_outcome, 0.0)
    with pytest.raises(ValueError, match="duration_seconds"):
        registry.record_request(RequestDomain.IMAGE, RequestOutcome.SUCCESS, math.nan)
    with pytest.raises(ValueError, match="depth"):
        registry.set_queue_depth(-1)
    with pytest.raises(ValueError, match="allocated_bytes"):
        GpuMemorySample(allocated_bytes=-1, reserved_bytes=0, free_bytes=0)

    assert "session-123456" not in registry.render_prometheus().decode()
    assert "detailed private error" not in registry.render_prometheus().decode()


def test_registry_updates_are_thread_safe() -> None:
    """Concurrent request completion updates do not lose counters or durations."""
    registry = MetricsRegistry()
    thread_count = 8
    requests_per_thread = 50

    def record_many() -> None:
        """Record two deterministic request outcomes from one worker thread."""
        for _ in range(requests_per_thread):
            registry.record_request(RequestDomain.IMAGE, RequestOutcome.SUCCESS, 0.25)
            registry.record_request(RequestDomain.VIDEO, RequestOutcome.FAILED, 0.5)

    workers = [threading.Thread(target=record_many) for _ in range(thread_count)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    text = registry.render_prometheus().decode("utf-8")
    total_per_outcome = thread_count * requests_per_thread
    assert (
        f'sam3_api_requests_total{{domain="image",outcome="success"}} {total_per_outcome}'
        in text
    )
    assert (
        f'sam3_api_requests_total{{domain="video",outcome="failed"}} {total_per_outcome}'
        in text
    )
    assert (
        "sam3_api_request_duration_seconds_total"
        f'{{domain="image",outcome="success"}} {total_per_outcome * 0.25}'
        in text
    )
    assert (
        f'sam3_api_request_errors_total{{domain="video",outcome="failed"}} {total_per_outcome}'
        in text
    )


def test_legacy_renderer_is_byte_stable_without_registry_and_can_append_one() -> None:
    """The original two-argument renderer stays intact for existing routes."""
    config = RuntimeConfig()
    state = RuntimeState()
    registry = MetricsRegistry()
    registry.record_request(RequestDomain.IMAGE, RequestOutcome.SUCCESS, 0.1)

    legacy = render_prometheus_metrics(config, state)
    combined = render_prometheus_metrics(config, state, registry=registry)

    assert legacy == render_prometheus_metrics(config, state)
    assert combined == legacy + registry.render_prometheus()
    assert b"sam3_api_requests_total" not in legacy
    assert b'sam3_api_requests_total{domain="image",outcome="success"} 1' in combined
