"""No-model tests for mode dispatch and pre-ready native lifecycle behavior."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest
from fastapi import FastAPI

from sam3_api.application.native_lifecycle import (
    NativeImageApiServiceProxy,
    NativeRuntimeLifecycle,
    NativeVideoApiServiceProxy,
    native_lifespan,
)
from sam3_api.errors import ErrorCode, Sam3ApiError
from sam3_api.main import create_app
from sam3_api.runtime.config import RuntimeConfig, ServiceMode
from sam3_api.runtime.state import ReadinessState


async def _get_status_code(application: FastAPI, path: str) -> int:
    """Call one GET endpoint directly through ASGI without an HTTP client dependency."""
    messages: list[dict[str, Any]] = []
    request_sent = False

    async def receive() -> dict[str, Any]:
        """Supply an empty request body followed by a normal disconnect notification."""
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        """Collect the ASGI response for its status assertion."""
        messages.append(message)

    await application(
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": b"",
            "root_path": "",
            "headers": [],
            "client": ("testclient", 50_000),
            "server": ("testserver", 80),
        },
        receive,
        send,
    )
    response_start = next(
        message for message in messages if message["type"] == "http.response.start"
    )
    status_code = response_start["status"]
    assert isinstance(status_code, int)
    return status_code


@pytest.mark.parametrize(
    ("service_mode", "expected_start_method"),
    (
        (ServiceMode.IMAGE, "_start_image_service"),
        (ServiceMode.VIDEO, "_start_video_service"),
        (ServiceMode.ALL, "_start_all_services"),
    ),
)
def test_lifecycle_dispatches_one_selected_profile_before_marking_ready(
    monkeypatch: pytest.MonkeyPatch,
    service_mode: ServiceMode,
    expected_start_method: str,
) -> None:
    """The public start transition does not eagerly construct unrelated profiles."""
    calls: list[str] = []

    def image_start(_: NativeRuntimeLifecycle) -> None:
        """Record image setup without importing a model builder in this unit test."""
        calls.append("_start_image_service")

    def video_start(_: NativeRuntimeLifecycle) -> None:
        """Record video setup without importing a model builder in this unit test."""
        calls.append("_start_video_service")

    def all_start(_: NativeRuntimeLifecycle) -> None:
        """Record shared all-profile setup without allocating duplicate models."""
        calls.append("_start_all_services")

    monkeypatch.setattr(NativeRuntimeLifecycle, "_start_image_service", image_start)
    monkeypatch.setattr(NativeRuntimeLifecycle, "_start_video_service", video_start)
    monkeypatch.setattr(NativeRuntimeLifecycle, "_start_all_services", all_start)
    lifecycle = NativeRuntimeLifecycle(RuntimeConfig(service_mode=service_mode))

    lifecycle.start()

    assert calls == [expected_start_method]
    assert lifecycle.runtime_state.readiness is ReadinessState.READY


def test_lifecycle_marks_failed_and_releases_partial_state_when_setup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Readiness cannot open after a selected profile's warm-up/setup failure."""
    releases: list[bool] = []

    def fail(_: NativeRuntimeLifecycle) -> None:
        """Model the exception a strict local builder or warm-up would raise."""
        raise RuntimeError("synthetic startup failure")

    def release(_: NativeRuntimeLifecycle) -> None:
        """Record cleanup without importing torch in this control-flow test."""
        releases.append(True)

    monkeypatch.setattr(NativeRuntimeLifecycle, "_start_video_service", fail)
    monkeypatch.setattr(NativeRuntimeLifecycle, "_release_loaded_state", release)
    lifecycle = NativeRuntimeLifecycle(RuntimeConfig(service_mode=ServiceMode.VIDEO))

    with pytest.raises(RuntimeError, match="synthetic startup failure"):
        lifecycle.start()

    assert lifecycle.runtime_state.readiness is ReadinessState.FAILED
    assert releases == [True]


def test_native_lifespan_serves_liveness_while_native_startup_runs_in_background(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ASGI startup completes before CUDA/checkpoint warm-up makes the worker ready."""
    loading_started = threading.Event()
    allow_completion = threading.Event()
    loading_finished = threading.Event()
    close_calls: list[bool] = []

    def delayed_start(lifecycle: NativeRuntimeLifecycle) -> None:
        """Model a blocking native load without importing CUDA in this test."""
        loading_started.set()
        if not allow_completion.wait(timeout=1.0):
            raise RuntimeError("test loader was not released")
        lifecycle.runtime_state.mark_ready()
        loading_finished.set()

    def record_close(_: NativeRuntimeLifecycle) -> None:
        """Confirm lifespan teardown still delegates lifecycle cleanup exactly once."""
        close_calls.append(True)

    monkeypatch.setattr(NativeRuntimeLifecycle, "start", delayed_start)
    monkeypatch.setattr(NativeRuntimeLifecycle, "close", record_close)
    lifecycle = NativeRuntimeLifecycle(RuntimeConfig(service_mode=ServiceMode.IMAGE))
    application = create_app(
        config=lifecycle.config,
        lifecycle=lifecycle,
        lifespan=native_lifespan,
    )

    async def exercise() -> None:
        """Hold loading, inspect health, then release it without a real server."""
        context = native_lifespan(application)
        await context.__aenter__()
        try:
            assert await asyncio.to_thread(loading_started.wait, 1.0)
            assert await _get_status_code(application, "/health/live") == 200
            assert await _get_status_code(application, "/health/ready") == 503

            allow_completion.set()
            assert await asyncio.to_thread(loading_finished.wait, 1.0)
            assert await _get_status_code(application, "/health/ready") == 200
        finally:
            allow_completion.set()
            await context.__aexit__(None, None, None)

    asyncio.run(exercise())

    assert close_calls == [True]


def test_native_lifespan_waits_for_inflight_startup_before_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown drains first and never races CUDA-state cleanup with a native loader."""
    setup_started = threading.Event()
    allow_setup_return = threading.Event()
    call_order: list[str] = []

    def delayed_setup(_: NativeRuntimeLifecycle) -> None:
        """Block one profile's setup at the point a shutdown can arrive."""
        setup_started.set()
        if not allow_setup_return.wait(timeout=1.0):
            raise RuntimeError("test setup was not released")
        call_order.append("startup_finished")

    def record_release(_: NativeRuntimeLifecycle) -> None:
        """Record both cooperative startup cleanup and final lifecycle cleanup."""
        call_order.append("release")

    monkeypatch.setattr(NativeRuntimeLifecycle, "_start_image_service", delayed_setup)
    monkeypatch.setattr(NativeRuntimeLifecycle, "_release_loaded_state", record_release)
    lifecycle = NativeRuntimeLifecycle(RuntimeConfig(service_mode=ServiceMode.IMAGE))
    application = create_app(
        config=lifecycle.config,
        lifecycle=lifecycle,
        lifespan=native_lifespan,
    )

    async def exercise() -> None:
        """Request shutdown while setup blocks, then release it in a bounded test window."""
        context = native_lifespan(application)
        await context.__aenter__()
        shutdown_task: asyncio.Task[bool] | None = None
        try:
            assert await asyncio.to_thread(setup_started.wait, 1.0)
            shutdown_task = asyncio.create_task(context.__aexit__(None, None, None))
            await asyncio.sleep(0)

            assert lifecycle.runtime_state.readiness is ReadinessState.DRAINING
            assert not shutdown_task.done()
            assert call_order == []
        finally:
            allow_setup_return.set()
            if shutdown_task is None:
                await context.__aexit__(None, None, None)
            else:
                await asyncio.wait_for(shutdown_task, timeout=1.0)

    asyncio.run(exercise())

    assert call_order == ["startup_finished", "release", "release"]
    assert lifecycle.runtime_state.readiness is ReadinessState.DRAINING


def test_video_decoder_limits_match_the_runtime_admission_limits() -> None:
    """FFprobe/FFmpeg reject configured upload and frame limits before model state exists."""
    lifecycle = NativeRuntimeLifecycle(
        RuntimeConfig(
            service_mode=ServiceMode.VIDEO,
            max_upload_bytes=123_456,
            max_video_frames=789,
        )
    )

    decoder = lifecycle._video_decoder()

    assert decoder.limits.max_upload_bytes == 123_456
    assert decoder.limits.max_frame_count == 789


@pytest.mark.parametrize(
    "proxy_type",
    (NativeImageApiServiceProxy, NativeVideoApiServiceProxy),
)
def test_native_route_proxies_reject_requests_until_lifecycle_adapters_are_ready(
    proxy_type: type[NativeImageApiServiceProxy] | type[NativeVideoApiServiceProxy],
) -> None:
    """A mounted production route remains retryable while startup has not completed."""
    lifecycle = NativeRuntimeLifecycle(RuntimeConfig())
    proxy = proxy_type(lifecycle)

    with pytest.raises(Sam3ApiError) as captured:
        proxy.get_session(1)

    assert captured.value.code is ErrorCode.MODEL_UNAVAILABLE
    assert captured.value.retryable is True
