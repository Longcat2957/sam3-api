"""ASGI-level contract tests for the model-independent operational surface."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi import FastAPI

from sam3_api.api.lifecycle import RuntimeLifecycle
from sam3_api.api.videos import VideoApiService
from sam3_api.constants import PACKAGE_NAME, PACKAGE_VERSION, UPSTREAM_SAM3_REVISION
from sam3_api.errors import ErrorCode
from sam3_api.main import _status_for_error, create_app, create_production_app
from sam3_api.runtime.config import RuntimeConfig, ServiceMode
from sam3_api.runtime.state import RuntimeState


@dataclass(frozen=True, slots=True)
class _AsgiResponse:
    """Small response capture used because this project does not depend on httpx."""

    status_code: int
    headers: dict[str, str]
    body: bytes

    def json(self) -> dict[str, Any]:
        """Decode the response body as a JSON object for endpoint assertions."""
        decoded = json.loads(self.body)
        assert isinstance(decoded, dict)
        return decoded


@dataclass(slots=True)
class _LifecycleDouble:
    """Minimal injectable lifecycle implementation with externally mutable state."""

    runtime_state: RuntimeState


def _request(application: FastAPI, path: str) -> _AsgiResponse:
    """Make one GET request against an ASGI app without an external HTTP client."""
    return asyncio.run(_request_async(application, path))


async def _request_async(application: FastAPI, path: str) -> _AsgiResponse:
    """Execute the ASGI request/response exchange and collect response messages."""
    messages: list[dict[str, Any]] = []
    request_sent = False

    async def receive() -> dict[str, Any]:
        """Provide an empty request body followed by a disconnect notification."""
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        """Record each ASGI response message emitted by FastAPI."""
        messages.append(message)

    scope: dict[str, Any] = {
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
    }
    await application(scope, receive, send)

    response_start = next(
        message for message in messages if message["type"] == "http.response.start"
    )
    response_body = b"".join(
        message.get("body", b"") for message in messages if message["type"] == "http.response.body"
    )
    raw_headers = response_start["headers"]
    assert isinstance(raw_headers, list)
    headers = {key.decode("latin-1").lower(): value.decode("latin-1") for key, value in raw_headers}
    status_code = response_start["status"]
    assert isinstance(status_code, int)
    return _AsgiResponse(status_code=status_code, headers=headers, body=response_body)


def _config(service_mode: ServiceMode = ServiceMode.IMAGE) -> RuntimeConfig:
    """Build explicit config so tests never depend on this process environment."""
    return RuntimeConfig(
        service_mode=service_mode,
        model_directory=Path("/models/sam3"),
        checkpoint_filename="sam3.pt",
        max_queue_depth=3,
        session_ttl_seconds=120,
        max_image_sessions=7,
        max_video_sessions=2,
        max_video_objects_per_session=5,
        max_upload_bytes=12_345,
        max_image_batch_items=6,
        max_image_batch_upload_bytes=23_456,
        max_image_pixels=67_890,
        max_video_frames=345,
    )


def test_operational_router_exposes_only_the_four_declared_api_paths() -> None:
    """The app adds no accidental application routes alongside docs/OpenAPI."""
    application = create_app(config=_config())

    operation_paths = {
        (path, method.upper())
        for path, operations in application.openapi()["paths"].items()
        for method in operations
    }

    assert operation_paths == {
        ("/health/live", "GET"),
        ("/health/ready", "GET"),
        ("/v1/runtime", "GET"),
        ("/metrics", "GET"),
    }


def test_liveness_is_healthy_while_readiness_is_starting() -> None:
    """A worker can be live before CUDA/checkpoint warm-up permits traffic."""
    state = RuntimeState()
    application = create_app(config=_config(), runtime_state=state)

    live = _request(application, "/health/live")
    ready = _request(application, "/health/ready")

    assert live.status_code == 200
    assert live.json() == {"status": "live"}
    assert ready.status_code == 503
    assert ready.json() == {"status": "not_ready", "readiness": "starting", "reason": None}


def test_readiness_reflects_an_injected_lifecycle_test_double() -> None:
    """Routes observe lifecycle state changes without reconstructing the app."""
    state = RuntimeState()
    lifecycle: RuntimeLifecycle = _LifecycleDouble(runtime_state=state)
    application = create_app(config=_config(), lifecycle=lifecycle)

    assert _request(application, "/health/ready").status_code == 503
    state.mark_ready()
    ready = _request(application, "/health/ready")

    assert ready.status_code == 200
    assert ready.json() == {"status": "ready", "readiness": "ready", "reason": None}


def test_readiness_returns_recovery_reason_while_draining() -> None:
    """A recovering worker rejects new requests while staying liveness-healthy."""
    state = RuntimeState()
    state.begin_draining("CUDA out of memory cleanup")
    application = create_app(config=_config(), runtime_state=state)

    ready = _request(application, "/health/ready")
    live = _request(application, "/health/live")

    assert ready.status_code == 503
    assert ready.json() == {
        "status": "not_ready",
        "readiness": "draining",
        "reason": "CUDA out of memory cleanup",
    }
    assert live.status_code == 200


def test_runtime_profile_exposes_configured_scope_revision_and_limits() -> None:
    """Runtime metadata is inspectable without checking CUDA or model assets."""
    state = RuntimeState()
    state.mark_ready()
    application = create_app(config=_config(ServiceMode.ALL), runtime_state=state)

    response = _request(application, "/v1/runtime")

    assert response.status_code == 200
    assert response.json() == {
        "api_version": "v1",
        "package_name": PACKAGE_NAME,
        "package_version": PACKAGE_VERSION,
        "code_revision": UPSTREAM_SAM3_REVISION,
        "service_mode": "all",
        "readiness": "ready",
        "capabilities": ["image", "video"],
        "limits": {
            "max_queue_depth": 3,
            "sync_wait_seconds": 5,
            "async_wait_seconds": 300,
            "sync_timeout_seconds": 300,
            "job_timeout_seconds": 1800,
            "gpu_watchdog_seconds": 120,
            "job_max_retries": 2,
            "max_jobs": 8,
            "job_ttl_seconds": 900,
            "max_job_result_bytes": 67108864,
            "session_ttl_seconds": 120,
            "max_image_sessions": 7,
            "max_video_sessions": 2,
            "max_video_objects_per_session": 5,
            "max_upload_bytes": 12345,
            "max_image_batch_items": 6,
            "max_image_batch_upload_bytes": 23456,
            "max_image_pixels": 67890,
            "max_video_frames": 345,
        },
        "model": {
            "checkpoint_filename": "sam3.pt",
            "asset_contract": "models.lock.json",
            "revision": "local-sha256-manifest",
        },
    }


def test_prometheus_metrics_follow_readiness_without_high_cardinality_reason_labels() -> None:
    """Scrapes see readiness transitions and never include transient error text."""
    state = RuntimeState()
    application = create_app(config=_config(), runtime_state=state)

    starting = _request(application, "/metrics")
    state.begin_draining("volatile failure detail")
    draining = _request(application, "/metrics")
    state.mark_ready()
    ready = _request(application, "/metrics")

    assert starting.status_code == 200
    assert starting.headers["content-type"].startswith("text/plain; version=0.0.4")
    assert (
        'sam3_api_runtime_ready{service_mode="image",readiness="starting"} 0'
        in starting.body.decode()
    )
    assert (
        'sam3_api_runtime_ready{service_mode="image",readiness="draining"} 0'
        in draining.body.decode()
    )
    assert 'sam3_api_runtime_ready{service_mode="image",readiness="ready"} 1' in ready.body.decode()
    assert "volatile failure detail" not in draining.body.decode()


def test_openapi_describes_all_operational_routes_and_unready_response() -> None:
    """FastAPI's automatic OpenAPI output stays usable by future coding agents."""
    response = _request(create_app(config=_config()), "/openapi.json")

    assert response.status_code == 200
    document = response.json()
    assert document["info"]["title"] == "SAM 3 API"
    assert set(document["paths"]) == {
        "/health/live",
        "/health/ready",
        "/v1/runtime",
        "/metrics",
    }
    assert "503" in document["paths"]["/health/ready"]["get"]["responses"]


def test_module_import_does_not_import_torch_or_model_modules() -> None:
    """The default ASGI application remains safe to import before GPU startup."""
    script = (
        "import sys\n"
        "import sam3_api.main\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'sam3_api.model' not in sys.modules\n"
    )

    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr


def test_factory_rejects_ambiguous_state_injection() -> None:
    """A caller cannot accidentally supply two competing readiness owners."""
    state = RuntimeState()

    with pytest.raises(ValueError, match="mutually exclusive"):
        create_app(config=_config(), runtime_state=state, lifecycle=_LifecycleDouble(state))


def test_factory_mounts_video_resources_only_when_a_video_service_is_injected() -> None:
    """A model-free video protocol injection adds its routes without changing defaults."""
    application = create_app(
        config=_config(ServiceMode.VIDEO),
        video_service=cast(VideoApiService, object()),
    )

    assert set(application.openapi()["paths"]) == {
        "/health/live",
        "/health/ready",
        "/v1/runtime",
        "/metrics",
        "/v1/videos/sessions",
        "/v1/videos/sessions/{session_id}",
        "/v1/videos/sessions/{session_id}/prompts",
        "/v1/videos/sessions/{session_id}/propagations",
        "/v1/videos/sessions/{session_id}/objects/{object_id}",
        "/v1/videos/sessions/{session_id}/reset",
        "/v1/async/videos/sessions/{session_id}/propagations",
        "/v1/jobs/{job_id}",
        "/v1/jobs/{job_id}/result",
        "/v1/jobs/{job_id}/cancel",
    }


@pytest.mark.parametrize(
    ("service_mode", "expected_paths"),
    (
        (
            ServiceMode.IMAGE,
            {
                "/v1/images/segmentations",
                "/v1/image-batches/segmentations",
                "/v1/images/sessions",
                "/v1/images/sessions/{session_id}",
                "/v1/images/sessions/{session_id}/prompts",
            },
        ),
        (
            ServiceMode.VIDEO,
            {
                "/v1/videos/sessions",
                "/v1/videos/sessions/{session_id}",
                "/v1/videos/sessions/{session_id}/prompts",
                "/v1/videos/sessions/{session_id}/propagations",
                "/v1/videos/sessions/{session_id}/objects/{object_id}",
                "/v1/videos/sessions/{session_id}/reset",
            },
        ),
        (
            ServiceMode.ALL,
            {
                "/v1/images/segmentations",
                "/v1/image-batches/segmentations",
                "/v1/images/sessions",
                "/v1/images/sessions/{session_id}",
                "/v1/images/sessions/{session_id}/prompts",
                "/v1/videos/sessions",
                "/v1/videos/sessions/{session_id}",
                "/v1/videos/sessions/{session_id}/prompts",
                "/v1/videos/sessions/{session_id}/propagations",
                "/v1/videos/sessions/{session_id}/objects/{object_id}",
                "/v1/videos/sessions/{session_id}/reset",
            },
        ),
    ),
)
def test_production_factory_mounts_only_the_selected_domain_routes(
    monkeypatch: pytest.MonkeyPatch,
    service_mode: ServiceMode,
    expected_paths: set[str],
) -> None:
    """Mode routing remains inspectable without starting a CUDA lifecycle."""
    monkeypatch.setenv("SAM3_SERVICE_MODE", service_mode.value)

    application = create_production_app()

    paths = application.openapi()["paths"]
    actual_paths = set(paths)
    assert expected_paths <= actual_paths
    for path in (
        "/v1/images/segmentations",
        "/v1/image-batches/segmentations",
        "/v1/videos/sessions/{session_id}/propagations",
    ):
        submission = path.replace("/v1/", "/v1/async/")
        assert path.replace("/v1/", "/v1/jobs/") not in actual_paths
        assert (submission in actual_paths) == (path in expected_paths)
        if submission in actual_paths:
            assert "202" in paths[submission]["post"]["responses"]
    result = paths["/v1/jobs/{job_id}/result"]["get"]["responses"]["200"]["content"]
    assert ("application/json" in result) == (service_mode is not ServiceMode.VIDEO)
    assert ("application/x-ndjson" in result) == (service_mode is not ServiceMode.IMAGE)
    assert {
        "/health/live",
        "/health/ready",
        "/v1/runtime",
        "/metrics",
    } <= actual_paths
    if service_mode is ServiceMode.IMAGE:
        assert "/v1/videos/sessions" not in actual_paths
    if service_mode is ServiceMode.VIDEO:
        assert "/v1/images/segmentations" not in actual_paths


def test_session_conflict_has_a_precise_http_status() -> None:
    """A simultaneous propagation conflict is distinct from an unavailable worker."""
    assert _status_for_error(ErrorCode.SESSION_CONFLICT) == 409
