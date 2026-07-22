"""ASGI contract tests for model-free video routes without an HTTP client dependency."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI

from sam3_api.api.contracts import (
    CocoCompressedRleResponse,
    VideoObjectSegmentationResponse,
    VideoPromptRequest,
    VideoPromptResponse,
    VideoPropagationFrameEvent,
    VideoPropagationRequest,
    VideoSessionResponse,
)
from sam3_api.api.videos import (
    VideoApiService,
    VideoPropagationEventStream,
    create_videos_router,
)


@dataclass(frozen=True, slots=True)
class _AsgiResponse:
    """Small response capture used because project tests do not depend on httpx."""

    status_code: int
    headers: dict[str, str]
    body: bytes

    def json(self) -> dict[str, Any]:
        """Decode one JSON object response for route assertions."""
        value = json.loads(self.body)
        assert isinstance(value, dict)
        return value


@dataclass(slots=True)
class _VideoServiceDouble:
    """Model-free service fake that records all route-facing calls and inputs."""

    max_upload_bytes: int = 1_024
    asynchronous_events: bool = True
    create_calls: list[tuple[bytes, str | None]] = field(default_factory=list)
    get_calls: list[int] = field(default_factory=list)
    prompt_calls: list[tuple[int, VideoPromptRequest]] = field(default_factory=list)
    propagation_calls: list[tuple[int, VideoPropagationRequest]] = field(default_factory=list)
    cancellation_calls: list[int] = field(default_factory=list)
    object_delete_calls: list[tuple[int, int]] = field(default_factory=list)
    reset_calls: list[int] = field(default_factory=list)
    session_delete_calls: list[int] = field(default_factory=list)

    async def create_session(
        self, video_bytes: bytes, filename: str | None
    ) -> VideoSessionResponse:
        """Exercise async service result handling for multipart session creation."""
        self.create_calls.append((video_bytes, filename))
        return _session_response()

    def get_session(self, session_id: int) -> VideoSessionResponse:
        """Return deterministic metadata from a synchronous route operation."""
        self.get_calls.append(session_id)
        return _session_response(session_id=session_id)

    async def add_prompt(
        self, session_id: int, request: VideoPromptRequest
    ) -> VideoPromptResponse:
        """Return one prompt result while recording original-frame public coordinates."""
        self.prompt_calls.append((session_id, request))
        return VideoPromptResponse(
            frame_index=request.frame_index,
            object=_object_result(request.object_id or 9),
        )

    def propagate(
        self, session_id: int, request: VideoPropagationRequest
    ) -> VideoPropagationEventStream:
        """Return either stream form to test both supported NDJSON producer styles."""
        self.propagation_calls.append((session_id, request))
        events = (_frame_event(2), _frame_event(3))
        if self.asynchronous_events:
            return self._asynchronous_events(events)
        return iter(events)

    async def _asynchronous_events(
        self, events: tuple[VideoPropagationFrameEvent, ...]
    ) -> AsyncIterator[VideoPropagationFrameEvent]:
        """Yield deterministic events through the async producer branch."""
        for event in events:
            yield event

    def cancel_propagation(self, session_id: int) -> None:
        """Record idempotent cancellation without allocating a tracker."""
        self.cancellation_calls.append(session_id)

    async def delete_object(self, session_id: int, object_id: int) -> None:
        """Exercise async cleanup handling for one object resource."""
        self.object_delete_calls.append((session_id, object_id))

    def reset_session(self, session_id: int) -> VideoSessionResponse:
        """Record reset while keeping source video metadata stable."""
        self.reset_calls.append(session_id)
        return _session_response(session_id=session_id)

    def delete_session(self, session_id: int) -> None:
        """Record eager session deletion without touching external state."""
        self.session_delete_calls.append(session_id)


def _object_result(object_id: int) -> VideoObjectSegmentationResponse:
    """Build one stable RLE-backed object result for fake route responses."""
    return VideoObjectSegmentationResponse(
        object_id=object_id,
        score=0.75,
        box_xyxy=(1, 2, 5, 6),
        mask=CocoCompressedRleResponse(size=(2, 2), counts="4"),
    )


def _frame_event(frame_index: int) -> VideoPropagationFrameEvent:
    """Build one stable event line for NDJSON stream assertions."""
    return VideoPropagationFrameEvent(frame_index=frame_index, objects=(_object_result(9),))


def _session_response(session_id: int = 700) -> VideoSessionResponse:
    """Build stable public metadata for one fake decoded video session."""
    return VideoSessionResponse(
        session_id=session_id,
        original_width=16,
        original_height=9,
        frame_count=4,
        frames_per_second=24.0,
        duration_seconds=4 / 24,
        created_at=datetime(2026, 7, 22, tzinfo=UTC),
        expires_at=datetime(2026, 7, 22, 0, 15, tzinfo=UTC),
    )


def _application(service: VideoApiService) -> FastAPI:
    """Create a minimal app exposing only the independently tested video router."""
    application = FastAPI()
    application.include_router(create_videos_router(service))
    return application


def _request(
    application: FastAPI,
    method: str,
    path: str,
    *,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
) -> _AsgiResponse:
    """Run one ASGI exchange without importing an HTTP client package."""
    return asyncio.run(_request_async(application, method, path, body=body, headers=headers))


async def _request_async(
    application: FastAPI,
    method: str,
    path: str,
    *,
    body: bytes,
    headers: dict[str, str] | None,
) -> _AsgiResponse:
    """Execute one ASGI request/response exchange and collect all stream chunks."""
    messages: list[dict[str, Any]] = []
    request_sent = False

    async def receive() -> dict[str, Any]:
        """Provide one complete request body then wait unless stream cancellation occurs."""
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await asyncio.Event().wait()
        raise AssertionError("unreachable after ASGI task cancellation")

    async def send(message: dict[str, Any]) -> None:
        """Capture every emitted ASGI response message, including stream chunks."""
        messages.append(message)

    raw_headers = [
        (key.lower().encode("latin-1"), value.encode("latin-1"))
        for key, value in (headers or {}).items()
    ]
    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "root_path": "",
        "headers": raw_headers,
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
    response_headers = response_start["headers"]
    assert isinstance(response_headers, list)
    parsed_headers = {
        key.decode("latin-1").lower(): value.decode("latin-1")
        for key, value in response_headers
    }
    response_status = response_start["status"]
    assert isinstance(response_status, int)
    return _AsgiResponse(
        status_code=response_status,
        headers=parsed_headers,
        body=response_body,
    )


type _MultipartPart = tuple[str, bytes, str | None]


def _multipart(parts: Sequence[_MultipartPart]) -> tuple[bytes, dict[str, str]]:
    """Build one small multipart body for direct ASGI route contract tests."""
    boundary = "----sam3-api-video-test-boundary"
    body_parts: list[bytes] = []
    for name, value, filename in parts:
        body_parts.append(f"--{boundary}\r\n".encode())
        disposition = f'Content-Disposition: form-data; name="{name}"'
        if filename is not None:
            disposition += f'; filename="{filename}"'
        body_parts.append(f"{disposition}\r\n".encode())
        if filename is not None:
            body_parts.append(b"Content-Type: video/mp4\r\n")
        body_parts.append(b"\r\n")
        body_parts.append(value)
        body_parts.append(b"\r\n")
    body_parts.append(f"--{boundary}--\r\n".encode())
    body = b"".join(body_parts)
    return body, {"content-type": f"multipart/form-data; boundary={boundary}"}


def test_video_session_prompt_and_cleanup_routes_preserve_public_inputs() -> None:
    """Video upload, frame prompt, reset, cancellation, and deletion use one service boundary."""
    service = _VideoServiceDouble()
    application = _application(service)
    body, headers = _multipart((("video", b"clip-bytes", "clip.mp4"),))

    created = _request(application, "POST", "/v1/videos/sessions", body=body, headers=headers)
    looked_up = _request(application, "GET", "/v1/videos/sessions/701")
    prompted = _request(
        application,
        "POST",
        "/v1/videos/sessions/701/prompts",
        body=json.dumps(
            {
                "frame_index": 2,
                "text": "car",
                "positive_boxes": [{"xyxy": [1, 2, 5, 6]}],
                "points": [{"x": 3, "y": 4, "label": 1}],
            }
        ).encode(),
        headers={"content-type": "application/json"},
    )
    reset = _request(application, "POST", "/v1/videos/sessions/701/reset")
    cancelled = _request(application, "DELETE", "/v1/videos/sessions/701/propagations")
    deleted_object = _request(application, "DELETE", "/v1/videos/sessions/701/objects/9")
    deleted_session = _request(application, "DELETE", "/v1/videos/sessions/701")

    assert created.status_code == 201
    assert created.json()["session_id"] == 700
    assert looked_up.status_code == 200
    assert looked_up.json()["session_id"] == 701
    assert prompted.status_code == 200
    assert prompted.json()["frame_index"] == 2
    assert prompted.json()["object"]["object_id"] == 9
    assert reset.status_code == 200
    assert reset.json()["session_id"] == 701
    assert cancelled.status_code == 204
    assert deleted_object.status_code == 204
    assert deleted_session.status_code == 204
    assert service.create_calls == [(b"clip-bytes", "clip.mp4")]
    assert service.get_calls == [701]
    assert service.prompt_calls == [
        (
            701,
            VideoPromptRequest(
                frame_index=2,
                text="car",
                positive_boxes=({"xyxy": [1, 2, 5, 6]},),
                points=({"x": 3, "y": 4, "label": 1},),
            ),
        )
    ]
    assert service.reset_calls == [701]
    assert service.cancellation_calls == [701]
    assert service.object_delete_calls == [(701, 9)]
    assert service.session_delete_calls == [701]


def test_propagation_emits_one_valid_ndjson_object_per_frame_for_both_stream_forms() -> None:
    """The adapter supports both async and synchronous event iteration without buffering lines."""
    request_body = json.dumps({"direction": "forward", "object_ids": [9]}).encode()
    async_service = _VideoServiceDouble(asynchronous_events=True)
    async_response = _request(
        _application(async_service),
        "POST",
        "/v1/videos/sessions/701/propagations",
        body=request_body,
        headers={"content-type": "application/json"},
    )

    sync_service = _VideoServiceDouble(asynchronous_events=False)
    sync_response = _request(
        _application(sync_service),
        "POST",
        "/v1/videos/sessions/701/propagations",
        body=request_body,
        headers={"content-type": "application/json"},
    )

    for response in (async_response, sync_response):
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/x-ndjson")
        lines = response.body.decode().splitlines()
        assert [json.loads(line)["frame_index"] for line in lines] == [2, 3]
        assert [json.loads(line)["objects"][0]["object_id"] for line in lines] == [9, 9]
    assert async_service.propagation_calls == [
        (701, VideoPropagationRequest(direction="forward", object_ids=(9,)))
    ]
    assert sync_service.propagation_calls == [
        (701, VideoPropagationRequest(direction="forward", object_ids=(9,)))
    ]


def test_video_prompt_validation_upload_limit_and_openapi_describe_the_protocol() -> None:
    """Frame index, upload limit, and generated NDJSON docs follow the contract."""
    service = _VideoServiceDouble(max_upload_bytes=4)
    application = _application(service)
    missing_frame = _request(
        application,
        "POST",
        "/v1/videos/sessions/701/prompts",
        body=json.dumps({"text": "car"}).encode(),
        headers={"content-type": "application/json"},
    )
    body, headers = _multipart((("video", b"too-big", "clip.mp4"),))
    too_large = _request(application, "POST", "/v1/videos/sessions", body=body, headers=headers)
    document = application.openapi()

    assert missing_frame.status_code == 422
    assert too_large.status_code == 413
    assert service.create_calls == []
    assert set(document["paths"]) == {
        "/v1/videos/sessions",
        "/v1/videos/sessions/{session_id}",
        "/v1/videos/sessions/{session_id}/prompts",
        "/v1/videos/sessions/{session_id}/propagations",
        "/v1/videos/sessions/{session_id}/objects/{object_id}",
        "/v1/videos/sessions/{session_id}/reset",
    }
    propagation_content = document["paths"]["/v1/videos/sessions/{session_id}/propagations"][
        "post"
    ]["responses"]["200"]["content"]
    assert "application/x-ndjson" in propagation_content
