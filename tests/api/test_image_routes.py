"""ASGI contract tests for injectable image routes without an HTTP client dependency."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI

from sam3_api.api.contracts import (
    ImagePromptRequest,
    ImageSegmentationResult,
    ImageSessionResponse,
)
from sam3_api.api.images import ImageApiService, create_images_router
from sam3_api.main import create_app
from sam3_api.runtime.config import RuntimeConfig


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
class _ImageServiceDouble:
    """Model-free fake that records the adapter inputs passed to each operation."""

    max_upload_bytes: int = 1_000_000
    segment_calls: list[tuple[bytes, ImagePromptRequest]] = field(default_factory=list)
    create_calls: list[bytes] = field(default_factory=list)
    predict_calls: list[tuple[int, ImagePromptRequest]] = field(default_factory=list)
    get_calls: list[int] = field(default_factory=list)
    delete_calls: list[int] = field(default_factory=list)

    def segment(self, image_bytes: bytes, request: ImagePromptRequest) -> ImageSegmentationResult:
        """Return dimensions derived from the fake image payload for order assertions."""
        self.segment_calls.append((image_bytes, request))
        return ImageSegmentationResult(original_width=len(image_bytes), original_height=1)

    async def create_session(self, image_bytes: bytes) -> ImageSessionResponse:
        """Exercise the adapter's async service result path for session creation."""
        self.create_calls.append(image_bytes)
        return _session_response()

    def predict_session(
        self, session_id: int, request: ImagePromptRequest
    ) -> ImageSegmentationResult:
        """Record cached-session prompt input and return a deterministic result."""
        self.predict_calls.append((session_id, request))
        return ImageSegmentationResult(original_width=8, original_height=6)

    def get_session(self, session_id: int) -> ImageSessionResponse:
        """Record and return deterministic cached-session metadata."""
        self.get_calls.append(session_id)
        return _session_response(session_id=session_id)

    async def delete_session(self, session_id: int) -> None:
        """Exercise the async deletion path without allocating any external state."""
        self.delete_calls.append(session_id)


def _session_response(session_id: int = 123) -> ImageSessionResponse:
    """Build stable metadata that represents one fake cached image session."""
    return ImageSessionResponse(
        session_id=session_id,
        original_width=8,
        original_height=6,
        created_at=datetime(2026, 7, 22, tzinfo=UTC),
        expires_at=datetime(2026, 7, 22, 0, 15, tzinfo=UTC),
    )


def _application(service: ImageApiService, **router_options: int) -> FastAPI:
    """Create a small app that exposes only the independently tested image router."""
    application = FastAPI()
    application.include_router(create_images_router(service, **router_options))
    return application


def _request(
    application: FastAPI,
    method: str,
    path: str,
    *,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
) -> _AsgiResponse:
    """Run one ASGI request exchange without importing an HTTP client package."""
    return asyncio.run(_request_async(application, method, path, body=body, headers=headers))


async def _request_async(
    application: FastAPI,
    method: str,
    path: str,
    *,
    body: bytes,
    headers: dict[str, str] | None,
) -> _AsgiResponse:
    """Execute one ASGI request/response exchange and collect response messages."""
    messages: list[dict[str, Any]] = []
    request_sent = False

    async def receive() -> dict[str, Any]:
        """Provide one complete body then signal disconnect to the ASGI application."""
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        """Capture each emitted ASGI response message."""
        messages.append(message)

    raw_headers = [
        (key.lower().encode("latin-1"), value.encode("latin-1"))
        for key, value in (headers or {}).items()
    ]
    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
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
    """Build a small standards-compliant multipart body for ASGI route tests."""
    boundary = "----sam3-api-test-boundary"
    body_parts: list[bytes] = []
    for name, value, filename in parts:
        body_parts.append(f"--{boundary}\r\n".encode())
        disposition = f'Content-Disposition: form-data; name="{name}"'
        if filename is not None:
            disposition += f'; filename="{filename}"'
        body_parts.append(f"{disposition}\r\n".encode())
        if filename is not None:
            body_parts.append(b"Content-Type: application/octet-stream\r\n")
        body_parts.append(b"\r\n")
        body_parts.append(value)
        body_parts.append(b"\r\n")
    body_parts.append(f"--{boundary}--\r\n".encode())
    body = b"".join(body_parts)
    return body, {"content-type": f"multipart/form-data; boundary={boundary}"}


def _prompt_json(text: str = "cat") -> bytes:
    """Encode one minimal valid image prompt as its documented form-field JSON."""
    return json.dumps({"text": text}).encode()


def test_single_segmentation_reads_multipart_json_and_returns_a_one_item_collection() -> None:
    """The one-shot route gives the service exact bytes and validated public prompts."""
    service = _ImageServiceDouble()
    body, headers = _multipart(
        (
            ("image", b"one-image", "one.png"),
            ("request_json", _prompt_json(), None),
        )
    )

    response = _request(
        _application(service),
        "POST",
        "/v1/images/segmentations",
        body=body,
        headers=headers,
    )

    assert response.status_code == 200
    assert response.json()["items"] == [
        {
            "original_width": 9,
            "original_height": 1,
            "candidates": [],
            "request_id": None,
            "model_revision": None,
            "elapsed_ms": None,
        }
    ]
    assert service.segment_calls == [(b"one-image", ImagePromptRequest(text="cat"))]


def test_batch_segmentation_preserves_file_and_prompt_order_and_rejects_length_mismatch() -> None:
    """Repeated files pair positionally with JSON-array requests rather than by filename."""
    service = _ImageServiceDouble()
    batch_requests = json.dumps([{"text": "first"}, {"text": "second"}]).encode()
    body, headers = _multipart(
        (
            ("images", b"A", "first.png"),
            ("images", b"BBBB", "second.png"),
            ("requests_json", batch_requests, None),
        )
    )
    application = _application(
        service,
        max_batch_items=2,
        max_batch_upload_bytes=5,
    )

    response = _request(
        application,
        "POST",
        "/v1/image-batches/segmentations",
        body=body,
        headers=headers,
    )

    assert response.status_code == 200
    assert [item["original_width"] for item in response.json()["items"]] == [1, 4]
    assert service.segment_calls == [
        (b"A", ImagePromptRequest(text="first")),
        (b"BBBB", ImagePromptRequest(text="second")),
    ]

    mismatch_body, mismatch_headers = _multipart(
        (
            ("images", b"A", "only.png"),
            ("requests_json", batch_requests, None),
        )
    )
    mismatch = _request(
        application,
        "POST",
        "/v1/image-batches/segmentations",
        body=mismatch_body,
        headers=mismatch_headers,
    )
    assert mismatch.status_code == 422
    assert mismatch.json()["detail"]["field"] == "requests_json"


def test_batch_segmentation_rejects_excess_items_before_model_calls() -> None:
    """The multipart list limit rejects overlong batches before prompt/model work begins."""
    service = _ImageServiceDouble()
    body, headers = _multipart(
        (
            ("images", b"A", "first.png"),
            ("images", b"B", "second.png"),
            ("requests_json", json.dumps([{"text": "first"}, {"text": "second"}]).encode(), None),
        )
    )

    application = create_app(
        config=RuntimeConfig(max_image_batch_items=1, max_image_batch_upload_bytes=10),
        image_service=service,
    )
    response = _request(
        application,
        "POST",
        "/v1/image-batches/segmentations",
        body=body,
        headers=headers,
    )

    assert response.status_code == 413
    assert response.json()["detail"] == {
        "field": "images",
        "message": "image batch contains 2 items; limit is 1",
    }
    assert service.segment_calls == []


def test_batch_segmentation_rejects_aggregate_upload_bytes_before_model_calls() -> None:
    """The aggregate byte cap bounds retained batch payloads before GPU work starts."""
    service = _ImageServiceDouble()
    body, headers = _multipart(
        (
            ("images", b"AA", "first.png"),
            ("images", b"BB", "second.png"),
            ("requests_json", json.dumps([{"text": "first"}, {"text": "second"}]).encode(), None),
        )
    )

    response = _request(
        _application(service, max_batch_items=2, max_batch_upload_bytes=3),
        "POST",
        "/v1/image-batches/segmentations",
        body=body,
        headers=headers,
    )

    assert response.status_code == 413
    assert response.json()["detail"] == {
        "field": "images",
        "message": "combined image batch exceeds byte limit (3)",
    }
    assert service.segment_calls == []


def test_cached_image_session_routes_share_numeric_id_and_json_prompt_contract() -> None:
    """Creation, lookup, prompting, and deletion are all delegated through one fake."""
    service = _ImageServiceDouble()
    application = _application(service)
    body, headers = _multipart((("image", b"cached", "cached.png"),))

    created = _request(application, "POST", "/v1/images/sessions", body=body, headers=headers)
    looked_up = _request(application, "GET", "/v1/images/sessions/456")
    prompted = _request(
        application,
        "POST",
        "/v1/images/sessions/456/prompts",
        body=json.dumps({"positive_boxes": [{"xyxy": [1, 2, 5, 6]}]}).encode(),
        headers={"content-type": "application/json"},
    )
    deleted = _request(application, "DELETE", "/v1/images/sessions/456")

    assert created.status_code == 201
    assert created.json()["session_id"] == 123
    assert looked_up.status_code == 200
    assert looked_up.json()["session_id"] == 456
    assert prompted.status_code == 200
    assert prompted.json()["original_width"] == 8
    assert deleted.status_code == 204
    assert deleted.body == b""
    assert service.create_calls == [b"cached"]
    assert service.get_calls == [456]
    assert service.predict_calls == [
        (456, ImagePromptRequest(positive_boxes=({"xyxy": [1, 2, 5, 6]},)))
    ]
    assert service.delete_calls == [456]


def test_multipart_json_validation_and_openapi_expose_the_public_wire_shape() -> None:
    """Malformed form JSON fails as a client error and docs list every image route."""
    service = _ImageServiceDouble()
    application = _application(service)
    body, headers = _multipart(
        (
            ("image", b"one-image", "one.png"),
            ("request_json", b"{not-json", None),
        )
    )

    malformed = _request(
        application,
        "POST",
        "/v1/images/segmentations",
        body=body,
        headers=headers,
    )
    document = application.openapi()

    assert malformed.status_code == 422
    assert malformed.json()["detail"] == {
        "field": "request_json",
        "message": "must contain valid JSON",
    }
    assert set(document["paths"]) == {
        "/v1/images/segmentations",
        "/v1/image-batches/segmentations",
        "/v1/images/sessions",
        "/v1/images/sessions/{session_id}",
        "/v1/images/sessions/{session_id}/prompts",
    }
    single_request_content = document["paths"]["/v1/images/segmentations"]["post"][
        "requestBody"
    ]["content"]
    assert "multipart/form-data" in single_request_content
    assert document["paths"]["/v1/images/sessions/{session_id}/prompts"]["post"][
        "requestBody"
    ]["content"].keys() == {"application/json"}


def test_multipart_reader_enforces_service_byte_limit_before_calling_model_boundary() -> None:
    """A huge upload is rejected while streaming rather than passed as an unbounded byte value."""
    service = _ImageServiceDouble(max_upload_bytes=3)
    body, headers = _multipart(
        (
            ("image", b"four", "too-large.png"),
            ("request_json", _prompt_json(), None),
        )
    )

    response = _request(
        _application(service),
        "POST",
        "/v1/images/segmentations",
        body=body,
        headers=headers,
    )

    assert response.status_code == 413
    assert response.json()["detail"]["field"] == "image"
    assert service.segment_calls == []
