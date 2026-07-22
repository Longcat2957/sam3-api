"""Image HTTP routes with a model-free, injectable application-service boundary.

This adapter owns multipart parsing and public OpenAPI shapes only.  It does
not decode images, allocate CUDA tensors, or import any model module.  The
application service passed to :func:`create_images_router` remains the single
owner of admission, image decoding, session state, and inference.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Awaitable, Callable, Sequence
from typing import Annotated, NoReturn, Protocol, cast

from fastapi import APIRouter, File, Form, HTTPException, Path, UploadFile, status
from fastapi.responses import Response
from pydantic import ValidationError

from sam3_api.api.contracts import (
    ImagePromptRequest,
    ImageSegmentationResult,
    ImageSegmentationsResponse,
    ImageSessionResponse,
)
from sam3_api.runtime.config import (
    DEFAULT_MAX_IMAGE_BATCH_ITEMS,
    DEFAULT_MAX_IMAGE_BATCH_UPLOAD_BYTES,
)

MAX_SESSION_ID = 2**63 - 1
"""Largest positive signed-64-bit value accepted in public session paths."""


def _require_positive_limit(value: int, *, name: str) -> None:
    """Reject invalid direct-router limits before FastAPI registers routes."""
    if value <= 0:
        raise ValueError(f"{name} must be positive")


class ImageApiService(Protocol):
    """Application-service operations required by the image HTTP adapter.

    Implementations may be synchronous or asynchronous.  Routes await either
    form so a GPU-owning service can choose its own queue/concurrency boundary
    without leaking that decision into FastAPI request parsing.
    """

    @property
    def max_upload_bytes(self) -> int:
        """Return the maximum multipart payload bytes accepted for one image."""

    def segment(
        self,
        image_bytes: bytes,
        request: ImagePromptRequest,
    ) -> ImageSegmentationResult | Awaitable[ImageSegmentationResult]:
        """Create one one-shot segmentation result for uploaded image bytes."""

    def create_session(
        self,
        image_bytes: bytes,
    ) -> ImageSessionResponse | Awaitable[ImageSessionResponse]:
        """Cache one uploaded image and return its numeric session metadata."""

    def predict_session(
        self,
        session_id: int,
        request: ImagePromptRequest,
    ) -> ImageSegmentationResult | Awaitable[ImageSegmentationResult]:
        """Run one prompt against a cached image session."""

    def get_session(
        self, session_id: int
    ) -> ImageSessionResponse | Awaitable[ImageSessionResponse]:
        """Return metadata for an extant cached image session."""

    def delete_session(self, session_id: int) -> None | Awaitable[None]:
        """Release a cached image session and its CPU/GPU resources."""


def create_images_router(
    service: ImageApiService,
    *,
    max_batch_items: int = DEFAULT_MAX_IMAGE_BATCH_ITEMS,
    max_batch_upload_bytes: int = DEFAULT_MAX_IMAGE_BATCH_UPLOAD_BYTES,
) -> APIRouter:
    """Create image routes bound to exactly one application-service instance.

    Args:
        service: Model-independent protocol implementation. It is intentionally
            injected rather than stored globally, which keeps import/startup
            safe and gives route tests a lightweight fake boundary.
        max_batch_items: Maximum multipart image parts admitted to one batch
            request. This is checked before image content is read by the route.
        max_batch_upload_bytes: Maximum aggregate source-image bytes retained
            during batch admission.

    Returns:
        A router with one-shot, batch, and cached-image session endpoints.
    """
    _require_positive_limit(max_batch_items, name="max_batch_items")
    _require_positive_limit(max_batch_upload_bytes, name="max_batch_upload_bytes")
    router = APIRouter(tags=["images"])

    @router.post(
        "/v1/images/segmentations",
        response_model=ImageSegmentationsResponse,
        operation_id="create_image_segmentations",
        summary="Create a one-shot segmentation for one uploaded image",
    )
    async def create_image_segmentations(
        image: Annotated[
            UploadFile,
            File(description="Source image uploaded as one multipart file part."),
        ],
        request_json: Annotated[
            str,
            Form(description="JSON-encoded ImagePromptRequest associated with image."),
        ],
    ) -> ImageSegmentationsResponse:
        """Read one image and invoke the injected stateless segmentation operation."""
        request = _parse_prompt_request(request_json, field_name="request_json")
        result = await _invoke(
            service.segment,
            await _read_upload(image, service.max_upload_bytes),
            request,
        )
        return ImageSegmentationsResponse(items=(result,))

    @router.post(
        "/v1/image-batches/segmentations",
        response_model=ImageSegmentationsResponse,
        operation_id="create_image_batch_segmentations",
        summary="Create one-shot segmentations for ordered uploaded image inputs",
    )
    async def create_image_batch_segmentations(
        images: Annotated[
            list[UploadFile],
            File(description="Repeated source image multipart file parts in result order."),
        ],
        requests_json: Annotated[
            str,
            Form(
                description=(
                    "JSON array of ImagePromptRequest objects; entry order must match images."
                )
            ),
        ],
    ) -> ImageSegmentationsResponse:
        """Process an explicitly ordered batch through repeated service calls.

        There is no hidden model batching here: admission and any GPU batch
        optimization belong to the injected application service.  Preserving
        request order at this thin boundary makes the external contract stable.
        """
        if not images:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={"field": "images", "message": "at least one image is required"},
            )
        if len(images) > max_batch_items:
            await _close_uploads(images)
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail={
                    "field": "images",
                    "message": (
                        "image batch contains "
                        f"{len(images)} items; limit is {max_batch_items}"
                    ),
                },
            )

        try:
            requests = _parse_prompt_request_batch(
                requests_json,
                maximum_items=max_batch_items,
            )
            if len(images) != len(requests):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail={
                        "field": "requests_json",
                        "message": "requests_json length must equal the number of images",
                    },
                )

            # The old route retained one ``bytes`` value for every upload before
            # it invoked the service. Keep that all-or-nothing admission behavior,
            # but bound both the list length and its total byte size first.
            payloads: list[bytes] = []
            aggregate_bytes = 0
            for image in images:
                payload, aggregate_bytes = await _read_batch_upload(
                    image,
                    per_image_limit=service.max_upload_bytes,
                    aggregate_limit=max_batch_upload_bytes,
                    aggregate_bytes=aggregate_bytes,
                )
                payloads.append(payload)
        finally:
            await _close_uploads(images)

        results: list[ImageSegmentationResult] = []
        for payload, request in zip(payloads, requests, strict=True):
            results.append(await _invoke(service.segment, payload, request))
        return ImageSegmentationsResponse(items=tuple(results))

    @router.post(
        "/v1/images/sessions",
        response_model=ImageSessionResponse,
        status_code=status.HTTP_201_CREATED,
        operation_id="create_image_session",
        summary="Create a cached image session from one uploaded image",
    )
    async def create_image_session(
        image: Annotated[
            UploadFile,
            File(description="Source image uploaded as one multipart file part."),
        ],
    ) -> ImageSessionResponse:
        """Delegate cached visual-embedding creation without importing model code."""
        return await _invoke(
            service.create_session,
            await _read_upload(image, service.max_upload_bytes),
        )

    @router.get(
        "/v1/images/sessions/{session_id}",
        response_model=ImageSessionResponse,
        operation_id="get_image_session",
        summary="Get cached image session metadata",
    )
    async def get_image_session(
        session_id: Annotated[
            int,
            Path(
                ge=1,
                le=MAX_SESSION_ID,
                description="Positive opaque signed-64-bit image session identifier.",
            ),
        ],
    ) -> ImageSessionResponse:
        """Return cached image session metadata through the injected service."""
        return await _invoke(service.get_session, session_id)

    @router.post(
        "/v1/images/sessions/{session_id}/prompts",
        response_model=ImageSegmentationResult,
        operation_id="create_image_session_prompt",
        summary="Apply one prompt to a cached image session",
    )
    async def create_image_session_prompt(
        session_id: Annotated[
            int,
            Path(
                ge=1,
                le=MAX_SESSION_ID,
                description="Positive opaque signed-64-bit image session identifier.",
            ),
        ],
        request: ImagePromptRequest,
    ) -> ImageSegmentationResult:
        """Use an ordinary JSON prompt body because this route has no binary input."""
        return await _invoke(service.predict_session, session_id, request)

    @router.delete(
        "/v1/images/sessions/{session_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        response_class=Response,
        operation_id="delete_image_session",
        summary="Delete a cached image session and release its resources",
    )
    async def delete_image_session(
        session_id: Annotated[
            int,
            Path(
                ge=1,
                le=MAX_SESSION_ID,
                description="Positive opaque signed-64-bit image session identifier.",
            ),
        ],
    ) -> Response:
        """Make deletion explicit while leaving idempotency/error policy to the service."""
        await _invoke(service.delete_session, session_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return router


async def _resolve[Resolved](value: Resolved | Awaitable[Resolved]) -> Resolved:
    """Await a value that was obtained without blocking the ASGI event loop."""
    if inspect.isawaitable(value):
        return await cast(Awaitable[Resolved], value)
    return value


async def _invoke[Resolved](
    operation: Callable[..., Resolved | Awaitable[Resolved]],
    *arguments: object,
) -> Resolved:
    """Call sync GPU services off-loop while preserving async fake/service support.

    A FastAPI async route must not execute a multi-second CUDA forward directly
    on its event loop: doing so would prevent concurrent requests from reaching
    the application's bounded GPU queue. Synchronous operations therefore run
    in Starlette's shared worker pool; the service itself serializes GPU work.
    """
    if inspect.iscoroutinefunction(operation):
        return await _resolve(operation(*arguments))
    return await _resolve(await asyncio.to_thread(operation, *arguments))


async def _read_upload(upload: UploadFile, maximum_bytes: int) -> bytes:
    """Read/close one multipart upload without allocating beyond its configured limit."""
    if maximum_bytes <= 0:
        raise RuntimeError("image service returned a non-positive max_upload_bytes")
    chunks: list[bytes] = []
    byte_count = 0
    try:
        while chunk := await upload.read(1024 * 1024):
            byte_count += len(chunk)
            if byte_count > maximum_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail={
                        "field": "image",
                        "message": f"uploaded image exceeds byte limit ({maximum_bytes})",
                    },
                )
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        await upload.close()


async def _read_batch_upload(
    upload: UploadFile,
    *,
    per_image_limit: int,
    aggregate_limit: int,
    aggregate_bytes: int,
) -> tuple[bytes, int]:
    """Read one batch part while bounding per-file and aggregate allocations."""
    if per_image_limit <= 0:
        raise RuntimeError("image service returned a non-positive max_upload_bytes")
    if aggregate_limit <= 0:
        raise RuntimeError("image batch route has a non-positive aggregate byte limit")

    chunks: list[bytes] = []
    image_bytes = 0
    while chunk := await upload.read(1024 * 1024):
        image_bytes += len(chunk)
        if image_bytes > per_image_limit:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail={
                    "field": "images",
                    "message": f"uploaded image exceeds byte limit ({per_image_limit})",
                },
            )
        next_aggregate_bytes = aggregate_bytes + len(chunk)
        if next_aggregate_bytes > aggregate_limit:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail={
                    "field": "images",
                    "message": (
                        "combined image batch exceeds byte limit "
                        f"({aggregate_limit})"
                    ),
                },
            )
        chunks.append(chunk)
        aggregate_bytes = next_aggregate_bytes
    return b"".join(chunks), aggregate_bytes


async def _close_uploads(uploads: Sequence[UploadFile]) -> None:
    """Close multipart files left unread after batch admission rejects a request."""
    for upload in uploads:
        await upload.close()


def _parse_prompt_request(raw: str, *, field_name: str) -> ImagePromptRequest:
    """Parse a multipart JSON form field into one strict image prompt model."""
    payload = _parse_json(raw, field_name=field_name)
    try:
        return ImagePromptRequest.model_validate(payload)
    except ValidationError as error:
        _raise_model_validation_error(error, field_name=field_name)


def _parse_prompt_request_batch(
    raw: str,
    *,
    maximum_items: int,
) -> tuple[ImagePromptRequest, ...]:
    """Parse a multipart JSON array while retaining per-entry validation locations."""
    payload = _parse_json(raw, field_name="requests_json")
    if not isinstance(payload, list):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"field": "requests_json", "message": "must be a JSON array"},
        )
    if len(payload) > maximum_items:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail={
                "field": "requests_json",
                "message": f"requests_json contains {len(payload)} items; limit is {maximum_items}",
            },
        )

    requests: list[ImagePromptRequest] = []
    for index, raw_request in enumerate(payload):
        try:
            requests.append(ImagePromptRequest.model_validate(raw_request))
        except ValidationError as error:
            _raise_model_validation_error(error, field_name=f"requests_json[{index}]")
    return tuple(requests)


def _parse_json(raw: str, *, field_name: str) -> object:
    """Decode one JSON form field into an object with a client-actionable 422 error."""
    try:
        return cast(object, json.loads(raw))
    except json.JSONDecodeError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"field": field_name, "message": "must contain valid JSON"},
        ) from error


def _raise_model_validation_error(error: ValidationError, *, field_name: str) -> NoReturn:
    """Translate nested Pydantic errors into a compact multipart field location shape."""
    detail = [
        {
            "loc": ["form", field_name, *[str(part) for part in item["loc"]]],
            "msg": item["msg"],
            "type": item["type"],
        }
        for item in error.errors()
    ]
    raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=detail)
