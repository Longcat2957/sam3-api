"""Video HTTP routes with a model-free, injectable application-service boundary.

This module owns public multipart/JSON/NDJSON transport contracts only.  It
does not decode video bytes, allocate CUDA tensors, or import tracker/model
code.  The injected service owns bounded decode, session lifetime, tracker
state, cancellation, and frame production.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Iterable, Iterator
from typing import Annotated, Protocol, cast

from fastapi import APIRouter, File, HTTPException, Path, UploadFile, status
from fastapi.responses import Response, StreamingResponse

from sam3_api.api.contracts import (
    VideoPromptRequest,
    VideoPromptResponse,
    VideoPropagationFrameEvent,
    VideoPropagationRequest,
    VideoSessionResponse,
)

MAX_SESSION_ID = 2**63 - 1
"""Largest positive signed-64-bit value accepted in public video session paths."""

MAX_OBJECT_ID = 2**63 - 1
"""Largest positive signed-64-bit value accepted in public object paths."""

type VideoPropagationEventStream = (
    Iterable[VideoPropagationFrameEvent] | AsyncIterable[VideoPropagationFrameEvent]
)
"""Synchronous or asynchronous source of NDJSON-serializable frame events."""


class VideoApiService(Protocol):
    """Application-service operations required by the video HTTP adapter.

    Methods may return synchronous values or awaitables.  Propagation supports
    either a regular iterator or an async iterator, allowing a service to use a
    simple local generator in tests or a backpressure-aware async producer in
    production without changing the HTTP contract.
    """

    @property
    def max_upload_bytes(self) -> int:
        """Return the maximum multipart payload bytes accepted for one video."""

    def create_session(
        self,
        video_bytes: bytes,
        filename: str | None,
    ) -> VideoSessionResponse | Awaitable[VideoSessionResponse]:
        """Decode/cache one uploaded video and return numeric session metadata."""

    def get_session(
        self, session_id: int
    ) -> VideoSessionResponse | Awaitable[VideoSessionResponse]:
        """Return metadata for one extant cached video session."""

    def add_prompt(
        self,
        session_id: int,
        request: VideoPromptRequest,
    ) -> VideoPromptResponse | Awaitable[VideoPromptResponse]:
        """Add or refine one object's prompt on a source video frame."""

    def propagate(
        self,
        session_id: int,
        request: VideoPropagationRequest,
    ) -> VideoPropagationEventStream | Awaitable[VideoPropagationEventStream]:
        """Create an ordered frame-event stream for one session propagation."""

    def cancel_propagation(self, session_id: int) -> None | Awaitable[None]:
        """Cancel the session's single active propagation if one exists."""

    def delete_object(self, session_id: int, object_id: int) -> None | Awaitable[None]:
        """Remove one tracked object and its associated state from a session."""

    def reset_session(
        self, session_id: int
    ) -> VideoSessionResponse | Awaitable[VideoSessionResponse]:
        """Clear prompts/tracker state while retaining decoded session input."""

    def delete_session(self, session_id: int) -> None | Awaitable[None]:
        """Release a cached video session and its CPU/GPU/temp-file resources."""


def create_videos_router(service: VideoApiService) -> APIRouter:
    """Create video routes bound to one model-independent service instance.

    Args:
        service: Session/tracker application service injected by the app factory.

    Returns:
        A router with video session, prompt, propagation, reset, and cleanup
        resources.  No model work occurs while constructing the router.
    """
    router = APIRouter(tags=["videos"])

    @router.post(
        "/v1/videos/sessions",
        response_model=VideoSessionResponse,
        status_code=status.HTTP_201_CREATED,
        operation_id="create_video_session",
        summary="Create a decoded/tracker video session from one uploaded video",
    )
    async def create_video_session(
        video: Annotated[
            UploadFile,
            File(description="Source video uploaded as one multipart file part."),
        ],
    ) -> VideoSessionResponse:
        """Stream-read an upload then delegate decode/session creation to the service."""
        return await _invoke(
            service.create_session,
            await _read_upload(video, service.max_upload_bytes),
            video.filename,
        )

    @router.get(
        "/v1/videos/sessions/{session_id}",
        response_model=VideoSessionResponse,
        operation_id="get_video_session",
        summary="Get cached video session metadata",
    )
    async def get_video_session(
        session_id: Annotated[
            int,
            Path(
                ge=1,
                le=MAX_SESSION_ID,
                description="Positive opaque signed-64-bit video session identifier.",
            ),
        ],
    ) -> VideoSessionResponse:
        """Return session metadata through the injected model-free service."""
        return await _invoke(service.get_session, session_id)

    @router.post(
        "/v1/videos/sessions/{session_id}/prompts",
        response_model=VideoPromptResponse,
        operation_id="create_video_session_prompt",
        summary="Add or refine one object prompt on a source video frame",
    )
    async def create_video_session_prompt(
        session_id: Annotated[
            int,
            Path(
                ge=1,
                le=MAX_SESSION_ID,
                description="Positive opaque signed-64-bit video session identifier.",
            ),
        ],
        request: VideoPromptRequest,
    ) -> VideoPromptResponse:
        """Apply a JSON frame prompt without accepting paths or arbitrary URLs."""
        return await _invoke(service.add_prompt, session_id, request)

    @router.post(
        "/v1/videos/sessions/{session_id}/propagations",
        response_class=StreamingResponse,
        responses={
            status.HTTP_200_OK: {
                "description": "One application/x-ndjson line per emitted tracker frame.",
                "content": {
                    "application/x-ndjson": {
                        "schema": {
                            "type": "string",
                            "format": "ndjson",
                            "description": (
                                "Each line is a JSON VideoPropagationFrameEvent object."
                            ),
                        }
                    }
                },
            }
        },
        operation_id="create_video_propagation",
        summary="Create a streaming forward, backward, or bidirectional propagation",
    )
    async def create_video_propagation(
        session_id: Annotated[
            int,
            Path(
                ge=1,
                le=MAX_SESSION_ID,
                description="Positive opaque signed-64-bit video session identifier.",
            ),
        ],
        request: VideoPropagationRequest,
    ) -> StreamingResponse:
        """Return a backpressure-friendly NDJSON stream without buffering all frames."""
        events = cast(
            VideoPropagationEventStream,
            await _invoke(service.propagate, session_id, request),
        )
        return StreamingResponse(_encode_ndjson(events), media_type="application/x-ndjson")

    @router.delete(
        "/v1/videos/sessions/{session_id}/propagations",
        status_code=status.HTTP_204_NO_CONTENT,
        response_class=Response,
        operation_id="cancel_video_propagation",
        summary="Cancel the session's active propagation, if any",
    )
    async def cancel_video_propagation(
        session_id: Annotated[
            int,
            Path(
                ge=1,
                le=MAX_SESSION_ID,
                description="Positive opaque signed-64-bit video session identifier.",
            ),
        ],
    ) -> Response:
        """Delegate idempotent propagation cancellation and return an empty 204 body."""
        await _invoke(service.cancel_propagation, session_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @router.delete(
        "/v1/videos/sessions/{session_id}/objects/{object_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        response_class=Response,
        operation_id="delete_video_object",
        summary="Delete one tracked object from a cached video session",
    )
    async def delete_video_object(
        session_id: Annotated[
            int,
            Path(
                ge=1,
                le=MAX_SESSION_ID,
                description="Positive opaque signed-64-bit video session identifier.",
            ),
        ],
        object_id: Annotated[
            int,
            Path(
                ge=1,
                le=MAX_OBJECT_ID,
                description="Positive object identifier scoped to the video session.",
            ),
        ],
    ) -> Response:
        """Release one object without deleting the source video or other object states."""
        await _invoke(service.delete_object, session_id, object_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @router.post(
        "/v1/videos/sessions/{session_id}/reset",
        response_model=VideoSessionResponse,
        operation_id="reset_video_session",
        summary="Clear prompt/tracker state while retaining the decoded video input",
    )
    async def reset_video_session(
        session_id: Annotated[
            int,
            Path(
                ge=1,
                le=MAX_SESSION_ID,
                description="Positive opaque signed-64-bit video session identifier.",
            ),
        ],
    ) -> VideoSessionResponse:
        """Reset derived state and expose the resulting session metadata."""
        return await _invoke(service.reset_session, session_id)

    @router.delete(
        "/v1/videos/sessions/{session_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        response_class=Response,
        operation_id="delete_video_session",
        summary="Delete a cached video session and release all owned resources",
    )
    async def delete_video_session(
        session_id: Annotated[
            int,
            Path(
                ge=1,
                le=MAX_SESSION_ID,
                description="Positive opaque signed-64-bit video session identifier.",
            ),
        ],
    ) -> Response:
        """Release session state, temporary input, and tracker resources eagerly."""
        await _invoke(service.delete_session, session_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return router


async def _invoke[Resolved](
    operation: Callable[..., Resolved | Awaitable[Resolved]],
    *arguments: object,
) -> Resolved:
    """Run synchronous service entrypoints off-loop while preserving async services."""
    if inspect.iscoroutinefunction(operation):
        return await cast(Awaitable[Resolved], operation(*arguments))
    return await _resolve(await asyncio.to_thread(operation, *arguments))


async def _resolve[Resolved](value: Resolved | Awaitable[Resolved]) -> Resolved:
    """Await a value that was obtained without blocking the ASGI event loop."""
    if inspect.isawaitable(value):
        return await cast(Awaitable[Resolved], value)
    return value


async def _encode_ndjson(events: VideoPropagationEventStream) -> AsyncIterator[bytes]:
    """Serialize each source event as exactly one UTF-8 JSON line plus newline.

    A native propagation iterator advances one GPU frame at a time.  The HTTP
    route may receive that synchronous iterator from a worker thread, but
    iterating it directly here would then block the ASGI event loop and delay
    cancellation/readiness requests.  Advance only synchronous sources in a
    thread; async sources retain their own backpressure behavior.
    """
    if isinstance(events, AsyncIterable):
        async for event in events:
            yield _event_line(event)
        return
    iterator = iter(events)
    while True:
        next_item: object = await asyncio.to_thread(_next_event_or_end, iterator)
        if next_item is _STREAM_END:
            return
        yield _event_line(cast(VideoPropagationFrameEvent, next_item))


_STREAM_END = object()
"""Private sentinel that distinguishes a completed synchronous stream from an event."""


def _next_event_or_end(
    iterator: Iterator[VideoPropagationFrameEvent],
) -> object:
    """Advance one synchronous source without leaking ``StopIteration`` through a Future."""
    try:
        return next(iterator)
    except StopIteration:
        return _STREAM_END


def _event_line(event: VideoPropagationFrameEvent) -> bytes:
    """Render one validated event without allowing embedded newlines in the protocol."""
    return (event.model_dump_json() + "\n").encode("utf-8")


async def _read_upload(upload: UploadFile, maximum_bytes: int) -> bytes:
    """Read/close one multipart video without allocating beyond the declared limit."""
    if maximum_bytes <= 0:
        raise RuntimeError("video service returned a non-positive max_upload_bytes")
    chunks: list[bytes] = []
    byte_count = 0
    try:
        while chunk := await upload.read(1024 * 1024):
            byte_count += len(chunk)
            if byte_count > maximum_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail={
                        "field": "video",
                        "message": f"uploaded video exceeds byte limit ({maximum_bytes})",
                    },
                )
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        await upload.close()
