"""FastAPI application factories for local SAM 3 GPU microservice workers.

Importing this module only constructs Pydantic/FastAPI route objects and lazy
lifecycles.  It deliberately does not import a model builder, validate a
checkpoint, initialize CUDA, or run warm-up work; the production app performs
those steps inside FastAPI lifespan startup.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request, status
from fastapi.responses import JSONResponse
from starlette.routing import Route
from starlette.types import Lifespan

from sam3_api.api.images import ImageApiService, create_images_router
from sam3_api.api.invoke import sync_request
from sam3_api.api.jobs import create_jobs_router
from sam3_api.api.lifecycle import InMemoryRuntimeLifecycle, RuntimeLifecycle
from sam3_api.api.operational import create_operational_router
from sam3_api.api.videos import VideoApiService, create_videos_router
from sam3_api.application.native_lifecycle import (
    NativeImageApiServiceProxy,
    NativeRuntimeLifecycle,
    NativeVideoApiServiceProxy,
    native_lifespan,
)
from sam3_api.constants import PACKAGE_VERSION
from sam3_api.errors import ErrorCode, Sam3ApiError
from sam3_api.runtime.config import RuntimeConfig, ServiceMode
from sam3_api.runtime.metrics import MetricsRegistry
from sam3_api.runtime.state import RuntimeState


def create_app(
    *,
    config: RuntimeConfig | None = None,
    runtime_state: RuntimeState | None = None,
    lifecycle: RuntimeLifecycle | None = None,
    image_service: ImageApiService | None = None,
    video_service: VideoApiService | None = None,
    metrics: MetricsRegistry | None = None,
    lifespan: Lifespan[FastAPI] | None = None,
) -> FastAPI:
    """Build an injectable FastAPI application without starting model work.

    Args:
        config: Explicit lightweight configuration, or environment-derived
            configuration when omitted.
        runtime_state: Optional direct state injection for a small test or a
            future lifecycle owner.  It cannot be combined with ``lifecycle``.
        lifecycle: Optional object exposing a mutable ``RuntimeState``.  A
            fresh ``STARTING`` in-memory lifecycle is used when omitted.
        image_service: Optional model-free protocol implementation that enables
            the documented image resource routes.
        video_service: Optional model-free protocol implementation that enables
            the documented video resource routes.
        metrics: Optional bounded process metrics registry shared with a
            production lifecycle. A fresh registry is used when omitted.
        lifespan: Optional lazy ASGI lifespan for a production model lifecycle.

    Returns:
        A FastAPI instance with only the operational API routes and automatic
        OpenAPI/Swagger documentation.

    Raises:
        ValueError: If mutually exclusive state injection options are supplied.
    """
    if runtime_state is not None and lifecycle is not None:
        raise ValueError("runtime_state and lifecycle are mutually exclusive")

    effective_config = RuntimeConfig.from_environ() if config is None else config
    effective_lifecycle = lifecycle
    if effective_lifecycle is None:
        effective_lifecycle = InMemoryRuntimeLifecycle(
            runtime_state=runtime_state if runtime_state is not None else RuntimeState()
        )
    effective_metrics = MetricsRegistry() if metrics is None else metrics

    application = FastAPI(
        title="SAM 3 API",
        version=PACKAGE_VERSION,
        description=(
            "Unauthenticated, local-model SAM 3 GPU microservice. "
            "Operational routes do not trigger model loading."
        ),
        openapi_tags=[
            {
                "name": "operations",
                "description": "Liveness, readiness, runtime profile, and Prometheus metrics.",
            }
        ],
        docs_url="/docs",
        redoc_url=None,
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    application.state.runtime_config = effective_config
    application.state.runtime_lifecycle = effective_lifecycle
    application.state.metrics_registry = effective_metrics
    application.include_router(
        create_operational_router(
            effective_config,
            effective_lifecycle,
            metrics=effective_metrics,
        )
    )
    if image_service is not None:
        application.include_router(
            create_images_router(
                image_service,
                max_batch_items=effective_config.max_image_batch_items,
                max_batch_upload_bytes=effective_config.max_image_batch_upload_bytes,
            ),
            dependencies=[Depends(sync_request)],
        )
    if video_service is not None:
        application.include_router(
            create_videos_router(video_service), dependencies=[Depends(sync_request)]
        )
    if image_service is not None or video_service is not None:
        application.include_router(
            create_jobs_router(
                effective_config,
                effective_lifecycle,
                image_service,
                video_service,
                effective_metrics,
            )
        )
    _install_error_handlers(application)
    return application


def create_production_app() -> FastAPI:
    """Create the default ASGI app whose model loads lazily during worker startup."""
    config = RuntimeConfig.from_environ()
    metrics = MetricsRegistry()
    lifecycle = NativeRuntimeLifecycle(config, metrics=metrics)
    image_service: NativeImageApiServiceProxy | None = None
    video_service: VideoApiService | None = None
    if config.service_mode in {ServiceMode.IMAGE, ServiceMode.ALL}:
        image_service = NativeImageApiServiceProxy(lifecycle)
    if config.service_mode in {ServiceMode.VIDEO, ServiceMode.ALL}:
        video_service = NativeVideoApiServiceProxy(lifecycle)
    if image_service is None:
        return create_app(
            config=config,
            lifecycle=lifecycle,
            video_service=video_service,
            metrics=metrics,
            lifespan=native_lifespan,
        )

    from sam3_api.api.mcp import make_inference_server

    server = make_inference_server(image_service, lifecycle)
    mcp_http = server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        # Allow the configured binary limit after base64 expansion plus JSON metadata.
        max_request_body_size=4 * ((config.max_upload_bytes + 2) // 3) + 65536,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        # Nested ASGI apps don't receive their own startup/shutdown events.
        async with native_lifespan(application), server.session_manager.run():
            yield

    application = create_app(
        config=config,
        lifecycle=lifecycle,
        image_service=image_service,
        video_service=video_service,
        metrics=metrics,
        lifespan=lifespan,
    )
    # Dispatch the exact URL without a trailing-slash redirect or a catch-all mount.
    application.router.routes.append(
        Route("/mcp", mcp_http, methods=["GET", "POST", "DELETE"], include_in_schema=False)
    )
    return application


def _install_error_handlers(application: FastAPI) -> None:
    """Translate stable domain errors into concise JSON/HTTP responses."""

    @application.exception_handler(Sam3ApiError)
    async def handle_sam3_api_error(_: Request, error: Sam3ApiError) -> JSONResponse:
        """Keep operational/model errors structured without exposing tracebacks or tensors."""
        status_code = _status_for_error(error.code)
        headers: dict[str, str] = {}
        if error.retry_after_seconds is not None:
            headers["Retry-After"] = str(error.retry_after_seconds)
        return JSONResponse(
            status_code=status_code,
            content={
                "error": {
                    "code": error.code.value,
                    "message": error.message,
                    "retryable": error.retryable,
                }
            },
            headers=headers,
        )


def _status_for_error(code: ErrorCode) -> int:
    """Map transport-independent error codes to conservative HTTP semantics."""
    if code is ErrorCode.INVALID_REQUEST:
        return status.HTTP_422_UNPROCESSABLE_CONTENT
    if code is ErrorCode.SESSION_NOT_FOUND:
        return status.HTTP_404_NOT_FOUND
    if code is ErrorCode.SESSION_CONFLICT:
        return status.HTTP_409_CONFLICT
    if code in {ErrorCode.GPU_RECOVERING, ErrorCode.MODEL_UNAVAILABLE}:
        return status.HTTP_503_SERVICE_UNAVAILABLE
    if code is ErrorCode.EXECUTION_TIMEOUT:
        return status.HTTP_504_GATEWAY_TIMEOUT
    if code is ErrorCode.CANCELLED:
        return status.HTTP_409_CONFLICT
    if code in (ErrorCode.REQUEST_REJECTED, ErrorCode.QUEUE_TIMEOUT):
        return status.HTTP_429_TOO_MANY_REQUESTS
    return status.HTTP_503_SERVICE_UNAVAILABLE


# Default ASGI app for ``uvicorn sam3_api.main:app``.  Its lifespan, not this
# import, performs the local CUDA model build and warm-up.
app = create_production_app()
