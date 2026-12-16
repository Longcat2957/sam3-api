"""Health, runtime-profile, and Prometheus routes independent of model loading."""

from __future__ import annotations

from fastapi import APIRouter, status
from fastapi.responses import JSONResponse, Response

from sam3_api.api.contracts import (
    LivenessResponse,
    ReadinessResponse,
    RuntimeLimitsResponse,
    RuntimeModelResponse,
    RuntimeResponse,
)
from sam3_api.api.lifecycle import RuntimeLifecycle
from sam3_api.constants import PACKAGE_NAME, PACKAGE_VERSION, UPSTREAM_SAM3_REVISION
from sam3_api.runtime.config import RuntimeConfig, ServiceMode
from sam3_api.runtime.metrics import (
    PROMETHEUS_CONTENT_TYPE,
    MetricsRegistry,
    render_prometheus_metrics,
)


def create_operational_router(
    config: RuntimeConfig,
    lifecycle: RuntimeLifecycle,
    *,
    metrics: MetricsRegistry | None = None,
) -> APIRouter:
    """Create the four model-independent operational routes for one app instance."""
    router = APIRouter(tags=["operations"])

    @router.get(
        "/health/live",
        response_model=LivenessResponse,
        operation_id="get_liveness",
        summary="Check whether this worker process is alive",
    )
    async def get_liveness() -> LivenessResponse:
        """Report process liveness without requiring CUDA, weights, or warm-up."""
        return LivenessResponse(status="live")

    @router.get(
        "/health/ready",
        response_model=ReadinessResponse,
        responses={
            status.HTTP_503_SERVICE_UNAVAILABLE: {
                "description": "The worker is starting, draining, or failed.",
                "model": ReadinessResponse,
            }
        },
        operation_id="get_readiness",
        summary="Check whether this worker accepts new inference requests",
    )
    async def get_readiness() -> ReadinessResponse | JSONResponse:
        """Return 503 until the injected lifecycle explicitly reaches ``READY``."""
        runtime_state = lifecycle.runtime_state
        response = ReadinessResponse(
            status="ready" if runtime_state.accepts_new_requests else "not_ready",
            readiness=runtime_state.readiness,
            reason=runtime_state.reason,
        )
        if runtime_state.accepts_new_requests:
            return response
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=response.model_dump(mode="json"),
        )

    @router.get(
        "/v1/runtime",
        response_model=RuntimeResponse,
        operation_id="get_runtime_profile",
        summary="Read the configured service profile and local model provenance",
    )
    async def get_runtime_profile() -> RuntimeResponse:
        """Return configuration metadata without touching model files or CUDA."""
        return RuntimeResponse(
            api_version="v1",
            package_name=PACKAGE_NAME,
            package_version=PACKAGE_VERSION,
            code_revision=UPSTREAM_SAM3_REVISION,
            service_mode=config.service_mode,
            readiness=lifecycle.runtime_state.readiness,
            capabilities=_capabilities_for(config.service_mode),
            limits=RuntimeLimitsResponse(
                max_queue_depth=config.max_queue_depth,
                sync_wait_seconds=config.sync_wait_seconds,
                async_wait_seconds=config.async_wait_seconds,
                sync_timeout_seconds=config.sync_timeout_seconds,
                job_timeout_seconds=config.job_timeout_seconds,
                gpu_watchdog_seconds=config.gpu_watchdog_seconds,
                job_max_retries=config.job_max_retries,
                max_jobs=config.max_jobs,
                job_ttl_seconds=config.job_ttl_seconds,
                max_job_result_bytes=config.max_job_result_bytes,
                session_ttl_seconds=config.session_ttl_seconds,
                max_image_sessions=config.max_image_sessions,
                max_video_sessions=config.max_video_sessions,
                max_video_objects_per_session=config.max_video_objects_per_session,
                max_upload_bytes=config.max_upload_bytes,
                max_image_batch_items=config.max_image_batch_items,
                max_image_batch_upload_bytes=config.max_image_batch_upload_bytes,
                max_image_pixels=config.max_image_pixels,
                max_video_frames=config.max_video_frames,
            ),
            model=RuntimeModelResponse(
                checkpoint_filename=config.checkpoint_filename,
                asset_contract="models.lock.json",
                revision="local-sha256-manifest",
            ),
        )

    @router.get(
        "/metrics",
        response_class=Response,
        responses={
            status.HTTP_200_OK: {
                "content": {"text/plain": {"schema": {"type": "string"}}},
                "description": "Prometheus text exposition format.",
            }
        },
        operation_id="get_prometheus_metrics",
        summary="Expose process and readiness metrics for Prometheus",
    )
    async def get_metrics() -> Response:
        """Render current process state in Prometheus's plain-text exposition format."""
        content = render_prometheus_metrics(config, lifecycle.runtime_state, registry=metrics)
        return Response(content=content, headers={"Content-Type": PROMETHEUS_CONTENT_TYPE})

    return router


def _capabilities_for(service_mode: ServiceMode) -> tuple[str, ...]:
    """Describe enabled future inference domains without claiming model readiness."""
    if service_mode is ServiceMode.IMAGE:
        return ("image",)
    if service_mode is ServiceMode.VIDEO:
        return ("video",)
    return ("image", "video")
