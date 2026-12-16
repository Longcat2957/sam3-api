"""HTTP 202 submission and polling for bounded, worker-local inference jobs."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from functools import partial
from typing import Annotated, Any, cast

from fastapi import (
    APIRouter,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Path,
    Response,
    UploadFile,
)

from sam3_api.api.contracts import ImageSegmentationsResponse, VideoPropagationRequest
from sam3_api.api.images import ImageApiService, ImageInput, read_batch_inputs, read_image_input
from sam3_api.api.invoke import invoke
from sam3_api.api.lifecycle import RuntimeLifecycle
from sam3_api.api.videos import (
    MAX_SESSION_ID,
    VideoApiService,
    VideoPropagationEventStream,
    encode_ndjson,
)
from sam3_api.errors import ErrorCode, Sam3ApiError
from sam3_api.runtime.config import RuntimeConfig
from sam3_api.runtime.jobs import Job, JobInfo, JobKind, JobQueue, Operation, ResultTooLarge
from sam3_api.runtime.metrics import MetricsRegistry

type IdempotencyKey = Annotated[
    str | None, Header(alias="Idempotency-Key", pattern=r"^[!-~]{1,128}$")
]


def _digest(parts: list[bytes]) -> bytes:
    """Hash image boundaries and canonical prompt JSON independently of multipart framing."""
    digest = hashlib.sha256()
    for part in parts:
        digest.update(len(part).to_bytes(8))
        digest.update(part)
    return digest.digest()


async def _segment(job: Job, service: ImageApiService, inputs: list[ImageInput]) -> None:
    job.write(b'{"items":[')
    for payload, prompt in inputs:
        result = await job.attempt(partial(invoke, service.segment, payload, prompt))
        if job.cancelling:
            return
        if job.info.completed:
            job.write(b",")
        encoded = await asyncio.to_thread(result.model_dump_json)
        if job.cancelling:
            return
        job.write(encoded.encode())
        job.info.completed += 1
    job.write(b"]}")


async def _propagate(
    job: Job, service: VideoApiService, session_id: int, request: VideoPropagationRequest
) -> None:
    # Install cancellation only after this job owns the session's propagation.
    events = cast(
        VideoPropagationEventStream,
        await job.attempt(lambda: invoke(service.propagate, session_id, request)),
    )

    async def stop() -> None:
        if job.work.video_stop is not None:
            job.work.stop_video()
        else:
            with suppress(Sam3ApiError):
                await invoke(service.cancel_propagation, session_id)

    job.interrupt = stop
    try:
        if job.cancelling:
            await stop()
        async for line in encode_ndjson(events):
            if job.cancelling:
                break
            job.work.check()
            job.write(line)
            job.info.completed += 1
    except ResultTooLarge:
        await stop()
        raise
    finally:
        job.interrupt = None
        close = getattr(events, "aclose", None) or getattr(events, "close", None)
        if close is not None:
            await invoke(close)


def create_jobs_router(
    config: RuntimeConfig,
    lifecycle: RuntimeLifecycle,
    image_service: ImageApiService | None,
    videos: VideoApiService | None,
    metrics: MetricsRegistry,
) -> APIRouter:
    """Attach submissions only for enabled domains and share a single FIFO between them."""
    queue = JobQueue(config, metrics)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await queue.close()

    router = APIRouter(prefix="/v1", tags=["jobs"], lifespan=lifespan)
    submission_errors: dict[int | str, dict[str, Any]] = {
        409: {"description": "Idempotency key reused with different input"},
        410: {"description": "Job removed while replaying a submission"},
        429: {"description": "All job slots are in use"},
        503: {"description": "Worker is not ready"},
    }

    async def accept(
        response: Response,
        kind: JobKind,
        total: int | None,
        operation: Operation,
        key: str | None,
        existing: Job | None,
        parts: list[bytes],
    ) -> JobInfo:
        digest = await asyncio.to_thread(_digest, [kind.encode(), *parts]) if key else None
        if existing is not None:
            if digest != existing.digest:
                raise HTTPException(409, "Idempotency-Key already used for different input")
            if queue.get(existing.info.job_id) is None:
                raise HTTPException(410, "Job expired or was deleted during replay")
            info = existing.info.model_copy()
        else:
            if not lifecycle.runtime_state.accepts_new_requests:
                raise Sam3ApiError(
                    ErrorCode.MODEL_UNAVAILABLE, "Worker is not ready.", retryable=True
                )
            info = queue.submit(kind, total, operation, key, digest)
        response.headers["Location"] = f"/v1/jobs/{info.job_id}"
        response.headers["Retry-After"] = "1"
        return info

    def find(job_id: str) -> Job:
        job = queue.get(job_id)
        if job is None:
            raise HTTPException(404, "Unknown or expired job")
        return job

    if image_service is not None:

        @router.post("/async/images/segmentations", status_code=202, responses=submission_errors)
        async def submit_image(
            response: Response,
            image: Annotated[UploadFile, File()],
            request_json: Annotated[str, Form()],
            key: IdempotencyKey = None,
        ) -> JobInfo:
            """Queue one image using the synchronous segmentation form fields."""
            async with queue.reserve(key) as existing:
                item = await read_image_input(image, request_json, image_service.max_upload_bytes)
                return await accept(
                    response,
                    "image",
                    1,
                    lambda job: _segment(job, image_service, [item]),
                    key,
                    existing,
                    [item[0], item[1].model_dump_json().encode()] if key else [],
                )

        @router.post(
            "/async/image-batches/segmentations", status_code=202, responses=submission_errors
        )
        async def submit_image_batch(
            response: Response,
            images: Annotated[list[UploadFile], File()],
            requests_json: Annotated[str, Form()],
            key: IdempotencyKey = None,
        ) -> JobInfo:
            """Queue an ordered batch after validating all prompts and upload limits."""
            async with queue.reserve(key) as existing:
                inputs = await read_batch_inputs(
                    images,
                    requests_json,
                    image_service.max_upload_bytes,
                    config.max_image_batch_items,
                    config.max_image_batch_upload_bytes,
                )
                return await accept(
                    response,
                    "image_batch",
                    len(inputs),
                    lambda job: _segment(job, image_service, inputs),
                    key,
                    existing,
                    [p for img, prompt in inputs for p in (img, prompt.model_dump_json().encode())]
                    if key
                    else [],
                )

    if videos is not None:

        @router.post(
            "/async/videos/sessions/{session_id}/propagations",
            status_code=202,
            responses=submission_errors,
        )
        async def submit_video_propagation(
            response: Response,
            session_id: Annotated[int, Path(ge=1, le=MAX_SESSION_ID)],
            request: VideoPropagationRequest,
            key: IdempotencyKey = None,
        ) -> JobInfo:
            """Queue propagation for an existing prompted session. Keep it alive until done."""
            async with queue.reserve(key) as existing:
                return await accept(
                    response,
                    "video_propagation",
                    None,
                    lambda job: _propagate(job, videos, session_id, request),
                    key,
                    existing,
                    [str(session_id).encode(), request.model_dump_json().encode()],
                )

    @router.get("/jobs/{job_id}")
    async def get_job(job_id: str, response: Response) -> JobInfo:
        """Read progress and a terminal error without fetching masks."""
        job = find(job_id)
        if not job.done:
            response.headers["Retry-After"] = "1"
        return job.info

    result_content: dict[str, Any] = {}
    if image_service is not None:
        result_content["model"] = ImageSegmentationsResponse
    if videos is not None:
        result_content["content"] = {"application/x-ndjson": {"schema": {"type": "string"}}}

    @router.get(
        "/jobs/{job_id}/result",
        response_class=Response,
        responses={
            200: result_content,
            202: {"model": JobInfo, "description": "Job is not finished"},
            409: {"description": "Job failed or was cancelled"},
        },
    )
    async def get_job_result(job_id: str) -> Response:
        """Download complete image JSON or video NDJSON, or poll again after HTTP 202."""
        job = find(job_id)
        if not job.done:
            return Response(
                job.info.model_dump_json(),
                status_code=202,
                headers={"Retry-After": "1"},
                media_type="application/json",
            )
        if job.info.status != "succeeded":
            raise HTTPException(409, job.info.model_dump(mode="json"))
        video = job.info.kind == "video_propagation"
        return Response(
            memoryview(job.output),
            media_type="application/x-ndjson" if video else "application/json",
        )

    @router.post("/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str) -> JobInfo:
        """Request cooperative cancellation. Repeating this never starts new work."""
        job = find(job_id)
        await queue.cancel(job)
        return job.info

    @router.delete("/jobs/{job_id}", status_code=204)
    async def delete_job(job_id: str) -> Response:
        """Free the slot and output of a finished, failed or cancelled job."""
        job = find(job_id)
        if not job.done:
            raise HTTPException(409, "Cancel the job and wait for it to finish before deleting")
        queue.remove(job)
        return Response(status_code=204)

    return router
