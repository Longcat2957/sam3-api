"""Bounded, process-local inference jobs owned by one ASGI event loop."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from sam3_api.errors import ErrorCode, Sam3ApiError
from sam3_api.runtime.config import RuntimeConfig

_logger = logging.getLogger(__name__)
type JobKind = Literal["image", "image_batch", "video_propagation"]
type JobState = Literal["queued", "running", "cancelling", "cancelled", "succeeded", "failed"]


class JobError(BaseModel):
    """Safe public diagnostics for a failed operation."""

    code: str
    message: str
    retryable: bool


class JobInfo(BaseModel):
    """Pollable metadata. Counts refer to images or emitted video frames."""

    job_id: str = Field(default_factory=lambda: uuid4().hex)
    kind: JobKind
    status: JobState = "queued"
    completed: int = 0
    total: int | None
    error: JobError | None = None
    expires_at: datetime | None = None


class ResultTooLarge(Exception):
    """Raised before a job can retain more than its output budget."""


@dataclass(slots=True)
class Job:
    """A job never exposes a partial output to callers."""

    info: JobInfo
    limit: int
    output: bytearray = field(default_factory=bytearray)
    interrupt: Callable[[], Awaitable[None]] | None = None
    expiry: asyncio.TimerHandle | None = None

    def write(self, data: bytes) -> None:
        """Bound the encoded output incrementally, including JSON delimiters."""
        if len(self.output) + len(data) > self.limit:
            raise ResultTooLarge
        self.output.extend(data)

    @property
    def cancelling(self) -> bool:
        """Check for cancellation requested while an operation yielded control."""
        return self.info.status == "cancelling"

    @property
    def done(self) -> bool:
        """Check whether the job can be removed safely."""
        return self.info.status in ("succeeded", "cancelled", "failed")


type Operation = Callable[[Job], Awaitable[None]]


class JobQueue:
    """Execute jobs in FIFO order without bypassing the existing GPU admission policy."""

    def __init__(self, config: RuntimeConfig) -> None:
        """Allocate no tasks or loop-bound resources until the first submission."""
        self.config = config
        self._jobs: dict[str, Job] = {}
        self._pending: dict[str, Operation] = {}
        self._reading = 0
        self._runner: asyncio.Task[None] | None = None

    @contextmanager
    def reserve(self) -> Iterator[None]:
        """Count uploads while they are being detached from the HTTP request."""
        if len(self._jobs) + self._reading >= self.config.max_jobs:
            raise Sam3ApiError(
                ErrorCode.REQUEST_REJECTED,
                "All job slots are in use. Delete finished jobs or wait for expiry.",
                retryable=True,
                retry_after_seconds=1,
            )
        self._reading += 1
        try:
            yield
        finally:
            self._reading -= 1

    def submit(self, kind: JobKind, total: int | None, operation: Operation) -> JobInfo:
        """Commit a reserved slot and schedule work independently of the request."""
        info = JobInfo(kind=kind, total=total)
        self._jobs[info.job_id] = Job(info, self.config.max_job_result_bytes)
        self._pending[info.job_id] = operation
        if self._runner is None or self._runner.done():
            self._runner = asyncio.create_task(self._drain(), name="sam3-inference-jobs")
        return info.model_copy()

    def get(self, job_id: str) -> Job | None:
        """Return metadata and retained data while the ID is live."""
        return self._jobs.get(job_id)

    async def cancel(self, job: Job) -> None:
        """Drop queued work or ask an active computation to stop at a safe boundary."""
        if job.info.status == "queued":
            del self._pending[job.info.job_id]
            self._finish(job, "cancelled")
        elif job.info.status == "running":
            job.info.status = "cancelling"
            if job.interrupt is not None:
                await job.interrupt()

    def remove(self, job: Job) -> None:
        """Release a finished job immediately instead of waiting for its timer."""
        if job.expiry is not None:
            job.expiry.cancel()
        del self._jobs[job.info.job_id]

    async def close(self) -> None:
        """Stop submissions and settle active GPU work before the model is closed."""
        # Drop waiting jobs first. Interrupting the active video may yield control.
        for job in reversed(list(self._jobs.values())):
            await self.cancel(job)
        if self._runner is not None:
            await self._runner
        for job in list(self._jobs.values()):
            self.remove(job)

    def _finish(self, job: Job, state: JobState) -> None:
        job.interrupt = None
        job.info.status = state
        if state != "succeeded":
            job.output.clear()
        ttl = self.config.job_ttl_seconds
        job.info.expires_at = datetime.now(UTC) + timedelta(seconds=ttl)
        job.expiry = asyncio.get_running_loop().call_later(ttl, self.remove, job)

    async def _drain(self) -> None:
        while self._pending:
            job_id = next(iter(self._pending))
            # Pop the closure so completed jobs never retain uploaded images.
            await self._run(self._jobs[job_id], self._pending.pop(job_id))

    async def _run(self, job: Job, operation: Operation) -> None:
        job.info.status = "running"
        failure = None
        try:
            await operation(job)
        except Sam3ApiError as exc:
            failure = JobError(code=exc.code.value, message=exc.message, retryable=exc.retryable)
        except ResultTooLarge:
            failure = JobError(
                code="result_too_large",
                message=f"Result exceeds {job.limit} bytes. Use a smaller batch or stream.",
                retryable=False,
            )
        except Exception:
            _logger.exception("Inference job %s failed", job.info.job_id)
            failure = JobError(code="internal_error", message="Inference failed.", retryable=False)
        if job.cancelling:
            self._finish(job, "cancelled")
        elif failure is not None:
            job.info.error = failure
            self._finish(job, "failed")
        else:
            self._finish(job, "succeeded")
