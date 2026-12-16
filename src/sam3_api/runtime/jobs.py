"""Bounded, process-local inference jobs owned by one ASGI event loop."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import uuid4
from weakref import WeakValueDictionary

from pydantic import BaseModel, Field

from sam3_api.errors import ErrorCode, Sam3ApiError, TransientAdmissionError
from sam3_api.runtime.config import RuntimeConfig
from sam3_api.runtime.metrics import MetricsRegistry
from sam3_api.runtime.scheduler import Work, current_work, queue_timeout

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
    retries: int = 0
    total: int | None
    error: JobError | None = None
    expires_at: datetime | None = None


class ResultTooLarge(Exception):
    """Raised before a job can retain more than its output budget."""


@dataclass(slots=True)
class Job:
    """A job never exposes a partial output to callers."""

    info: JobInfo
    config: RuntimeConfig
    metrics: MetricsRegistry
    work: Work
    key: str | None
    digest: bytes | None
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    output: bytearray = field(default_factory=bytearray)
    interrupt: Callable[[], Awaitable[None]] | None = None
    expiry: asyncio.TimerHandle | None = None

    def write(self, data: bytes) -> None:
        """Bound the encoded output incrementally, including JSON delimiters."""
        if len(self.output) + len(data) > self.config.max_job_result_bytes:
            raise ResultTooLarge
        self.output.extend(data)

    async def attempt[T](self, start: Callable[[], Awaitable[T]]) -> T:
        """Retry a rejected admission, never a partially executed GPU operation."""
        while True:
            self.work.check()
            if (
                self.work.first_wait_until is not None
                and time.monotonic() >= self.work.first_wait_until
            ):
                raise queue_timeout()
            try:
                return await start()
            except TransientAdmissionError as exc:
                if not exc.retryable or self.info.retries >= self.config.job_max_retries:
                    raise
                delay = exc.retry_after_seconds or min(2.0, 0.25 * 2 ** min(3, self.info.retries))
                with suppress(TimeoutError):
                    await asyncio.wait_for(
                        self.wake.wait(), min(delay, self.work.deadline - time.monotonic())
                    )
                self.work.check()
                self.info.retries += 1
                self.metrics.record_job_retry()

    @property
    def cancelling(self) -> bool:
        """Check for cancellation requested while an operation yielded control."""
        stop = self.work.video_stop
        return self.info.status == "cancelling" or (stop is not None and stop.is_set())

    @property
    def done(self) -> bool:
        """Check whether the job can be removed safely."""
        return self.info.status in ("succeeded", "cancelled", "failed")


type Operation = Callable[[Job], Awaitable[None]]


class JobQueue:
    """Execute jobs in FIFO order without bypassing the existing GPU admission policy."""

    def __init__(self, config: RuntimeConfig, metrics: MetricsRegistry) -> None:
        """Allocate no tasks or loop-bound resources until the first submission."""
        self.config = config
        self.metrics = metrics
        self._keys: dict[str, Job] = {}
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._jobs: dict[str, Job] = {}
        self._pending: dict[str, Operation] = {}
        self._reading = 0
        self._runner: asyncio.Task[None] | None = None

    def _publish(self, failure: str | None = None) -> None:
        self.metrics.set_jobs(Counter(j.info.status for j in self._jobs.values()), failure)

    @asynccontextmanager
    async def reserve(self, key: str | None) -> AsyncIterator[Job | None]:
        """Serialize same-key uploads and allow replays even when all slots are full."""
        lock = self._locks.setdefault(key, asyncio.Lock()) if key else asyncio.Lock()
        async with lock:
            existing = self._keys.get(key) if key else None
            if existing is None and len(self._jobs) + self._reading >= self.config.max_jobs:
                raise Sam3ApiError(
                    ErrorCode.REQUEST_REJECTED,
                    "All job slots are in use. Delete finished jobs or wait for expiry.",
                    retryable=True,
                    retry_after_seconds=1,
                )
            self._reading += 1
            try:
                yield existing
            finally:
                self._reading -= 1

    def submit(
        self,
        kind: JobKind,
        total: int | None,
        operation: Operation,
        key: str | None,
        digest: bytes | None,
    ) -> JobInfo:
        """Commit a reserved slot and schedule work independently of the request."""
        info = JobInfo(kind=kind, total=total)
        wait = self.config.async_wait_seconds
        work = Work(float("inf"), background=True, first_wait_until=time.monotonic() + wait)
        job = Job(info, self.config, self.metrics, work, key, digest)
        self._jobs[info.job_id] = job
        if key:
            self._keys[key] = job
        self._pending[info.job_id] = operation
        job.expiry = asyncio.get_running_loop().call_later(wait, self._expire_wait, job)
        self._publish()
        if self._runner is None or self._runner.done():
            self._runner = asyncio.create_task(self._drain(), name="sam3-inference-jobs")
        return info.model_copy()

    def _expire_wait(self, job: Job) -> None:
        if self._pending.pop(job.info.job_id, None) is not None:
            self._fail(job, queue_timeout())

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
            job.work.cancelled.set()
            job.wake.set()
            self._publish()
            if job.work.video_stop is not None:
                job.work.stop_video()
            elif job.interrupt is not None:
                await job.interrupt()

    def remove(self, job: Job) -> None:
        """Release a finished job immediately instead of waiting for its timer."""
        if job.expiry is not None:
            job.expiry.cancel()
        del self._jobs[job.info.job_id]
        if job.key:
            del self._keys[job.key]
        self._publish()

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
        if job.expiry is not None:
            job.expiry.cancel()
        job.interrupt = None
        job.info.status = state
        if state != "succeeded":
            job.output.clear()
        ttl = self.config.job_ttl_seconds
        job.info.expires_at = datetime.now(UTC) + timedelta(seconds=ttl)
        job.expiry = asyncio.get_running_loop().call_later(ttl, self.remove, job)

        self._publish(job.info.error.code if job.info.error else None)

    def _fail(self, job: Job, exc: Sam3ApiError) -> None:
        job.info.error = JobError(code=exc.code.value, message=exc.message, retryable=exc.retryable)
        self._finish(job, "failed")

    async def _drain(self) -> None:
        while self._pending:
            job_id = next(iter(self._pending))
            # Pop the closure so completed jobs never retain uploaded images.
            await self._run(self._jobs[job_id], self._pending.pop(job_id))

    async def _run(self, job: Job, operation: Operation) -> None:
        if job.expiry is not None:
            job.expiry.cancel()
        now = time.monotonic()
        if job.work.first_wait_until is not None and now >= job.work.first_wait_until:
            self._fail(job, queue_timeout())
            return
        job.work.deadline = now + self.config.job_timeout_seconds
        job.expiry = asyncio.get_running_loop().call_later(
            self.config.job_timeout_seconds, job.work.stop_video
        )
        job.info.status = "running"
        self._publish()
        token = current_work.set(job.work)
        failure = None
        try:
            await operation(job)
            job.work.check()
        except Sam3ApiError as exc:
            failure = JobError(code=exc.code.value, message=exc.message, retryable=exc.retryable)
        except ResultTooLarge:
            failure = JobError(
                code="result_too_large",
                message=f"Result exceeds {self.config.max_job_result_bytes} bytes.",
                retryable=False,
            )
        except Exception:
            _logger.exception("Inference job %s failed", job.info.job_id)
            failure = JobError(code="internal_error", message="Inference failed.", retryable=False)
        finally:
            current_work.reset(token)
        if job.work.cancelled.is_set() or (
            job.cancelling and (failure is None or failure.code == ErrorCode.CANCELLED)
        ):
            self._finish(job, "cancelled")
        elif failure is not None:
            job.info.error = failure
            self._finish(job, "failed")
        else:
            self._finish(job, "succeeded")
