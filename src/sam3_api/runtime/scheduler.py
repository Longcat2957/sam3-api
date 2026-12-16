"""One non-preemptive GPU scheduler per worker, shared by REST and MCP."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field

from sam3_api.errors import ErrorCode, Sam3ApiError
from sam3_api.runtime.config import RuntimeConfig
from sam3_api.runtime.metrics import MetricsRegistry

_logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Work:
    """Cooperative request limits propagated by asyncio.to_thread into native code."""

    deadline: float
    background: bool = False
    first_wait_until: float | None = None
    cancelled: threading.Event = field(default_factory=threading.Event)
    video_stop: threading.Event | None = None

    def stop_video(self) -> None:
        """Interrupt only the decoder owned by this request, even after a session reset."""
        if self.video_stop is not None:
            self.video_stop.set()

    def check(self) -> None:
        """Reject abandoned or expired work before another unit of inference."""
        if self.cancelled.is_set():
            raise Sam3ApiError(ErrorCode.CANCELLED, "Request cancelled.")
        if time.monotonic() >= self.deadline:
            raise Sam3ApiError(ErrorCode.EXECUTION_TIMEOUT, "Inference time limit exceeded.")


current_work: ContextVar[Work | None] = ContextVar("sam3_work", default=None)


def queue_timeout() -> Sam3ApiError:
    """Report a finite wait separately from an immediate capacity rejection."""
    return Sam3ApiError(
        ErrorCode.QUEUE_TIMEOUT, "GPU queue wait timed out.", retryable=True, retry_after_seconds=1
    )


class SerializedGpuExecutor:
    """Admit bounded synchronous traffic and the worker's sole background consumer.

    Each lane is FIFO. While both lanes are waiting, at most three synchronous
    calls may overtake a background call. No lock is held during model execution.
    """

    def __init__(
        self,
        config: RuntimeConfig,
        metrics: MetricsRegistry | None = None,
        fatal_exit: Callable[[int], None] = os._exit,
    ) -> None:
        """Keep one independent background wait slot for already accepted jobs."""
        self.config = config
        self.metrics = metrics
        self._fatal_exit = fatal_exit
        self._condition = threading.Condition()
        self._sync: deque[object] = deque()
        self._background: deque[object] = deque()
        self._active: object | None = None
        self._burst = 0

    def _publish(self) -> None:
        if self.metrics is not None:
            self.metrics.set_gpu_load(
                len(self._sync), len(self._background), self._active is not None
            )

    def _acquire(self, ticket: object, work: Work | None) -> None:
        background = work is not None and work.background
        lane = self._background if background else self._sync
        wait = self.config.async_wait_seconds if background else self.config.sync_wait_seconds
        deadline = time.monotonic() + wait
        if work is not None and work.first_wait_until is not None:
            deadline = min(deadline, work.first_wait_until)
        with self._condition:
            if not background and len(self._sync) >= self.config.max_queue_depth:
                raise Sam3ApiError(
                    ErrorCode.REQUEST_REJECTED,
                    "Synchronous GPU queue is full.",
                    retryable=True,
                    retry_after_seconds=1,
                )
            lane.append(ticket)
            self._publish()
            try:
                while True:
                    if work is not None:
                        work.check()
                        if background and work.video_stop is not None and work.video_stop.is_set():
                            raise Sam3ApiError(ErrorCode.CANCELLED, "Propagation stopped.")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise queue_timeout()
                    prefer_background = bool(self._background) and (
                        not self._sync or self._burst >= 3
                    )
                    next_lane = self._background if prefer_background else self._sync
                    if self._active is None and next_lane[0] is ticket:
                        lane.popleft()
                        self._active = ticket
                        self._burst = self._burst + 1 if not background and self._background else 0
                        if work is not None:
                            work.first_wait_until = None
                        self._publish()
                        return
                    # Check cancellation even if the current CUDA call is stuck.
                    self._condition.wait(min(remaining, 0.05))
            except BaseException:
                lane.remove(ticket)
                self._publish()
                self._condition.notify_all()
                raise

    def _watchdog(self, ticket: object) -> None:
        with self._condition:
            if self._active is not ticket:
                return
            _logger.critical(
                "GPU call exceeded %ss, exiting worker", self.config.gpu_watchdog_seconds
            )
            self._fatal_exit(70)

    def run[T](self, operation: Callable[[], T]) -> T:
        """Never release the execution slot until the native call has actually returned."""
        ticket = object()
        self._acquire(ticket, current_work.get())
        timer = threading.Timer(self.config.gpu_watchdog_seconds, self._watchdog, (ticket,))
        timer.daemon = True
        try:
            timer.start()
            return operation()
        finally:
            timer.cancel()
            with self._condition:
                self._active = None
                self._publish()
                self._condition.notify_all()
