"""Model-independent, stateful video tracking application service.

The service is intentionally the boundary between a native SAM 3 video tracker
and transport adapters.  It owns staging/decode lifetime, numeric session and
object IDs, original-pixel prompt validation, propagation cancellation, CUDA
recovery cleanup, and portable COCO RLE serialization.  It does *not* know how
SAM 3 represents text, temporal memory, or frame embeddings internally.

``VideoTracker`` is the deliberately small native implementation contract.  A
tracker receives the existing sequential ``VideoFrame`` object and original
pixel prompts, then returns CPU binary masks.  This makes the core service
usable with CPU fakes in unit tests while leaving the model implementation free
to own CUDA tensors and SAM 3-specific temporal state behind its session token.
"""

from __future__ import annotations

import gc
import math
import os
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Literal, Protocol, TypeVar

import numpy as np

from sam3_api.errors import ErrorCode, Sam3ApiError
from sam3_api.media.video import VideoDecodeCancelled, VideoDecodeError, VideoFrame, VideoProbe
from sam3_api.runtime.config import RuntimeConfig
from sam3_api.runtime.gpu import (
    FatalCudaContextError,
    GpuFaultKind,
    GpuMemorySnapshot,
    GpuRecoveryController,
    classify_cuda_fault,
)
from sam3_api.runtime.metrics import (
    GpuMemorySample,
    MetricsRegistry,
    RequestDomain,
    RequestOutcome,
)
from sam3_api.runtime.sessions import ManagedSession, SessionStore
from sam3_api.serialization.rle import CocoCompressedRle, RleCodecError, encode_binary_mask

if TYPE_CHECKING:
    from sam3_api.api.contracts import (
        VideoObjectSegmentationResponse,
        VideoPromptRequest,
        VideoPromptResponse,
        VideoPropagationFrameEvent,
        VideoPropagationRequest,
        VideoSessionResponse,
    )

type PixelBox = tuple[float, float, float, float]
"""One original-frame ``(x0, y0, x1, y1)`` pixel box."""

type PixelPoint = tuple[float, float, int]
"""One original-frame ``(x, y, foreground_or_background_label)`` point."""

type PropagationDirection = Literal["forward", "backward", "both"]
"""Public propagation direction accepted by the application service."""

type TrackerDirection = Literal["forward", "backward"]
"""One concrete temporal direction passed to a native tracker step."""

ResultValue = TypeVar("ResultValue")
_FATAL_CUDA_EXIT_CODE = 70
_MAX_SIGNED_INT64 = 2**63 - 1
_UNSET_TRACKER_STATE = object()


class PreparedVideoHandle(Protocol):
    """Minimal owned staged-video surface required by this service.

    ``media.video.PreparedVideo`` implements this protocol.  Keeping it
    structural lets CPU tests supply an in-memory frame sequence without
    FFmpeg, temporary files, or a native model.
    """

    @property
    def probe(self) -> VideoProbe:
        """Return bounded source metadata discovered during staging."""

    def iter_frames(
        self,
        *,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> Iterator[VideoFrame]:
        """Yield source frames sequentially and honor a cancellation callback."""

    def close(self) -> None:
        """Stop decoding and release temporary input resources idempotently."""


class VideoInputDecoder(Protocol):
    """Bounded upload decoder used by the service and replaceable in CPU tests."""

    def open_bytes(
        self,
        payload: bytes,
        filename: str,
        *,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> PreparedVideoHandle:
        """Stage and probe one uploaded video, returning an owned handle."""


class GpuOperationExecutor(Protocol):
    """Run one callable under an optionally shared serialized GPU queue.

    The all-in-one profile can inject the same executor used by the image
    service, ensuring image and video work cannot create concurrent VRAM peaks.
    """

    def run(self, operation: Callable[[], ResultValue]) -> ResultValue:
        """Execute one operation or raise a queue/admission failure."""


@dataclass(frozen=True, slots=True)
class VideoTrackerPrompt:
    """One transport-neutral prompt passed to the native video tracker.

    All geometry is in original video-frame pixels.  ``text`` deliberately
    remains untouched: a tracker can implement SAM 3 text semantics exactly as
    supported by its native predictor instead of the service guessing how text
    combines with points or boxes.
    """

    object_id: int
    frame_index: int
    text: str | None
    positive_boxes_xyxy: tuple[PixelBox, ...] = ()
    negative_boxes_xyxy: tuple[PixelBox, ...] = ()
    points_xy_label: tuple[PixelPoint, ...] = ()


@dataclass(frozen=True, slots=True)
class VideoTrackedObject:
    """One native tracker result before portable response serialization.

    The mask must be a CPU two-dimensional binary NumPy array in original frame
    dimensions.  Requiring that boundary prevents a streamed API response from
    retaining CUDA tensors after its RLE has been encoded.
    """

    object_id: int
    score: float
    box_xyxy: PixelBox
    mask: np.ndarray


class VideoTracker(Protocol):
    """Native SAM 3 video surface intentionally isolated from HTTP and FFmpeg.

    A tracker owns all SAM 3-specific frame embedding and temporal-memory
    details behind its opaque state object.  ``advance_frame`` is invoked once
    per emitted decoded frame, object, and concrete direction; it may return
    ``None`` when no mask should be emitted for that object/frame.
    """

    def create_session(self, probe: VideoProbe) -> object:
        """Allocate one tracker-private state object for a staged source video."""

    def prompt_frame(
        self,
        state: object,
        frame: VideoFrame,
        prompt: VideoTrackerPrompt,
    ) -> VideoTrackedObject:
        """Add or refine one object prompt on one decoded source frame."""

    def advance_frame(
        self,
        state: object,
        frame: VideoFrame,
        object_id: int,
        *,
        direction: TrackerDirection,
    ) -> VideoTrackedObject | None:
        """Advance one object through exactly one decoded frame in one direction."""

    def remove_object(self, state: object, object_id: int) -> None:
        """Release all tracker state attached to one session-local object ID."""

    def reset(self, state: object) -> None:
        """Clear prompt and temporal state while retaining the source session."""

    def close(self, state: object) -> None:
        """Release all model-side state for a detached session idempotently."""


@dataclass(frozen=True, slots=True)
class VideoPromptInput:
    """Transport-neutral prompt for an existing or newly allocated object."""

    frame_index: int
    object_id: int | None = None
    text: str | None = None
    positive_boxes_xyxy: tuple[PixelBox, ...] = ()
    negative_boxes_xyxy: tuple[PixelBox, ...] = ()
    points_xy_label: tuple[PixelPoint, ...] = ()


@dataclass(frozen=True, slots=True)
class VideoPropagationInput:
    """Transport-neutral propagation scope and temporal direction."""

    direction: PropagationDirection
    start_frame_index: int | None = None
    object_ids: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class VideoObjectSegmentation:
    """One JSON-safe tracked object result in original video-frame space."""

    object_id: int
    score: float
    box_xyxy: PixelBox
    mask: CocoCompressedRle


@dataclass(frozen=True, slots=True)
class VideoPromptResult:
    """Immediate initial/refined mask after applying one video prompt."""

    frame_index: int
    object: VideoObjectSegmentation


@dataclass(frozen=True, slots=True)
class VideoPropagationFrame:
    """One ordered frame event for an NDJSON or CLI propagation consumer."""

    frame_index: int
    objects: tuple[VideoObjectSegmentation, ...]
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class VideoSessionSummary:
    """Public metadata for one process-local staged-video/tracker session."""

    session_id: int
    original_width: int
    original_height: int
    frame_count: int
    frames_per_second: float
    duration_seconds: float
    created_at: datetime
    expires_at: datetime
    has_active_propagation: bool


@dataclass(slots=True)
class _PropagationState:
    """One session's cancellable propagation reservation."""

    cancelled: threading.Event = field(default_factory=threading.Event)


@dataclass(frozen=True, slots=True)
class _SpoolFrameOffset:
    """Small disk-spool index entry for one frame retained only for reverse traversal."""

    index: int
    timestamp_seconds: float
    offset: int


@dataclass(slots=True)
class _VideoSessionValue:
    """Private staged input, tracker token, and bounded object state."""

    prepared_video: PreparedVideoHandle
    tracker_state: object
    created_at: datetime
    expires_at: datetime
    objects: set[int] = field(default_factory=set)
    prompt_frames: dict[int, int] = field(default_factory=dict)
    next_object_id: int = 1
    active_propagation: _PropagationState | None = None
    closed: bool = False
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)


class VideoPropagationConflictError(Sam3ApiError):
    """Raised when one session already has an operation that cannot race safely."""

    def __init__(self, message: str = "video session already has an active propagation") -> None:
        """Create a stable conflict without exposing tracker internals."""
        super().__init__(code=ErrorCode.SESSION_CONFLICT, message=message, retryable=True)


class _SerializedVideoExecutor:
    """Default bounded serialized executor for a standalone video worker."""

    def __init__(
        self,
        max_queue_depth: int,
        *,
        on_depth_changed: Callable[[int], None] | None = None,
    ) -> None:
        """Reserve one running slot plus a bounded number of waiting operations."""
        if max_queue_depth <= 0:
            raise ValueError("max_queue_depth must be positive")
        self._max_queue_depth = max_queue_depth
        self._slots = threading.BoundedSemaphore(max_queue_depth + 1)
        self._execution_lock = threading.Lock()
        self._depth_lock = threading.Lock()
        self._depth = 0
        self._on_depth_changed = on_depth_changed

    def run(self, operation: Callable[[], ResultValue]) -> ResultValue:
        """Run one operation serially or reject it before model work begins."""
        if not self._slots.acquire(blocking=False):
            raise Sam3ApiError(
                code=ErrorCode.REQUEST_REJECTED,
                message=f"GPU request queue is full (waiting limit: {self._max_queue_depth})",
                retryable=True,
                retry_after_seconds=1,
            )
        self._change_depth(1)
        try:
            with self._execution_lock:
                return operation()
        finally:
            self._change_depth(-1)
            self._slots.release()

    def _change_depth(self, delta: int) -> None:
        """Publish bounded running-plus-waiting depth without affecting execution."""
        with self._depth_lock:
            self._depth += delta
            depth = self._depth
        callback = self._on_depth_changed
        if callback is None:
            return
        try:
            callback(depth)
        except Exception:
            # Metrics must never prevent inference cleanup or release a queue slot late.
            return


class VideoApplicationService:
    """Own bounded video sessions around an injected native tracker implementation.

    ``executor`` and ``recovery_cleanup`` are integration hooks for an ``all``
    profile.  Passing the same executor as the image service serializes every
    GPU call across both domains.  The cleanup callback lets a video OOM clear
    sibling image sessions before the shared recovery controller probes CUDA.
    """

    def __init__(
        self,
        tracker: VideoTracker,
        decoder: VideoInputDecoder,
        config: RuntimeConfig,
        gpu_recovery: GpuRecoveryController,
        *,
        executor: GpuOperationExecutor | None = None,
        recovery_cleanup: Callable[[], None] | None = None,
        warm_up_operation: Callable[[], None] | None = None,
        metrics: MetricsRegistry | None = None,
        fatal_exit: Callable[[int], None] = os._exit,
        session_clock: Callable[[], float] = time.monotonic,
        utc_now: Callable[[], datetime] | None = None,
    ) -> None:
        """Create a process-local service without decoding or loading a model yet."""
        self._tracker = tracker
        self._decoder = decoder
        self._config = config
        self._gpu_recovery = gpu_recovery
        self._metrics = metrics
        self._recovery_cleanup = recovery_cleanup
        self._warm_up_operation = warm_up_operation
        self._fatal_exit = fatal_exit
        self._session_clock = session_clock
        self._utc_now = _utc_now if utc_now is None else utc_now
        self._executor: GpuOperationExecutor = (
            _SerializedVideoExecutor(
                config.max_queue_depth,
                on_depth_changed=(metrics.set_queue_depth if metrics is not None else None),
            )
            if executor is None
            else executor
        )
        self._sessions: SessionStore[_VideoSessionValue] = SessionStore(
            max_sessions=config.max_video_sessions,
            ttl_seconds=config.session_ttl_seconds,
            dispose=self._dispose_session,
            clock=session_clock,
        )
        if metrics is not None:
            metrics.set_active_sessions(RequestDomain.VIDEO, 0)
            if executor is None:
                metrics.set_queue_depth(0)

    @property
    def active_session_count(self) -> int:
        """Return the current number of retained process-local video sessions."""
        return self._sessions.active_count

    @property
    def max_upload_bytes(self) -> int:
        """Expose the multipart byte limit to a thin HTTP adapter."""
        return self._config.max_upload_bytes

    def warm_up(self) -> None:
        """Run optional native warm-up through normal serialized CUDA handling."""
        operation = self._warm_up_operation
        if operation is None:
            return
        self._run_gpu(operation, require_ready=False)
        self._refresh_runtime_metrics()

    def create_session(self, video_bytes: bytes, filename: str | None) -> VideoSessionSummary:
        """Stage/probe one upload, create tracker state, and return a numeric session."""
        return self._record_video_request(lambda: self._create_session(video_bytes, filename))

    def get_session(self, session_id: int) -> VideoSessionSummary:
        """Read and touch one live session without decoding or running the tracker."""
        return self._record_video_request(
            lambda: self._touch_record(self._sessions.get(session_id))
        )

    def add_prompt(self, session_id: int, request: VideoPromptInput) -> VideoPromptResult:
        """Add/refine one object prompt after sequentially locating its source frame."""
        return self._record_video_request(lambda: self._add_prompt(session_id, request))

    def propagate(
        self,
        session_id: int,
        request: VideoPropagationInput,
    ) -> Iterator[VideoPropagationFrame]:
        """Reserve the session's one stream and lazily emit ordered tracking events.

        ``both`` emits the anchor frame and earlier frames in backward order,
        then frames after the anchor in forward order.  The anchor is emitted
        once only. Selected objects must share one prompt anchor; an omitted
        start index chooses that common anchor, while an explicit one must
        equal it. This avoids silently inventing causal temporal state.
        """
        started_at = time.perf_counter()
        try:
            stream, state = self._begin_propagation(session_id, request)
        except BaseException as error:
            self._record_request_metric(
                _metric_outcome_for_error(error),
                time.perf_counter() - started_at,
            )
            self._refresh_runtime_metrics()
            raise
        return self._metered_propagation(stream, state, started_at)

    def cancel_propagation(self, session_id: int) -> None:
        """Ask the session's active stream to stop; an absent stream is a no-op."""

        def cancel() -> None:
            record = self._sessions.get(session_id)
            self._touch_record(record)
            with record.value.lock:
                if record.value.active_propagation is not None:
                    record.value.active_propagation.cancelled.set()

        self._record_video_request(cancel)

    def delete_object(self, session_id: int, object_id: int) -> None:
        """Remove one numeric object and release native state while no stream is active."""

        def delete() -> None:
            record = self._sessions.get(session_id)
            self._touch_record(record)
            value = record.value

            def remove_from_tracker() -> None:
                # Lock order is deliberately GPU executor -> session lock. CUDA
                # recovery owns the executor while it tears down every session,
                # so holding a session lock while waiting for the executor would
                # deadlock with an OOM in another request.
                with value.lock:
                    self._raise_if_closed(value)
                    self._raise_if_propagating(value)
                    self._validate_object_id(object_id)
                    if object_id not in value.objects:
                        raise Sam3ApiError(
                            code=ErrorCode.SESSION_NOT_FOUND,
                            message=(
                                f"object {object_id} was not found in video session "
                                f"{session_id}"
                            ),
                        )
                    self._tracker.remove_object(value.tracker_state, object_id)
                    value.objects.remove(object_id)
                    value.prompt_frames.pop(object_id, None)

            self._run_gpu(remove_from_tracker)

        self._record_video_request(delete)

    def reset_session(self, session_id: int) -> VideoSessionSummary:
        """Clear all tracked objects while retaining the staged source video."""

        def reset() -> VideoSessionSummary:
            record = self._sessions.get(session_id)
            self._touch_record(record)
            value = record.value

            def reset_tracker() -> VideoSessionSummary:
                # See ``delete_object`` for the required executor -> session
                # lock order shared by every tracker mutation.
                with value.lock:
                    self._raise_if_closed(value)
                    self._raise_if_propagating(value)
                    self._tracker.reset(value.tracker_state)
                    value.objects.clear()
                    value.prompt_frames.clear()
                    value.next_object_id = 1
                    return _session_summary(record)

            return self._run_gpu(reset_tracker)

        return self._record_video_request(reset)

    def delete_session(self, session_id: int) -> None:
        """Detach and eagerly close one session, cancelling any active stream."""
        self._record_video_request(lambda: self._sessions.delete(session_id))

    def reap_expired(self) -> int:
        """Eagerly apply TTL cleanup for lifecycle timers and deterministic tests."""
        released = self._sessions.reap_expired()
        self._refresh_runtime_metrics()
        return released

    def close(self) -> int:
        """Release every source, tracker state object, and cancellation reservation."""
        released = self._sessions.close_all()
        if self._metrics is not None:
            self._metrics.set_active_sessions(RequestDomain.VIDEO, 0)
            self._metrics.clear_gpu_memory()
        gc.collect()
        return released

    def _create_session(self, video_bytes: bytes, filename: str | None) -> VideoSessionSummary:
        """Perform owned staging/create cleanup around the only session allocation path."""
        prepared_video = self._decode_uploaded_video(video_bytes, filename)
        tracker_state: object = _UNSET_TRACKER_STATE
        value: _VideoSessionValue | None = None
        try:
            tracker_state = self._run_gpu(
                lambda: self._tracker.create_session(prepared_video.probe)
            )
            now = self._utc_now()
            value = _VideoSessionValue(
                prepared_video=prepared_video,
                tracker_state=tracker_state,
                created_at=now,
                expires_at=now + timedelta(seconds=self._config.session_ttl_seconds),
            )
            record = self._sessions.create(value)
            return _session_summary(record)
        except BaseException:
            if value is not None:
                self._dispose_session(value)
            else:
                if tracker_state is not _UNSET_TRACKER_STATE:
                    self._close_tracker_state(tracker_state)
                self._close_prepared_video(prepared_video)
            raise

    def _decode_uploaded_video(
        self,
        video_bytes: bytes,
        filename: str | None,
    ) -> PreparedVideoHandle:
        """Apply service-level byte/frame limits before retaining an upload."""
        if not video_bytes:
            raise Sam3ApiError(code=ErrorCode.INVALID_REQUEST, message="uploaded video is empty")
        if len(video_bytes) > self._config.max_upload_bytes:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message=(
                    "uploaded video exceeds byte limit "
                    f"({len(video_bytes)} > {self._config.max_upload_bytes})"
                ),
            )
        if filename is None or not filename:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="uploaded video filename is required",
            )
        try:
            prepared_video = self._decoder.open_bytes(video_bytes, filename)
        except VideoDecodeError as error:
            raise Sam3ApiError(code=ErrorCode.INVALID_REQUEST, message=str(error)) from error
        if prepared_video.probe.frame_count > self._config.max_video_frames:
            self._close_prepared_video(prepared_video)
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message=(
                    "video frame count exceeds configured limit "
                    f"({prepared_video.probe.frame_count} > {self._config.max_video_frames})"
                ),
            )
        return prepared_video

    def _add_prompt(self, session_id: int, request: VideoPromptInput) -> VideoPromptResult:
        """Validate one prompt, locate its frame sequentially, and update tracker state."""
        record = self._sessions.get(session_id)
        self._touch_record(record)
        value = record.value

        # Frame decoding is CPU work. Keep the session lock while obtaining a
        # stable frame so deletion cannot close the prepared-video handle, but
        # release it before queueing CUDA work. The GPU closure below rechecks
        # session/object state after it acquires the executor.
        with value.lock:
            self._raise_if_closed(value)
            self._raise_if_propagating(value)
            self._validate_prompt(request, value.prepared_video.probe)
            frame = self._find_frame(value.prepared_video, request.frame_index)

        def prompt_tracker() -> VideoPromptResult:
            # The executor is held before this session lock. If recovery
            # detached the session while this request waited in the bounded
            # queue, the explicit closed check becomes a stable 404 instead of
            # passing a cleared native state into the tracker.
            with value.lock:
                self._raise_if_closed(value)
                self._raise_if_propagating(value)
                self._validate_prompt(request, value.prepared_video.probe)
                object_id = self._resolve_prompt_object_id(value, request.object_id)
                native_prompt = VideoTrackerPrompt(
                    object_id=object_id,
                    frame_index=request.frame_index,
                    text=request.text,
                    positive_boxes_xyxy=request.positive_boxes_xyxy,
                    negative_boxes_xyxy=request.negative_boxes_xyxy,
                    points_xy_label=request.points_xy_label,
                )
                result = self._serialize_tracker_object(
                    self._tracker.prompt_frame(value.tracker_state, frame, native_prompt),
                    expected_object_id=object_id,
                    probe=value.prepared_video.probe,
                )
                value.objects.add(object_id)
                value.prompt_frames[object_id] = request.frame_index
                if request.object_id is None:
                    value.next_object_id = object_id + 1
                return VideoPromptResult(frame_index=request.frame_index, object=result)

        return self._run_gpu(prompt_tracker)

    def _begin_propagation(
        self,
        session_id: int,
        request: VideoPropagationInput,
    ) -> tuple[Iterator[VideoPropagationFrame], _PropagationState]:
        """Reserve one active stream after validating frame/object scope synchronously."""
        record = self._sessions.get(session_id)
        self._touch_record(record)
        value = record.value
        with value.lock:
            self._raise_if_closed(value)
            self._raise_if_propagating(value)
            object_ids = self._resolve_propagation_objects(value, request.object_ids)
            start_frame_index = self._resolve_start_frame_index(value, object_ids, request)
            # Reject a known unhealthy/insufficient-VRAM worker before the
            # route commits a successful NDJSON response. Individual frames
            # still recheck admission inside ``_run_gpu`` because recovery can
            # begin after this reservation and during a long-running stream.
            self._gpu_recovery.admit()
            state = _PropagationState()
            value.active_propagation = state
        return (
            self._propagate_frames(
                record,
                state,
                object_ids=object_ids,
                start_frame_index=start_frame_index,
                direction=request.direction,
            ),
            state,
        )

    def _propagate_frames(
        self,
        record: ManagedSession[_VideoSessionValue],
        state: _PropagationState,
        *,
        object_ids: tuple[int, ...],
        start_frame_index: int,
        direction: PropagationDirection,
    ) -> Iterator[VideoPropagationFrame]:
        """Decode one directional sequence at a time and release the stream reservation."""
        value = record.value
        started_at = time.perf_counter()
        try:
            if direction == "forward":
                yield from self._emit_forward(
                    record,
                    state,
                    object_ids,
                    start_frame_index,
                    started_at,
                )
            elif direction == "backward":
                yield from self._emit_backward(
                    record,
                    state,
                    object_ids,
                    start_frame_index,
                    include_start=True,
                    started_at=started_at,
                )
            elif direction == "both":
                yield from self._emit_backward(
                    record,
                    state,
                    object_ids,
                    start_frame_index,
                    include_start=True,
                    started_at=started_at,
                )
                if not state.cancelled.is_set():
                    yield from self._emit_forward(
                        record,
                        state,
                        object_ids,
                        start_frame_index + 1,
                        started_at,
                    )
            else:
                # Dataclass callers bypass Pydantic validation, so keep the core strict too.
                raise Sam3ApiError(
                    code=ErrorCode.INVALID_REQUEST,
                    message="direction must be forward, backward, or both",
                )
        except VideoDecodeCancelled:
            # A decoder observing our cancellation callback is a normal control path.
            state.cancelled.set()
            return
        except VideoDecodeError as error:
            if state.cancelled.is_set() or value.closed:
                return
            raise Sam3ApiError(code=ErrorCode.INVALID_REQUEST, message=str(error)) from error
        except RuntimeError:
            if state.cancelled.is_set() or value.closed:
                return
            raise
        finally:
            with value.lock:
                if value.active_propagation is state:
                    value.active_propagation = None

    def _emit_forward(
        self,
        record: ManagedSession[_VideoSessionValue],
        state: _PropagationState,
        object_ids: tuple[int, ...],
        start_frame_index: int,
        started_at: float,
    ) -> Iterator[VideoPropagationFrame]:
        """Sequentially skip to ``start_frame_index`` and emit increasing frame indices."""
        if start_frame_index >= self._config.max_video_frames:
            return
        prepared_video = record.value.prepared_video
        iterator = prepared_video.iter_frames(is_cancelled=state.cancelled.is_set)
        try:
            for frame in iterator:
                self._validate_decoded_frame(frame, prepared_video.probe)
                if state.cancelled.is_set() or record.value.closed:
                    return
                if frame.index < start_frame_index:
                    continue
                yield self._advance_frame(
                    record,
                    state,
                    frame,
                    object_ids,
                    direction="forward",
                    started_at=started_at,
                )
        finally:
            _close_iterator(iterator)

    def _emit_backward(
        self,
        record: ManagedSession[_VideoSessionValue],
        state: _PropagationState,
        object_ids: tuple[int, ...],
        start_frame_index: int,
        *,
        include_start: bool,
        started_at: float,
    ) -> Iterator[VideoPropagationFrame]:
        """Spool a bounded prefix to disk, then traverse it backward one frame at a time."""
        prepared_video = record.value.prepared_video
        iterator = prepared_video.iter_frames(is_cancelled=state.cancelled.is_set)
        with tempfile.TemporaryFile(mode="w+b") as spool:
            frames: list[_SpoolFrameOffset] = []
            try:
                for frame in iterator:
                    self._validate_decoded_frame(frame, prepared_video.probe)
                    if state.cancelled.is_set() or record.value.closed:
                        return
                    if frame.index > start_frame_index:
                        break
                    offset = spool.tell()
                    np.save(spool, frame.pixels, allow_pickle=False)
                    frames.append(
                        _SpoolFrameOffset(
                            index=frame.index,
                            timestamp_seconds=frame.timestamp_seconds,
                            offset=offset,
                        )
                    )
                    if frame.index == start_frame_index:
                        break
            finally:
                _close_iterator(iterator)

            if not frames or frames[-1].index != start_frame_index:
                if state.cancelled.is_set() or record.value.closed:
                    return
                raise Sam3ApiError(
                    code=ErrorCode.INVALID_REQUEST,
                    message=f"video does not contain frame index {start_frame_index}",
                )
            reverse_frames = reversed(frames if include_start else frames[:-1])
            for entry in reverse_frames:
                if state.cancelled.is_set() or record.value.closed:
                    return
                spool.seek(entry.offset)
                pixels = np.load(spool, allow_pickle=False)
                if not isinstance(pixels, np.ndarray):
                    raise RuntimeError("video reverse spool did not contain a NumPy frame")
                frame = VideoFrame(
                    index=entry.index,
                    timestamp_seconds=entry.timestamp_seconds,
                    pixels=pixels,
                )
                yield self._advance_frame(
                    record,
                    state,
                    frame,
                    object_ids,
                    direction="backward",
                    started_at=started_at,
                )

    def _advance_frame(
        self,
        record: ManagedSession[_VideoSessionValue],
        state: _PropagationState,
        frame: VideoFrame,
        object_ids: tuple[int, ...],
        *,
        direction: TrackerDirection,
        started_at: float,
    ) -> VideoPropagationFrame:
        """Run one native step per object for a single frame and serialize its masks."""
        value = record.value

        def advance_tracker() -> tuple[VideoObjectSegmentation, ...]:
            # Always acquire the session lock after the serialized executor.
            # This keeps OOM cleanup (executor -> close_all -> session locks)
            # free of a lock inversion with another session's queued frame.
            with value.lock:
                if state.cancelled.is_set() or value.closed:
                    raise VideoDecodeCancelled("video propagation was cancelled")
                objects: list[VideoObjectSegmentation] = []
                for object_id in object_ids:
                    result = self._serialize_optional_tracker_object(
                        self._tracker.advance_frame(
                            value.tracker_state,
                            frame,
                            object_id,
                            direction=direction,
                        ),
                        expected_object_id=object_id,
                        probe=value.prepared_video.probe,
                    )
                    if result is not None:
                        objects.append(result)
                self._touch_record(record)
                return tuple(objects)

        objects = self._run_gpu(advance_tracker)
        return VideoPropagationFrame(
            frame_index=frame.index,
            objects=objects,
            elapsed_ms=(time.perf_counter() - started_at) * 1_000.0,
        )

    def _find_frame(self, prepared_video: PreparedVideoHandle, frame_index: int) -> VideoFrame:
        """Locate a requested source frame only by sequentially consuming the handle."""
        iterator = prepared_video.iter_frames()
        try:
            for frame in iterator:
                self._validate_decoded_frame(frame, prepared_video.probe)
                if frame.index == frame_index:
                    return frame
                if frame.index > frame_index:
                    break
        except VideoDecodeError as error:
            raise Sam3ApiError(code=ErrorCode.INVALID_REQUEST, message=str(error)) from error
        finally:
            _close_iterator(iterator)
        raise Sam3ApiError(
            code=ErrorCode.INVALID_REQUEST,
            message=f"video does not contain frame index {frame_index}",
        )

    def _resolve_prompt_object_id(self, value: _VideoSessionValue, object_id: int | None) -> int:
        """Use an extant ID for refinement or reserve the next positive numeric ID."""
        if object_id is not None:
            self._validate_object_id(object_id)
            if object_id not in value.objects:
                raise Sam3ApiError(
                    code=ErrorCode.INVALID_REQUEST,
                    message=f"object {object_id} is not active in this video session",
                )
            return object_id
        if value.next_object_id > _MAX_SIGNED_INT64:
            raise Sam3ApiError(
                code=ErrorCode.REQUEST_REJECTED,
                message="video session object ID counter is exhausted",
            )
        if len(value.objects) >= self._config.max_video_objects_per_session:
            raise Sam3ApiError(
                code=ErrorCode.REQUEST_REJECTED,
                message=(
                    "video session tracked-object capacity reached "
                    f"(limit: {self._config.max_video_objects_per_session})"
                ),
                retryable=True,
                retry_after_seconds=1,
            )
        return value.next_object_id

    def _resolve_propagation_objects(
        self,
        value: _VideoSessionValue,
        requested_object_ids: tuple[int, ...],
    ) -> tuple[int, ...]:
        """Validate a non-empty object scope without silently deduplicating intent."""
        object_ids = (
            requested_object_ids if requested_object_ids else tuple(sorted(value.objects))
        )
        if not object_ids:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="video propagation requires at least one prompted object",
            )
        if len(set(object_ids)) != len(object_ids):
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="propagation object_ids must not contain duplicates",
            )
        for object_id in object_ids:
            self._validate_object_id(object_id)
            if object_id not in value.objects:
                raise Sam3ApiError(
                    code=ErrorCode.INVALID_REQUEST,
                    message=f"object {object_id} is not active in this video session",
                )
        return object_ids

    def _resolve_start_frame_index(
        self,
        value: _VideoSessionValue,
        object_ids: tuple[int, ...],
        request: VideoPropagationInput,
    ) -> int:
        """Require a common selected-object anchor instead of inventing temporal history."""
        if request.direction not in {"forward", "backward", "both"}:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="direction must be forward, backward, or both",
            )
        anchors = {value.prompt_frames[object_id] for object_id in object_ids}
        if len(anchors) != 1:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message=(
                    "selected objects have different prompt anchors; propagate one anchor group "
                    "per request"
                ),
            )
        anchor = next(iter(anchors))
        if request.start_frame_index is not None and request.start_frame_index != anchor:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="start_frame_index must equal the selected objects' prompt anchor",
            )
        self._validate_frame_index(anchor, value.prepared_video.probe)
        return anchor

    def _validate_prompt(self, request: VideoPromptInput, probe: VideoProbe) -> None:
        """Reject malformed geometry/intent before decoding or allocating model tensors."""
        self._validate_frame_index(request.frame_index, probe)
        if request.text is not None and (
            not isinstance(request.text, str) or not request.text.strip()
        ):
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="text prompt must not be blank",
            )
        if not (
            request.text is not None
            or request.positive_boxes_xyxy
            or request.negative_boxes_xyxy
            or request.points_xy_label
        ):
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="a video prompt needs text, a box, or a point",
            )
        for box in request.positive_boxes_xyxy:
            _validate_pixel_box(box, probe=probe, field_name="positive_boxes_xyxy")
        for box in request.negative_boxes_xyxy:
            _validate_pixel_box(box, probe=probe, field_name="negative_boxes_xyxy")
        for point in request.points_xy_label:
            _validate_pixel_point(point, probe=probe)

    def _validate_frame_index(self, frame_index: int, probe: VideoProbe) -> None:
        """Check an external index against both declared source and service frame limits."""
        if type(frame_index) is not int or frame_index < 0:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="frame_index must be a non-negative integer",
            )
        if frame_index >= self._config.max_video_frames:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message=(
                    "frame_index exceeds configured video frame limit "
                    f"({frame_index} >= {self._config.max_video_frames})"
                ),
            )
        if frame_index >= probe.frame_count:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message=(
                    f"frame_index {frame_index} is outside video frame count "
                    f"{probe.frame_count}"
                ),
            )

    def _validate_decoded_frame(self, frame: VideoFrame, probe: VideoProbe) -> None:
        """Guard an estimated container frame count while consuming sequential decode output."""
        if frame.index < 0 or frame.index >= self._config.max_video_frames:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="decoded video exceeded configured frame limit",
            )
        if frame.pixels.shape != (probe.height, probe.width, 3):
            raise RuntimeError("decoded video frame does not match probed RGB dimensions")

    @staticmethod
    def _validate_object_id(object_id: int) -> None:
        """Reject non-numeric, non-positive, or non-int64 session-local object IDs."""
        if type(object_id) is not int or object_id <= 0 or object_id > _MAX_SIGNED_INT64:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="object_id must be a positive signed 64-bit integer",
            )

    @staticmethod
    def _raise_if_propagating(value: _VideoSessionValue) -> None:
        """Prevent tracker mutations from racing the session's sole stream."""
        if value.active_propagation is not None:
            raise VideoPropagationConflictError()

    @staticmethod
    def _raise_if_closed(value: _VideoSessionValue) -> None:
        """Reject a detached session value that an in-flight caller still references."""
        if value.closed:
            raise Sam3ApiError(
                code=ErrorCode.SESSION_NOT_FOUND,
                message="video session was deleted or expired",
            )

    def _serialize_optional_tracker_object(
        self,
        result: VideoTrackedObject | None,
        *,
        expected_object_id: int,
        probe: VideoProbe,
    ) -> VideoObjectSegmentation | None:
        """Preserve a tracker's explicit no-mask result without emitting placeholder data."""
        if result is None:
            return None
        return self._serialize_tracker_object(
            result,
            expected_object_id=expected_object_id,
            probe=probe,
        )

    @staticmethod
    def _serialize_tracker_object(
        result: VideoTrackedObject,
        *,
        expected_object_id: int,
        probe: VideoProbe,
    ) -> VideoObjectSegmentation:
        """Validate one native result and turn its CPU binary mask into portable RLE."""
        if result.object_id != expected_object_id:
            raise RuntimeError("video tracker returned a result for an unexpected object ID")
        if not math.isfinite(result.score):
            raise RuntimeError("video tracker returned a non-finite score")
        if len(result.box_xyxy) != 4 or not all(math.isfinite(value) for value in result.box_xyxy):
            raise RuntimeError("video tracker returned an invalid box")
        if not isinstance(result.mask, np.ndarray):
            raise RuntimeError("video tracker must return a NumPy binary mask")
        if result.mask.shape != (probe.height, probe.width):
            raise RuntimeError("video tracker mask dimensions do not match the source frame")
        try:
            rle = encode_binary_mask(result.mask)
        except (RleCodecError, TypeError) as error:
            raise RuntimeError(f"video tracker returned an invalid binary mask: {error}") from error
        return VideoObjectSegmentation(
            object_id=result.object_id,
            score=float(result.score),
            box_xyxy=result.box_xyxy,
            mask=rle,
        )

    def _touch_record(
        self,
        record: ManagedSession[_VideoSessionValue],
    ) -> VideoSessionSummary:
        """Mirror TTL activity in public UTC metadata and protect active streams from idling out."""
        # This helper is used by non-GPU reads as well as from the GPU closure.
        # ``RLock`` makes the latter reentrant while ensuring a detached value
        # is never summarized after its disposer has marked it closed.
        with record.value.lock:
            self._raise_if_closed(record.value)
            record.last_access_at = self._session_clock()
            record.value.expires_at = self._utc_now() + timedelta(
                seconds=self._config.session_ttl_seconds
            )
            return _session_summary(record)

    def _metered_propagation(
        self,
        stream: Iterator[VideoPropagationFrame],
        state: _PropagationState,
        started_at: float,
    ) -> Iterator[VideoPropagationFrame]:
        """Delay successful/cancelled propagation metrics until the stream actually completes."""
        try:
            yield from stream
        except BaseException as error:
            self._record_request_metric(
                _metric_outcome_for_error(error),
                time.perf_counter() - started_at,
            )
            self._refresh_runtime_metrics()
            raise
        else:
            outcome = (
                RequestOutcome.CANCELLED if state.cancelled.is_set() else RequestOutcome.SUCCESS
            )
            self._record_request_metric(outcome, time.perf_counter() - started_at)
            self._refresh_runtime_metrics()

    def _record_video_request(self, operation: Callable[[], ResultValue]) -> ResultValue:
        """Run one non-streaming operation and publish bounded outcome/latency metrics."""
        started_at = time.perf_counter()
        try:
            result = operation()
        except BaseException as error:
            self._record_request_metric(
                _metric_outcome_for_error(error),
                time.perf_counter() - started_at,
            )
            self._refresh_runtime_metrics()
            raise
        self._record_request_metric(RequestOutcome.SUCCESS, time.perf_counter() - started_at)
        self._refresh_runtime_metrics()
        return result

    def _record_request_metric(self, outcome: RequestOutcome, duration_seconds: float) -> None:
        """Record one video result only when the service has an injected registry."""
        if self._metrics is not None:
            self._metrics.record_request(RequestDomain.VIDEO, outcome, duration_seconds)

    def _refresh_runtime_metrics(self) -> None:
        """Publish current session count and a safe CUDA allocator snapshot."""
        metrics = self._metrics
        if metrics is None:
            return
        metrics.set_active_sessions(RequestDomain.VIDEO, self._sessions.active_count)
        try:
            snapshot = self._gpu_recovery.snapshot()
        except Exception:
            metrics.clear_gpu_memory()
            return
        metrics.set_gpu_memory(_as_gpu_memory_sample(snapshot))

    def _run_gpu(
        self,
        operation: Callable[[], ResultValue],
        *,
        require_ready: bool = True,
    ) -> ResultValue:
        """Serialize one model operation and apply the shared CUDA recovery policy."""

        def guarded() -> ResultValue:
            if require_ready:
                self._gpu_recovery.admit()
            try:
                result = operation()
            except BaseException as error:
                if not _is_cuda_related(error):
                    raise
                self._recover_or_restart(error)
                raise AssertionError(
                    "CUDA recovery must raise a retryable error or exit"
                ) from error
            self._gpu_recovery.record_success()
            return result

        return self._executor.run(guarded)

    def _recover_or_restart(self, error: BaseException) -> None:
        """Discard all session state after a CUDA fault, then retry or request worker exit."""
        fault_kind = classify_cuda_fault(error)
        if self._metrics is not None:
            if fault_kind is GpuFaultKind.RECOVERABLE_OOM:
                self._metrics.record_cuda_oom()
            else:
                self._metrics.record_cuda_fatal()
        try:
            self._gpu_recovery.handle_failure(error, self._release_after_cuda_failure)
        except FatalCudaContextError:
            if self._metrics is not None and fault_kind is GpuFaultKind.RECOVERABLE_OOM:
                self._metrics.record_cuda_fatal()
            self._fatal_exit(_FATAL_CUDA_EXIT_CODE)
            raise
        if self._metrics is not None:
            self._metrics.record_cuda_recovery()
        raise Sam3ApiError(
            code=ErrorCode.GPU_RECOVERING,
            message="CUDA out-of-memory request was cleaned up; retry after readiness recovers",
            retryable=True,
            retry_after_seconds=1,
        ) from error

    def _release_after_cuda_failure(self) -> None:
        """Release video and optional sibling-session state before CUDA allocator recovery."""
        self._sessions.close_all()
        callback = self._recovery_cleanup
        if callback is not None:
            with suppress(Exception):
                callback()
        if self._metrics is not None:
            self._metrics.set_active_sessions(RequestDomain.VIDEO, 0)
        gc.collect()

    def _dispose_session(self, value: _VideoSessionValue) -> None:
        """Cancel, close, and drop all CPU/GPU references for one detached session."""
        with value.lock:
            if value.closed:
                return
            value.closed = True
            if value.active_propagation is not None:
                value.active_propagation.cancelled.set()
                value.active_propagation = None
            tracker_state = value.tracker_state
            prepared_video = value.prepared_video
            value.objects.clear()
            value.prompt_frames.clear()
        self._close_tracker_state(tracker_state)
        self._close_prepared_video(prepared_video)

    def _close_tracker_state(self, tracker_state: object) -> None:
        """Best-effort native state cleanup that never resurrects a detached session."""
        try:
            self._tracker.close(tracker_state)
        except Exception:
            return

    @staticmethod
    def _close_prepared_video(prepared_video: PreparedVideoHandle) -> None:
        """Best-effort staged-input cleanup on all admission and recovery paths."""
        try:
            prepared_video.close()
        except Exception:
            return


class VideoApiAdapter:
    """Small adapter exposing :class:`VideoApplicationService` through HTTP contracts.

    The core service remains Pydantic/FastAPI-free; this class is structurally
    compatible with ``api.videos.VideoApiService`` and is the only place where
    transport models are constructed.
    """

    def __init__(self, service: VideoApplicationService) -> None:
        """Wrap one application service without changing its lifetime ownership."""
        self._service = service

    @property
    def max_upload_bytes(self) -> int:
        """Expose the service byte limit to the multipart route."""
        return self._service.max_upload_bytes

    def create_session(self, video_bytes: bytes, filename: str | None) -> VideoSessionResponse:
        """Map a newly staged application session to its public response model."""
        return _api_session(self._service.create_session(video_bytes, filename))

    def get_session(self, session_id: int) -> VideoSessionResponse:
        """Map live application metadata to its public response model."""
        return _api_session(self._service.get_session(session_id))

    def add_prompt(self, session_id: int, request: VideoPromptRequest) -> VideoPromptResponse:
        """Map a validated HTTP prompt into the neutral tracker prompt boundary."""
        return _api_prompt_result(self._service.add_prompt(session_id, _from_api_prompt(request)))

    def propagate(
        self,
        session_id: int,
        request: VideoPropagationRequest,
    ) -> Iterator[VideoPropagationFrameEvent]:
        """Lazily map neutral propagation events to NDJSON-serializable models."""
        return (
            _api_propagation_frame(event)
            for event in self._service.propagate(session_id, _from_api_propagation(request))
        )

    def cancel_propagation(self, session_id: int) -> None:
        """Forward idempotent stream cancellation without transport-specific work."""
        self._service.cancel_propagation(session_id)

    def delete_object(self, session_id: int, object_id: int) -> None:
        """Forward one session-local object deletion."""
        self._service.delete_object(session_id, object_id)

    def reset_session(self, session_id: int) -> VideoSessionResponse:
        """Forward reset and map the retained source session metadata."""
        return _api_session(self._service.reset_session(session_id))

    def delete_session(self, session_id: int) -> None:
        """Forward eager session deletion."""
        self._service.delete_session(session_id)


def _validate_pixel_box(box: PixelBox, *, probe: VideoProbe, field_name: str) -> None:
    """Ensure one external original-frame box is finite, ordered, and in bounds."""
    if len(box) != 4 or not all(math.isfinite(value) for value in box):
        raise Sam3ApiError(
            code=ErrorCode.INVALID_REQUEST,
            message=f"{field_name} entries must contain four finite numbers",
        )
    x0, y0, x1, y1 = box
    if not (0.0 <= x0 < x1 <= probe.width and 0.0 <= y0 < y1 <= probe.height):
        raise Sam3ApiError(
            code=ErrorCode.INVALID_REQUEST,
            message=(
                f"{field_name} entries must be ordered xyxy boxes inside "
                f"the frame bounds [0,{probe.width}]×[0,{probe.height}]"
            ),
        )


def _validate_pixel_point(point: PixelPoint, *, probe: VideoProbe) -> None:
    """Ensure one external original-frame click is finite, labelled, and in bounds."""
    if len(point) != 3:
        raise Sam3ApiError(
            code=ErrorCode.INVALID_REQUEST,
            message="point prompts must contain x, y, and a foreground/background label",
        )
    x_coordinate, y_coordinate, label = point
    if not math.isfinite(x_coordinate) or not math.isfinite(y_coordinate):
        raise Sam3ApiError(
            code=ErrorCode.INVALID_REQUEST,
            message="point coordinates must be finite",
        )
    if label not in {0, 1}:
        raise Sam3ApiError(
            code=ErrorCode.INVALID_REQUEST,
            message="point labels must be 0 (background) or 1 (foreground)",
        )
    if not (0.0 <= x_coordinate <= probe.width and 0.0 <= y_coordinate <= probe.height):
        raise Sam3ApiError(
            code=ErrorCode.INVALID_REQUEST,
            message=(
                "point coordinates must lie inside the frame bounds "
                f"[0,{probe.width}]×[0,{probe.height}]"
            ),
        )


def _close_iterator(iterator: Iterator[VideoFrame]) -> None:
    """Close a generator-style decoder iterator early without requiring its concrete type."""
    close = getattr(iterator, "close", None)
    if callable(close):
        close()


def _as_gpu_memory_sample(snapshot: GpuMemorySnapshot) -> GpuMemorySample:
    """Convert a controller snapshot to the metrics module's dependency-light shape."""
    return GpuMemorySample(
        allocated_bytes=snapshot.allocated_bytes,
        reserved_bytes=snapshot.reserved_bytes,
        free_bytes=snapshot.free_bytes,
    )


def _is_cuda_related(error: BaseException) -> bool:
    """Avoid treating ordinary decode/validation/model-shape failures as CUDA corruption."""
    kind = classify_cuda_fault(error)
    return kind is not GpuFaultKind.UNKNOWN or "cuda" in str(error).lower()


def _metric_outcome_for_error(error: BaseException) -> RequestOutcome:
    """Map service failures to bounded video metric labels without leaking error text."""
    if not isinstance(error, Sam3ApiError):
        return RequestOutcome.FAILED
    if error.code in {
        ErrorCode.INVALID_REQUEST,
        ErrorCode.CONFIGURATION_INVALID,
        ErrorCode.SESSION_NOT_FOUND,
    }:
        return RequestOutcome.INVALID_REQUEST
    if error.code in {ErrorCode.REQUEST_REJECTED, ErrorCode.SESSION_CONFLICT}:
        return RequestOutcome.REJECTED
    if error.code in {ErrorCode.GPU_RECOVERING, ErrorCode.MODEL_UNAVAILABLE}:
        return RequestOutcome.GPU_RECOVERING
    return RequestOutcome.FAILED


def _session_summary(record: ManagedSession[_VideoSessionValue]) -> VideoSessionSummary:
    """Build public session metadata without exposing staged paths or native state."""
    value = record.value
    probe = value.prepared_video.probe
    with value.lock:
        active = value.active_propagation is not None
    return VideoSessionSummary(
        session_id=record.session_id,
        original_width=probe.width,
        original_height=probe.height,
        frame_count=probe.frame_count,
        frames_per_second=probe.frames_per_second,
        duration_seconds=probe.duration_seconds,
        created_at=value.created_at,
        expires_at=value.expires_at,
        has_active_propagation=active,
    )


def _utc_now() -> datetime:
    """Return an aware timestamp for session responses independent of monotonic TTL time."""
    return datetime.now(UTC)


def _from_api_prompt(request: VideoPromptRequest) -> VideoPromptInput:
    """Convert a strict Pydantic video prompt without importing model code."""
    return VideoPromptInput(
        frame_index=request.frame_index,
        object_id=request.object_id,
        text=request.text,
        positive_boxes_xyxy=tuple(box.xyxy for box in request.positive_boxes),
        negative_boxes_xyxy=tuple(box.xyxy for box in request.negative_boxes),
        points_xy_label=tuple((point.x, point.y, point.label) for point in request.points),
    )


def _from_api_propagation(request: VideoPropagationRequest) -> VideoPropagationInput:
    """Convert the public direction/scope shape to the neutral propagation input."""
    return VideoPropagationInput(
        direction=request.direction,
        start_frame_index=request.start_frame_index,
        object_ids=request.object_ids,
    )


def _api_object(result: VideoObjectSegmentation) -> VideoObjectSegmentationResponse:
    """Construct one API object result lazily to keep the core service transport-neutral."""
    from sam3_api.api.contracts import CocoCompressedRleResponse, VideoObjectSegmentationResponse

    return VideoObjectSegmentationResponse(
        object_id=result.object_id,
        score=result.score,
        box_xyxy=result.box_xyxy,
        mask=CocoCompressedRleResponse(size=result.mask.size, counts=result.mask.counts),
    )


def _api_prompt_result(result: VideoPromptResult) -> VideoPromptResponse:
    """Map one neutral prompt result to its explicit API response type."""
    from sam3_api.api.contracts import VideoPromptResponse

    return VideoPromptResponse(frame_index=result.frame_index, object=_api_object(result.object))


def _api_propagation_frame(event: VideoPropagationFrame) -> VideoPropagationFrameEvent:
    """Map one neutral frame event to the API NDJSON model."""
    from sam3_api.api.contracts import VideoPropagationFrameEvent

    return VideoPropagationFrameEvent(
        frame_index=event.frame_index,
        objects=tuple(_api_object(result) for result in event.objects),
        elapsed_ms=event.elapsed_ms,
    )


def _api_session(summary: VideoSessionSummary) -> VideoSessionResponse:
    """Map neutral session metadata to the public Pydantic response model."""
    from sam3_api.api.contracts import VideoSessionResponse

    return VideoSessionResponse(
        session_id=summary.session_id,
        original_width=summary.original_width,
        original_height=summary.original_height,
        frame_count=summary.frame_count,
        frames_per_second=summary.frames_per_second,
        duration_seconds=summary.duration_seconds,
        created_at=summary.created_at,
        expires_at=summary.expires_at,
        has_active_propagation=summary.has_active_propagation,
    )
