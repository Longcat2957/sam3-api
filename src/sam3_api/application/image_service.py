"""Application service for cached, non-interactive SAM 3 image inference.

This module is deliberately between the model predictor and HTTP/CLI adapters:
it owns input limits, original-pixel prompt conversion, numeric session state,
GPU serialization, CUDA recovery decisions, and JSON-safe RLE output.  It
does not import FastAPI, so the same operations can be exercised by the CLI
and unit tests without an ASGI server.
"""

from __future__ import annotations

import gc
import math
import os
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Protocol, TypeVar, cast

import torch
from PIL import Image

from sam3_api.errors import ErrorCode, Sam3ApiError
from sam3_api.media.images import ImageDecodeError, decode_image_bytes
from sam3_api.model.image_predictor import CachedImageState, ImageGroundingResult
from sam3_api.model.interactive_image_predictor import (
    CachedInteractiveImageState,
    InteractiveImageResult,
    NumericTensorInput,
)
from sam3_api.runtime.config import RuntimeConfig
from sam3_api.runtime.gpu import (
    FatalCudaContextError,
    GpuFaultKind,
    GpuRecoveryController,
    classify_cuda_fault,
)
from sam3_api.runtime.metrics import (
    GpuMemorySample,
    MetricsRegistry,
    RequestDomain,
    RequestOutcome,
)
from sam3_api.runtime.sessions import ManagedSession, SessionNotFoundError, SessionStore
from sam3_api.serialization.rle import (
    CocoCompressedRle,
    RleCodecError,
    decode_binary_mask,
    encode_binary_mask,
)

type PixelBox = tuple[float, float, float, float]
"""One externally supplied original-image ``(x0, y0, x1, y1)`` box."""

type PixelPoint = tuple[float, float, int]
"""One externally supplied original-image ``(x, y, foreground_label)`` click."""

_FATAL_CUDA_EXIT_CODE = 70
"""Conventional non-zero code that asks Docker/Kubernetes to restart a worker."""

_MAX_INTERACTIVE_CANDIDATES_PER_SESSION = 64
"""Bound retained low-resolution logits so prompt iteration cannot grow unbounded."""

ResultValue = TypeVar("ResultValue")


class ImagePredictor(Protocol):
    """Small predictor surface used by the application service and test doubles."""

    def set_image(self, image: Image.Image) -> CachedImageState:
        """Encode one decoded source image into a cacheable visual state."""

    def predict(
        self,
        state: CachedImageState,
        *,
        text: str | None,
        positive_boxes: torch.Tensor | None = None,
        negative_boxes: torch.Tensor | None = None,
        confidence_threshold: float | None = None,
    ) -> ImageGroundingResult:
        """Run a text/box grounding request against a cached image state."""


class InteractiveImagePredictor(Protocol):
    """Cached static-SAM surface used only for point/box/mask refinement.

    The concept-grounding predictor remains a separate protocol because SAM 3's
    detector accepts text and positive/negative geometry, whereas the attached
    static SAM head accepts clicks, one positive box, and a previous mask.
    Keeping the two paths explicit prevents a public prompt from being silently
    dropped when the underlying model has no equivalent representation.
    """

    def set_image(self, image: Image.Image) -> CachedInteractiveImageState:
        """Encode one source image and cache static-SAM feature maps."""

    def predict(
        self,
        state: CachedInteractiveImageState,
        *,
        point_coords: NumericTensorInput | None = None,
        point_labels: NumericTensorInput | None = None,
        boxes_xyxy: NumericTensorInput | None = None,
        previous_mask_logits: NumericTensorInput | None = None,
        multimask_output: bool = True,
    ) -> InteractiveImageResult:
        """Refine one cached image using original-pixel interactive prompts."""


@dataclass(frozen=True, slots=True)
class PreviousMaskInput:
    """One prior mask source for a static-SAM refinement request.

    ``candidate_id`` resolves a low-resolution logit retained by an image
    session. ``rle`` is a portable binary fallback that works in one-shot and
    session calls; if both are supplied, the explicit RLE is authoritative.
    """

    candidate_id: str | None = None
    rle: CocoCompressedRle | None = None


@dataclass(frozen=True, slots=True)
class ImagePromptInput:
    """Transport-neutral image request using original pixel coordinates.

    The model itself consumes normalized ``cxcywh`` boxes.  Keeping public
    callers in ordinary original-image ``xyxy`` pixels makes repeated image
    session requests stable and prevents each adapter from reimplementing the
    resize/coordinate conversion.
    """

    text: str | None
    force_interactive: bool = False
    positive_boxes_xyxy: tuple[PixelBox, ...] = ()
    negative_boxes_xyxy: tuple[PixelBox, ...] = ()
    points_xy_label: tuple[PixelPoint, ...] = ()
    previous_mask: PreviousMaskInput | None = None
    multimask_output: bool = True
    confidence_threshold: float | None = None


@dataclass(frozen=True, slots=True)
class SegmentationCandidate:
    """One filtered mask candidate expressed entirely in JSON-safe values."""

    score: float
    box_xyxy: PixelBox
    mask: CocoCompressedRle
    candidate_id: str | None = None


@dataclass(frozen=True, slots=True)
class ImageSegmentation:
    """Complete segmentation response for one source image."""

    width: int
    height: int
    candidates: tuple[SegmentationCandidate, ...]


@dataclass(frozen=True, slots=True)
class ImageSessionSummary:
    """Public metadata for one process-local cached image embedding."""

    session_id: int
    width: int
    height: int
    created_at: datetime
    expires_at: datetime


@dataclass(slots=True)
class _ImageSessionValue:
    """Internal cache plus original dimensions held by ``SessionStore``."""

    cached_state: CachedImageState
    created_at: datetime
    expires_at: datetime
    interactive_state: CachedInteractiveImageState | None = None
    previous_mask_logits: dict[str, torch.Tensor] = field(default_factory=dict)
    next_candidate_id: int = 1
    closed: bool = False
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    @property
    def width(self) -> int:
        """Return original image width without rerunning preprocessing."""
        return self.cached_state.geometry.original_width

    @property
    def height(self) -> int:
        """Return original image height without rerunning preprocessing."""
        return self.cached_state.geometry.original_height


class GpuQueueFullError(Sam3ApiError):
    """Raised when a serialized one-GPU worker has no remaining queue slot."""

    def __init__(self, max_queue_depth: int) -> None:
        """Create a retryable capacity response without leaking active request data."""
        super().__init__(
            code=ErrorCode.REQUEST_REJECTED,
            message=f"GPU request queue is full (waiting limit: {max_queue_depth})",
            retryable=True,
            retry_after_seconds=1,
        )


class SerializedGpuExecutor:
    """Bound queue admission and run exactly one SAM 3 operation at a time.

    SAM 3 has a large persistent model allocation and mutable CUDA allocator
    state.  A single execution lock avoids concurrent peak-VRAM spikes; the
    semaphore permits one running job plus ``max_queue_depth`` waiting jobs.
    """

    def __init__(
        self,
        max_queue_depth: int,
        *,
        on_depth_changed: Callable[[int], None] | None = None,
    ) -> None:
        """Allocate the bounded admission semaphore before any request runs."""
        if max_queue_depth <= 0:
            raise ValueError("max_queue_depth must be positive")
        self._max_queue_depth = max_queue_depth
        self._slots = threading.BoundedSemaphore(max_queue_depth + 1)
        self._execution_lock = threading.Lock()
        self._depth_lock = threading.Lock()
        self._admitted_depth = 0
        self._on_depth_changed = on_depth_changed

    def run(self, operation: Callable[[], ResultValue]) -> ResultValue:
        """Run an operation serially or reject it before allocating model inputs."""
        if not self._slots.acquire(blocking=False):
            raise GpuQueueFullError(self._max_queue_depth)
        self._change_admitted_depth(1)
        try:
            with self._execution_lock:
                return operation()
        finally:
            self._change_admitted_depth(-1)
            self._slots.release()

    def _change_admitted_depth(self, delta: int) -> None:
        """Publish the bounded count of jobs that are running or waiting for the GPU."""
        with self._depth_lock:
            self._admitted_depth += delta
            depth = self._admitted_depth
        callback = self._on_depth_changed
        if callback is None:
            return
        try:
            callback(depth)
        except Exception:
            # Observation must never block CUDA cleanup or change request semantics.
            return


class GpuOperationExecutor(Protocol):
    """Run a callable under the worker's serialized GPU admission queue.

    The protocol keeps image-session synchronization independent from the
    executor implementation.  In the combined image/video profile this is the
    same queue instance used by the video service.
    """

    def run(self, operation: Callable[[], ResultValue]) -> ResultValue:
        """Execute one operation or reject it before model work begins."""


class ImageApplicationService:
    """Own image inference/session operations for one GPU-owning process.

    Image sessions retain only vision embeddings; prompt requests always run
    fresh text encoding.  Sessions are intentionally process-local and are
    discarded during CUDA recovery or worker restart rather than persisted.
    """

    def __init__(
        self,
        predictor: ImagePredictor,
        config: RuntimeConfig,
        gpu_recovery: GpuRecoveryController,
        *,
        interactive_predictor: InteractiveImagePredictor | None = None,
        metrics: MetricsRegistry | None = None,
        executor: GpuOperationExecutor | None = None,
        recovery_cleanup: Callable[[], None] | None = None,
        fatal_exit: Callable[[int], None] = os._exit,
        session_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Create the bounded service around loaded grounding/static-SAM predictors.

        ``executor`` and ``recovery_cleanup`` make an ``all`` worker explicit:
        image and video requests can share one bounded GPU queue, and an OOM
        can discard both domains' process-local sessions before CUDA probing.
        Standalone image workers keep the same private defaults.
        """
        self._predictor = predictor
        self._interactive_predictor = interactive_predictor
        self._config = config
        self._gpu_recovery = gpu_recovery
        self._metrics = metrics
        self._executor: GpuOperationExecutor = executor or SerializedGpuExecutor(
            config.max_queue_depth,
            on_depth_changed=(metrics.set_queue_depth if metrics is not None else None),
        )
        self._sessions: SessionStore[_ImageSessionValue] = SessionStore(
            max_sessions=config.max_image_sessions,
            ttl_seconds=config.session_ttl_seconds,
            dispose=self._dispose_session,
            clock=session_clock,
        )
        self._recovery_cleanup = recovery_cleanup
        self._fatal_exit = fatal_exit
        if metrics is not None:
            metrics.set_queue_depth(0)
            metrics.set_active_sessions(RequestDomain.IMAGE, 0)

    @property
    def active_session_count(self) -> int:
        """Return the current cache count for runtime diagnostics and tests."""
        return self._sessions.active_count

    @property
    def max_upload_bytes(self) -> int:
        """Expose the configured stream-read limit to thin multipart adapters."""
        return self._config.max_upload_bytes

    def segment(self, image_bytes: bytes, request: ImagePromptInput) -> ImageSegmentation:
        """Decode and segment one uploaded image without retaining a session."""
        return self._record_image_request(
            lambda: self._run_gpu(
                lambda: self._segment_decoded_image(
                    self._decode_uploaded_image(image_bytes),
                    request,
                )
            )
        )

    def create_session(self, image_bytes: bytes) -> ImageSessionSummary:
        """Upload one image, encode its vision features, and return numeric session metadata."""
        def create_request() -> ImageSessionSummary:
            image = self._decode_uploaded_image(image_bytes)

            def create() -> ImageSessionSummary:
                interactive_state: CachedInteractiveImageState | None = None
                if self._interactive_predictor is None:
                    cached_state = self._predictor.set_image(image)
                else:
                    # The interactive cache owns the same detector-compatible
                    # CachedImageState. Building it here costs one backbone pass
                    # and lets any later session choose either SAM 3 mode.
                    interactive_state = self._interactive_predictor.set_image(image)
                    cached_state = interactive_state.image_state
                now = _utc_now()
                record = self._sessions.create(
                    _ImageSessionValue(
                        cached_state=cached_state,
                        created_at=now,
                        expires_at=now + timedelta(seconds=self._config.session_ttl_seconds),
                        interactive_state=interactive_state,
                    )
                )
                return _session_summary(record)

            return self._run_gpu(create)

        return self._record_image_request(create_request)

    def get_session(self, session_id: int) -> ImageSessionSummary:
        """Read/touch one cached image session without dispatching GPU inference."""
        def get_request() -> ImageSessionSummary:
            record = self._sessions.get(session_id)
            with record.value.lock:
                self._raise_if_closed(record.value, session_id)
                return self._touch_session(record)

        return self._record_image_request(get_request)

    def predict_session(self, session_id: int, request: ImagePromptInput) -> ImageSegmentation:
        """Run one concept or static-SAM prompt against a cached numeric session."""
        def predict_request() -> ImageSegmentation:
            record = self._sessions.get(session_id)
            # Do not acquire the per-session lock here.  A queued operation
            # must never hold it while waiting for the shared GPU executor:
            # an OOM recovery on that executor has to be able to close this
            # session before the queued operation reaches the GPU.
            return self._run_gpu(
                lambda: self._predict_cached_session(record, session_id, request)
            )

        return self._record_image_request(predict_request)

    def delete_session(self, session_id: int) -> ImageSessionSummary:
        """Eagerly release a cached embedding and return the deleted session metadata."""
        return self._record_image_request(
            lambda: _session_summary(self._sessions.delete(session_id))
        )

    def reap_expired(self) -> int:
        """Eagerly release idle embeddings for lifecycle timers and deterministic tests."""
        released = self._sessions.reap_expired()
        self._refresh_runtime_metrics()
        return released

    def warm_up(self) -> None:
        """Exercise visual, text detector, and optional static-SAM paths before ready."""
        image = Image.new("RGB", (2, 2), color="black")

        def warm_up_operation() -> None:
            interactive_predictor = self._interactive_predictor
            interactive_state: CachedInteractiveImageState | None = None
            if interactive_predictor is None:
                cached_state = self._predictor.set_image(image)
            else:
                interactive_state = interactive_predictor.set_image(image)
                cached_state = interactive_state.image_state
            _ = self._predictor.predict(
                cached_state,
                text="object",
                confidence_threshold=1.0,
            )
            if interactive_predictor is not None and interactive_state is not None:
                _ = interactive_predictor.predict(
                    interactive_state,
                    point_coords=((0.5, 0.5),),
                    point_labels=(1,),
                    multimask_output=False,
                )

        # Startup intentionally remains ``STARTING`` until this succeeds, so
        # it bypasses ordinary request admission while retaining the same
        # serialized execution and CUDA-fault handling path.
        self._run_gpu(warm_up_operation, require_ready=False)

    def close(self) -> int:
        """Release all image caches; the model lifecycle owns the model weights themselves."""
        released = self._sessions.close_all()
        if self._metrics is not None:
            self._metrics.set_active_sessions(RequestDomain.IMAGE, 0)
            self._metrics.clear_gpu_memory()
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            # Shutdown must not turn a process that is already exiting into an
            # unclean crash merely because a CUDA context has gone away.
            pass
        return released

    def _decode_uploaded_image(self, image_bytes: bytes) -> Image.Image:
        """Apply byte and decoded-pixel limits before a request reaches CUDA."""
        if not image_bytes:
            raise Sam3ApiError(code=ErrorCode.INVALID_REQUEST, message="uploaded image is empty")
        if len(image_bytes) > self._config.max_upload_bytes:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message=(
                    "uploaded image exceeds byte limit "
                    f"({len(image_bytes)} > {self._config.max_upload_bytes})"
                ),
            )
        try:
            return decode_image_bytes(image_bytes, max_pixels=self._config.max_image_pixels)
        except ImageDecodeError as error:
            raise Sam3ApiError(code=ErrorCode.INVALID_REQUEST, message=str(error)) from error

    def _segment_decoded_image(
        self,
        image: Image.Image,
        request: ImagePromptInput,
    ) -> ImageSegmentation:
        """Encode a one-off image then choose concept or static-SAM inference."""
        if self._uses_interactive_path(request, prefer_interactive=False):
            self._validate_interactive_request_shape(request)
            interactive_predictor = self._require_interactive_predictor()
            interactive_state = interactive_predictor.set_image(image)
            return self._segment_interactive_image(
                interactive_state,
                request,
                session_value=None,
            )
        cached_state = self._predictor.set_image(image)
        return self._segment_cached_image(
            cached_state,
            request,
            session_value=None,
            prefer_interactive=False,
        )

    def _predict_cached_session(
        self,
        record: ManagedSession[_ImageSessionValue],
        session_id: int,
        request: ImagePromptInput,
    ) -> ImageSegmentation:
        """Use one live cache only after owning its lock inside GPU execution.

        ``SessionStore`` can detach a record while this request is waiting in
        the bounded GPU queue.  Its disposer marks the value closed under this
        same lock before clearing tensor references.  Acquiring the lock only
        *after* ``_run_gpu`` has admitted this callable makes both outcomes
        safe: an in-flight prediction blocks disposal, while a queued request
        observes a deterministic domain error instead of a partially cleared
        cache.
        """
        value = record.value
        with value.lock:
            self._raise_if_closed(value, session_id)
            self._touch_session(record)
            return self._segment_cached_image(
                value.cached_state,
                request,
                session_value=value,
                prefer_interactive=True,
            )

    def _segment_cached_image(
        self,
        cached_state: CachedImageState,
        request: ImagePromptInput,
        *,
        session_value: _ImageSessionValue | None,
        prefer_interactive: bool,
    ) -> ImageSegmentation:
        """Route cached image work to the prompt representation selected by the request."""
        if self._uses_interactive_path(request, prefer_interactive=prefer_interactive):
            self._validate_interactive_request_shape(request)
            if session_value is None or session_value.interactive_state is None:
                raise Sam3ApiError(
                    code=ErrorCode.REQUEST_REJECTED,
                    message="interactive prompts require an interactive-capable image session",
                )
            return self._segment_interactive_image(
                session_value.interactive_state,
                request,
                session_value=session_value,
            )

        return self._segment_grounding_image(cached_state, request)

    def _segment_grounding_image(
        self,
        cached_state: CachedImageState,
        request: ImagePromptInput,
    ) -> ImageSegmentation:
        """Convert concept prompts, execute the detector, and encode result masks."""
        positive_boxes = self._normalize_boxes(
            request.positive_boxes_xyxy,
            cached_state,
            field_name="positive_boxes_xyxy",
        )
        negative_boxes = self._normalize_boxes(
            request.negative_boxes_xyxy,
            cached_state,
            field_name="negative_boxes_xyxy",
        )
        self._validate_prompt(
            request,
            has_boxes=bool(positive_boxes.numel() or negative_boxes.numel()),
        )
        result = self._predictor.predict(
            cached_state,
            text=request.text,
            positive_boxes=positive_boxes,
            negative_boxes=negative_boxes,
            confidence_threshold=request.confidence_threshold,
        )
        return _serialize_grounding_result(result, cached_state)

    @staticmethod
    def _uses_interactive_path(
        request: ImagePromptInput,
        *,
        prefer_interactive: bool,
    ) -> bool:
        """Choose static SAM only when the public prompt has static-SAM semantics.

        Stateless ``positive_boxes`` remain concept-grounding prompts because
        that is the one-shot API's primary SAM 3 detector contract. Inside a
        cached image session, a text-free positive box is instead a natural
        static-SAM refinement prompt. Points and prior masks are unambiguous
        static-SAM inputs in either entrypoint.
        """
        return bool(
            request.force_interactive
            or request.points_xy_label
            or request.previous_mask is not None
            or (
                prefer_interactive
                and request.text is None
                and request.positive_boxes_xyxy
                and not request.negative_boxes_xyxy
            )
        )

    def _require_interactive_predictor(self) -> InteractiveImagePredictor:
        """Return the optional static-SAM predictor or explain the disabled profile."""
        if self._interactive_predictor is None:
            raise Sam3ApiError(
                code=ErrorCode.REQUEST_REJECTED,
                message="point, previous-mask, and interactive box prompts are unavailable",
            )
        return self._interactive_predictor

    @staticmethod
    def _validate_interactive_request_shape(request: ImagePromptInput) -> None:
        """Reject prompt combinations that have no exact static-SAM equivalent."""
        if request.text is not None:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="text cannot be combined with static interactive image prompts",
            )
        if request.negative_boxes_xyxy:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="negative boxes are concept-grounding prompts, not static SAM prompts",
            )
        if len(request.positive_boxes_xyxy) > 1:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="one static interactive prompt may contain at most one positive box",
            )
        if not (
            request.points_xy_label
            or request.positive_boxes_xyxy
            or request.previous_mask is not None
        ):
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="an interactive prompt needs a point, positive box, or previous mask",
            )
        if request.confidence_threshold is not None and not (
            0.0 <= request.confidence_threshold <= 1.0
        ):
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="confidence_threshold must be in [0, 1]",
            )

    def _segment_interactive_image(
        self,
        state: CachedInteractiveImageState,
        request: ImagePromptInput,
        *,
        session_value: _ImageSessionValue | None,
    ) -> ImageSegmentation:
        """Run one static-SAM prompt and optionally retain low-res result logits.

        The predictor keeps coordinates in original pixels through this boundary.
        A retained ``candidate_id`` therefore references *model-space logits*,
        not an RLE that has been thresholded and resized for HTTP transport.
        """
        self._validate_interactive_geometry(request, state)
        previous_mask_logits = self._resolve_previous_mask_logits(request, state, session_value)
        point_coords = (
            tuple((point[0], point[1]) for point in request.points_xy_label)
            if request.points_xy_label
            else None
        )
        point_labels = (
            tuple(point[2] for point in request.points_xy_label)
            if request.points_xy_label
            else None
        )
        box = request.positive_boxes_xyxy[0] if request.positive_boxes_xyxy else None
        output = self._require_interactive_predictor().predict(
            state,
            point_coords=point_coords,
            point_labels=point_labels,
            boxes_xyxy=box,
            previous_mask_logits=previous_mask_logits,
            multimask_output=request.multimask_output,
        )
        return self._serialize_interactive_result(output, state, request, session_value)

    @staticmethod
    def _validate_interactive_geometry(
        request: ImagePromptInput,
        state: CachedInteractiveImageState,
    ) -> None:
        """Validate all original-pixel static-SAM geometry before model execution."""
        geometry = state.geometry
        for box in request.positive_boxes_xyxy:
            _validate_pixel_box(
                box,
                width=geometry.original_width,
                height=geometry.original_height,
                field_name="positive_boxes_xyxy",
            )
        for point in request.points_xy_label:
            _validate_pixel_point(
                point,
                width=geometry.original_width,
                height=geometry.original_height,
            )

    def _resolve_previous_mask_logits(
        self,
        request: ImagePromptInput,
        state: CachedInteractiveImageState,
        session_value: _ImageSessionValue | None,
    ) -> torch.Tensor | None:
        """Resolve a session candidate or portable RLE into static-SAM mask logits."""
        previous = request.previous_mask
        if previous is None:
            return None
        if previous.rle is not None:
            try:
                binary_mask = decode_binary_mask(previous.rle)
            except RleCodecError as error:
                raise Sam3ApiError(
                    code=ErrorCode.INVALID_REQUEST,
                    message=f"previous_mask.rle is invalid: {error}",
                ) from error
            expected_size = (state.geometry.original_height, state.geometry.original_width)
            if binary_mask.shape != expected_size:
                raise Sam3ApiError(
                    code=ErrorCode.INVALID_REQUEST,
                    message=(
                        "previous_mask.rle size must match the cached/source image "
                        f"{expected_size}"
                    ),
                )
            # A portable binary RLE has no confidence values. Convert it to
            # saturated foreground/background logits before the static head
            # resizes it to the learned prompt-mask grid.
            return torch.from_numpy(binary_mask).to(dtype=torch.float32).mul_(64.0).sub_(32.0)

        candidate_id = previous.candidate_id
        if candidate_id is None:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="previous_mask requires a candidate_id or RLE",
            )
        if session_value is None:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="previous candidate IDs are only valid inside an image session",
            )
        logits = session_value.previous_mask_logits.get(candidate_id)
        if logits is None:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="previous candidate ID is unknown or has expired",
            )
        return logits

    def _serialize_interactive_result(
        self,
        result: InteractiveImageResult,
        state: CachedInteractiveImageState,
        request: ImagePromptInput,
        session_value: _ImageSessionValue | None,
    ) -> ImageSegmentation:
        """Encode static-SAM masks and retain only emitted candidates for refinement."""
        masks = result.masks
        scores = result.iou_predictions
        low_res_logits = result.low_res_mask_logits
        if (
            masks.ndim != 4
            or masks.size(0) != 1
            or scores.ndim != 2
            or scores.shape[:2] != masks.shape[:2]
            or low_res_logits.ndim != 4
            or low_res_logits.shape[:2] != masks.shape[:2]
        ):
            raise RuntimeError("static SAM result must be [1, candidates, height, width]")

        candidates: list[SegmentationCandidate] = []
        for index in range(masks.size(1)):
            score = float(scores[0, index].detach().to(device="cpu", dtype=torch.float32))
            if request.confidence_threshold is not None and score < request.confidence_threshold:
                continue
            binary_mask = masks[0, index].detach().to(device="cpu")
            candidate_id = (
                self._remember_interactive_candidate(
                    session_value,
                    low_res_logits[0, index],
                )
                if session_value is not None
                else None
            )
            candidates.append(
                SegmentationCandidate(
                    score=score,
                    box_xyxy=_binary_mask_box_xyxy(binary_mask),
                    mask=encode_binary_mask(binary_mask),
                    candidate_id=candidate_id,
                )
            )
        return ImageSegmentation(
            width=state.geometry.original_width,
            height=state.geometry.original_height,
            candidates=tuple(candidates),
        )

    @staticmethod
    def _remember_interactive_candidate(
        session_value: _ImageSessionValue,
        logits: torch.Tensor,
    ) -> str:
        """Keep an emitted low-res logit under a bounded, session-local integer token."""
        if len(session_value.previous_mask_logits) >= _MAX_INTERACTIVE_CANDIDATES_PER_SESSION:
            oldest_id = next(iter(session_value.previous_mask_logits))
            del session_value.previous_mask_logits[oldest_id]
        candidate_id = str(session_value.next_candidate_id)
        session_value.next_candidate_id += 1
        session_value.previous_mask_logits[candidate_id] = logits.detach().clone()
        return candidate_id

    def _normalize_boxes(
        self,
        boxes: tuple[PixelBox, ...],
        cached_state: CachedImageState,
        *,
        field_name: str,
    ) -> torch.Tensor:
        """Validate original-pixel ``xyxy`` boxes and convert them to native prompt space."""
        for box in boxes:
            _validate_pixel_box(
                box,
                width=cached_state.geometry.original_width,
                height=cached_state.geometry.original_height,
                field_name=field_name,
            )
        if not boxes:
            return torch.empty((0, 4), dtype=torch.float32)
        pixel_boxes = torch.tensor(boxes, dtype=torch.float32)
        return cached_state.geometry.xyxy_pixels_to_normalized_cxcywh(pixel_boxes)

    @staticmethod
    def _validate_prompt(request: ImagePromptInput, *, has_boxes: bool) -> None:
        """Reject malformed request combinations before the expensive detector forward pass."""
        if request.text is not None and not request.text.strip():
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="text prompt must not be empty",
            )
        if request.text is None and not has_boxes:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="text or at least one positive/negative box prompt is required",
            )
        if request.confidence_threshold is not None and not (
            0.0 <= request.confidence_threshold <= 1.0
        ):
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="confidence_threshold must be in [0, 1]",
            )

    def _record_image_request(self, operation: Callable[[], ResultValue]) -> ResultValue:
        """Run one public image operation and publish bounded outcome/latency metrics."""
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
        """Record one image request only when this service has an injected registry."""
        if self._metrics is not None:
            self._metrics.record_request(RequestDomain.IMAGE, outcome, duration_seconds)

    def _refresh_runtime_metrics(self) -> None:
        """Publish current session count and the latest safe CUDA memory sample."""
        metrics = self._metrics
        if metrics is None:
            return
        metrics.set_active_sessions(RequestDomain.IMAGE, self._sessions.active_count)
        try:
            snapshot = self._gpu_recovery.snapshot()
        except Exception:
            # Never expose a stale pre-fault sample as if it described the
            # current CUDA context; recovery/fatal handling owns the decision.
            metrics.clear_gpu_memory()
            return
        metrics.set_gpu_memory(
            GpuMemorySample(
                allocated_bytes=snapshot.allocated_bytes,
                reserved_bytes=snapshot.reserved_bytes,
                free_bytes=snapshot.free_bytes,
            )
        )

    def _run_gpu(
        self,
        operation: Callable[[], ResultValue],
        *,
        require_ready: bool = True,
    ) -> ResultValue:
        """Serialize one model operation and apply admission/recovery semantics."""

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
        """Clear caches after CUDA fault, then surface retry or terminate for a clean restart."""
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
                # An OOM whose cleanup/probe fails is both an OOM observation
                # and a fatal restart decision.
                self._metrics.record_cuda_fatal()
            self._fatal_exit(_FATAL_CUDA_EXIT_CODE)
            # Test doubles may deliberately return from ``fatal_exit``.  Do
            # not let the worker continue in that case.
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
        """Discard all GPU-resident cached sessions before allocator cache cleanup/probe."""
        self._sessions.close_all()
        if self._metrics is not None:
            self._metrics.set_active_sessions(RequestDomain.IMAGE, 0)
        if self._recovery_cleanup is not None:
            # The local image store is already detached. A sibling cleanup
            # failure must not prevent the recovery controller from deciding
            # whether the CUDA context is still safe.
            with suppress(Exception):
                self._recovery_cleanup()
        gc.collect()

    @staticmethod
    def _raise_if_closed(value: _ImageSessionValue, session_id: int) -> None:
        """Reject a record detached while its request was waiting for the GPU."""
        if value.closed:
            raise SessionNotFoundError(session_id)

    def _touch_session(
        self,
        record: ManagedSession[_ImageSessionValue],
    ) -> ImageSessionSummary:
        """Mirror a monotonic session touch in its public UTC idle-expiry metadata."""
        record.value.expires_at = _utc_now() + timedelta(seconds=self._config.session_ttl_seconds)
        return _session_summary(record)

    @staticmethod
    def _dispose_session(value: _ImageSessionValue) -> None:
        """Drop embedding references as soon as a session is detached from the store."""
        # ``SessionStore`` invokes disposal outside its own lock.  Coordinate
        # with a prediction through the value-local lock so delete/TTL/OOM
        # cleanup cannot clear CUDA tensors while a model call still uses
        # them.  The closed marker also protects a request that was already
        # queued on the GPU executor when this record was detached.
        with value.lock:
            if value.closed:
                return
            value.closed = True
            # ``ImageBackboneOutput`` is a TypedDict for model calls, while
            # the runtime object is the ordinary mutable dict returned by the
            # predictor.  Clear its tensor references eagerly on expiry/delete.
            cast(dict[str, object], value.cached_state.backbone_out).clear()
            value.previous_mask_logits.clear()
            value.interactive_state = None


def _validate_pixel_box(
    box: PixelBox,
    *,
    width: int,
    height: int,
    field_name: str,
) -> None:
    """Ensure one external image-space box is finite, ordered, and in bounds."""
    if len(box) != 4 or not all(math.isfinite(value) for value in box):
        raise Sam3ApiError(
            code=ErrorCode.INVALID_REQUEST,
            message=f"{field_name} entries must contain four finite numbers",
        )
    x0, y0, x1, y1 = box
    if not (0.0 <= x0 < x1 <= width and 0.0 <= y0 < y1 <= height):
        raise Sam3ApiError(
            code=ErrorCode.INVALID_REQUEST,
            message=(
                f"{field_name} entries must be ordered xyxy boxes inside "
                f"the image bounds [0,{width}]×[0,{height}]"
            ),
        )


def _validate_pixel_point(
    point: PixelPoint,
    *,
    width: int,
    height: int,
) -> None:
    """Ensure one external click is finite, labelled, and inside source-image bounds."""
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
    if not (0.0 <= x_coordinate <= width and 0.0 <= y_coordinate <= height):
        raise Sam3ApiError(
            code=ErrorCode.INVALID_REQUEST,
            message=(
                "point coordinates must lie inside the image bounds "
                f"[0,{width}]×[0,{height}]"
            ),
        )


def _binary_mask_box_xyxy(mask: torch.Tensor) -> PixelBox:
    """Derive an original-pixel half-open box from one binary source-size mask.

    Empty masks are valid SAM candidates. They receive an all-zero box instead
    of being dropped so the response keeps candidate score/RLE alignment.
    """
    if mask.ndim != 2:
        raise RuntimeError("interactive SAM mask must be two-dimensional")
    locations = torch.nonzero(mask, as_tuple=False)
    if locations.numel() == 0:
        return (0.0, 0.0, 0.0, 0.0)
    y_coordinates = locations[:, 0]
    x_coordinates = locations[:, 1]
    x0 = float(x_coordinates.min())
    y0 = float(y_coordinates.min())
    x1 = float(x_coordinates.max() + 1)
    y1 = float(y_coordinates.max() + 1)
    return (x0, y0, x1, y1)


def _serialize_grounding_result(
    result: ImageGroundingResult,
    cached_state: CachedImageState,
) -> ImageSegmentation:
    """Move only final masks/results to CPU and represent masks as compressed COCO RLE."""
    candidates: list[SegmentationCandidate] = []
    for index in range(result.scores.shape[0]):
        raw_box = result.boxes_xyxy[index].detach().to(device="cpu", dtype=torch.float32)
        box_values = tuple(float(value) for value in raw_box.tolist())
        if len(box_values) != 4:
            raise RuntimeError("SAM 3 result box must contain four coordinates")
        candidates.append(
            SegmentationCandidate(
                score=float(result.scores[index].detach().to(device="cpu", dtype=torch.float32)),
                box_xyxy=(box_values[0], box_values[1], box_values[2], box_values[3]),
                mask=encode_binary_mask(result.masks[index]),
            )
        )
    return ImageSegmentation(
        width=cached_state.geometry.original_width,
        height=cached_state.geometry.original_height,
        candidates=tuple(candidates),
    )


def _session_summary(record: ManagedSession[_ImageSessionValue]) -> ImageSessionSummary:
    """Build public session metadata without leaking internal timestamps or tensors."""
    return ImageSessionSummary(
        session_id=record.session_id,
        width=record.value.width,
        height=record.value.height,
        created_at=record.value.created_at,
        expires_at=record.value.expires_at,
    )


def _is_cuda_related(error: BaseException) -> bool:
    """Avoid escalating ordinary validation/model-shape bugs as CUDA-context failures."""
    kind = classify_cuda_fault(error)
    return kind is not GpuFaultKind.UNKNOWN or "cuda" in str(error).lower()


def _metric_outcome_for_error(error: BaseException) -> RequestOutcome:
    """Map transport-independent failures to the metrics registry's bounded labels."""
    if not isinstance(error, Sam3ApiError):
        return RequestOutcome.FAILED
    if error.code in {
        ErrorCode.INVALID_REQUEST,
        ErrorCode.CONFIGURATION_INVALID,
        ErrorCode.SESSION_NOT_FOUND,
    }:
        return RequestOutcome.INVALID_REQUEST
    if error.code is ErrorCode.REQUEST_REJECTED:
        return RequestOutcome.REJECTED
    if error.code in {ErrorCode.GPU_RECOVERING, ErrorCode.MODEL_UNAVAILABLE}:
        return RequestOutcome.GPU_RECOVERING
    return RequestOutcome.FAILED


def _utc_now() -> datetime:
    """Return an aware UTC timestamp for public session metadata."""
    return datetime.now(UTC)
