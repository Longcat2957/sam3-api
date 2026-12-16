"""Pydantic contracts for operational and image HTTP endpoints.

The image contracts intentionally do not import image decoding, RLE, or model
modules.  Keeping the public wire shapes independent from those implementation
layers means importing FastAPI/OpenAPI remains safe before CUDA startup.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sam3_api.runtime.config import ServiceMode
from sam3_api.runtime.state import ReadinessState


class OperationalResponse(BaseModel):
    """Shared strict serialization policy for externally visible status bodies."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class LivenessResponse(OperationalResponse):
    """Response proving that the HTTP worker process can answer requests."""

    status: Literal["live"]


class ReadinessResponse(OperationalResponse):
    """Response describing whether new GPU-bound work may be admitted."""

    status: Literal["ready", "not_ready"]
    readiness: ReadinessState
    reason: str | None = None


class RuntimeLimitsResponse(OperationalResponse):
    """Configured admission and in-memory session limits for this worker."""

    max_queue_depth: int = Field(ge=1)
    sync_wait_seconds: int = Field(ge=1)
    async_wait_seconds: int = Field(ge=1)
    sync_timeout_seconds: int = Field(ge=1)
    job_timeout_seconds: int = Field(ge=1)
    gpu_watchdog_seconds: int = Field(ge=1)
    job_max_retries: int = Field(ge=0)
    max_jobs: int = Field(ge=1)
    job_ttl_seconds: int = Field(ge=1)
    max_job_result_bytes: int = Field(ge=1)
    session_ttl_seconds: int = Field(ge=1)
    max_image_sessions: int = Field(ge=1)
    max_video_sessions: int = Field(ge=1)
    max_video_objects_per_session: int = Field(ge=1)
    max_upload_bytes: int = Field(ge=1)
    max_image_batch_items: int = Field(ge=1)
    max_image_batch_upload_bytes: int = Field(ge=1)
    max_image_pixels: int = Field(ge=1)
    max_video_frames: int = Field(ge=1)


class RuntimeModelResponse(OperationalResponse):
    """Local-only model provenance that does not open or deserialize a checkpoint."""

    checkpoint_filename: str
    asset_contract: Literal["models.lock.json"]
    revision: Literal["local-sha256-manifest"]


class RuntimeResponse(OperationalResponse):
    """Static profile plus current readiness for one GPU-owning service worker."""

    api_version: Literal["v1"]
    package_name: str
    package_version: str
    code_revision: str
    service_mode: ServiceMode
    readiness: ReadinessState
    capabilities: tuple[str, ...]
    limits: RuntimeLimitsResponse
    model: RuntimeModelResponse


class ImageContract(BaseModel):
    """Shared strict serialization policy for public image request/response bodies."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class PixelBoxRequest(ImageContract):
    """One original-image pixel box in public ``xyxy`` coordinate order.

    The server converts this shape to SAM 3's normalized ``cxcywh`` form only
    after it knows the uploaded image dimensions.  Coordinates are therefore
    deliberately not constrained to an upper bound at schema-validation time.
    """

    xyxy: tuple[float, float, float, float] = Field(
        description="Original-image pixel coordinates: [x0, y0, x1, y1]."
    )

    @model_validator(mode="after")
    def validate_nonempty_area(self) -> PixelBoxRequest:
        """Reject inverted or zero-area boxes without silently changing intent."""
        x0, y0, x1, y1 = self.xyxy
        if x1 <= x0 or y1 <= y0:
            raise ValueError("xyxy must satisfy x1 > x0 and y1 > y0")
        return self


class ImagePointRequest(ImageContract):
    """One original-image pixel point with SAM-compatible foreground/background label."""

    x: float = Field(ge=0, description="Zero-indexed original-image horizontal pixel.")
    y: float = Field(ge=0, description="Zero-indexed original-image vertical pixel.")
    label: Literal[0, 1] = Field(description="1 for foreground; 0 for background.")


class CocoCompressedRleRequest(ImageContract):
    """A client-supplied compressed COCO RLE mask for interactive refinement."""

    size: tuple[int, int] = Field(description="Mask size as [height, width].")
    counts: str = Field(min_length=1, description="Compressed COCO RLE count string.")

    @model_validator(mode="after")
    def validate_positive_size(self) -> CocoCompressedRleRequest:
        """Reject impossible dimensions before a service decodes the RLE payload."""
        height, width = self.size
        if height <= 0 or width <= 0:
            raise ValueError("RLE size values must be positive")
        return self


class PreviousMaskRequest(ImageContract):
    """Optional previous-candidate or RLE mask input for iterative image prompts.

    A future interactive runtime can resolve ``candidate_id`` from session
    memory, or accept an explicit RLE payload.  The API permits both so a
    caller can identify a cached candidate while supplying an updated mask.
    """

    candidate_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Opaque candidate identifier returned by an earlier prompt result.",
    )
    rle: CocoCompressedRleRequest | None = Field(
        default=None,
        description="Optional explicit compressed COCO RLE mask.",
    )

    @model_validator(mode="after")
    def validate_reference(self) -> PreviousMaskRequest:
        """Require at least one meaningful previous-mask representation."""
        if self.candidate_id is None and self.rle is None:
            raise ValueError("previous_mask requires candidate_id or rle")
        return self


class ImagePromptRequest(ImageContract):
    """Prompt inputs shared by one-shot and cached-image segmentation.

    All point and box coordinates are in the source image's original pixel
    coordinate system.  ``positive_boxes`` and ``negative_boxes`` make the
    detector's positive/negative geometry semantics explicit rather than
    overloading an undocumented numeric label.
    """

    text: str | None = Field(
        default=None,
        min_length=1,
        max_length=2_048,
        description="Optional natural-language concept prompt.",
    )
    mode: Literal["concept", "interactive"] = Field(
        default="concept",
        description=(
            "Use concept for SAM 3 text/positive-negative box grounding. Use interactive "
            "to force the static SAM point/positive-box/prior-mask path for this request."
        ),
    )
    positive_boxes: tuple[PixelBoxRequest, ...] = Field(
        default_factory=tuple,
        max_length=64,
        description="Positive original-image pixel xyxy boxes.",
    )
    negative_boxes: tuple[PixelBoxRequest, ...] = Field(
        default_factory=tuple,
        max_length=64,
        description="Negative original-image pixel xyxy boxes.",
    )
    points: tuple[ImagePointRequest, ...] = Field(
        default_factory=tuple,
        max_length=128,
        description="Foreground/background original-image pixel point prompts.",
    )
    previous_mask: PreviousMaskRequest | None = Field(
        default=None,
        description="Previous candidate or mask for iterative image refinement.",
    )
    multimask_output: bool = Field(
        default=True,
        description=(
            "For static interactive prompts, return multiple ambiguity candidates when true. "
            "Concept-grounding requests ignore this field."
        ),
    )
    confidence_threshold: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Optional inclusive candidate score threshold.",
    )

    @model_validator(mode="after")
    def validate_prompt_is_not_empty(self) -> ImagePromptRequest:
        """Require at least one semantic or geometric source of user intent."""
        if self.text is not None and not self.text.strip():
            raise ValueError("text prompt must not be blank")
        if (
            self.text is None
            and not self.positive_boxes
            and not self.negative_boxes
            and not self.points
            and self.previous_mask is None
        ):
            raise ValueError("at least one text, box, point, or previous_mask prompt is required")
        return self


class CocoCompressedRleResponse(ImageContract):
    """JSON-safe compressed COCO RLE mask emitted by the segmentation service."""

    size: tuple[int, int] = Field(description="Mask size as [height, width].")
    counts: str = Field(min_length=1, description="Compressed COCO RLE count string.")


class ImageSegmentationCandidateResponse(ImageContract):
    """One scored segmentation candidate in original-image coordinates."""

    score: float = Field(description="Model confidence score for this candidate.")
    box_xyxy: tuple[float, float, float, float] = Field(
        description="Original-image pixel coordinates: [x0, y0, x1, y1]."
    )
    mask: CocoCompressedRleResponse = Field(description="Compressed COCO RLE mask.")
    candidate_id: str | None = Field(
        default=None,
        max_length=128,
        description="Opaque server-side candidate reference for a later prompt.",
    )


class ImageSegmentationResult(ImageContract):
    """Segmentation output for one source image, regardless of request mode."""

    original_width: int = Field(gt=0, description="Uploaded image width in pixels.")
    original_height: int = Field(gt=0, description="Uploaded image height in pixels.")
    candidates: tuple[ImageSegmentationCandidateResponse, ...] = Field(
        default_factory=tuple,
        description="Score-ordered segmentation candidates.",
    )
    request_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional request correlation identifier.",
    )
    model_revision: str | None = Field(
        default=None,
        max_length=256,
        description="Optional local model/checkpoint revision used for this result.",
    )
    elapsed_ms: float | None = Field(
        default=None,
        ge=0,
        description="Optional end-to-end model execution time in milliseconds.",
    )


class ImageSegmentationsResponse(ImageContract):
    """Order-preserving collection of results for uploaded image inputs."""

    items: tuple[ImageSegmentationResult, ...] = Field(
        min_length=1,
        description="One result per source image in request order.",
    )


class ImageSessionResponse(ImageContract):
    """Metadata for one in-memory cached image session."""

    session_id: int = Field(
        ge=1,
        le=2**63 - 1,
        description="Positive opaque signed-64-bit session identifier.",
    )
    original_width: int = Field(gt=0, description="Cached source image width in pixels.")
    original_height: int = Field(gt=0, description="Cached source image height in pixels.")
    created_at: datetime = Field(description="UTC session creation timestamp.")
    expires_at: datetime = Field(description="UTC idle-expiry timestamp.")


class VideoContract(ImageContract):
    """Shared strict serialization policy for public video request/response bodies."""


class VideoPointRequest(VideoContract):
    """One original-video-frame point with a foreground/background prompt label."""

    x: float = Field(ge=0, description="Zero-indexed original-frame horizontal pixel.")
    y: float = Field(ge=0, description="Zero-indexed original-frame vertical pixel.")
    label: Literal[0, 1] = Field(description="1 for foreground; 0 for background.")


class VideoPromptRequest(VideoContract):
    """Prompt one tracked object on one zero-indexed original video frame.

    Coordinates remain in original-frame pixels at the HTTP boundary.  The
    video service owns any resize/normalization needed by its tracker.  Omit
    ``object_id`` to create an object; provide one to refine that object's
    tracking state on the specified frame.
    """

    frame_index: int = Field(ge=0, description="Zero-indexed frame receiving this prompt.")
    object_id: int | None = Field(
        default=None,
        ge=1,
        le=2**63 - 1,
        description="Existing positive object ID, or omit to create one.",
    )
    text: str | None = Field(
        default=None,
        min_length=1,
        max_length=2_048,
        description="Optional natural-language concept prompt.",
    )
    positive_boxes: tuple[PixelBoxRequest, ...] = Field(
        default_factory=tuple,
        max_length=64,
        description="Positive original-frame pixel xyxy boxes.",
    )
    negative_boxes: tuple[PixelBoxRequest, ...] = Field(
        default_factory=tuple,
        max_length=64,
        description="Negative original-frame pixel xyxy boxes.",
    )
    points: tuple[VideoPointRequest, ...] = Field(
        default_factory=tuple,
        max_length=128,
        description="Foreground/background original-frame pixel point prompts.",
    )

    @model_validator(mode="after")
    def validate_prompt_is_not_empty(self) -> VideoPromptRequest:
        """Require a semantic or geometric source of intent for the target frame."""
        if self.text is not None and not self.text.strip():
            raise ValueError("text prompt must not be blank")
        if (
            self.text is None
            and not self.positive_boxes
            and not self.negative_boxes
            and not self.points
        ):
            raise ValueError("at least one text, box, or point prompt is required")
        return self


class VideoObjectSegmentationResponse(VideoContract):
    """One tracked object's mask result for an original video frame."""

    object_id: int = Field(
        ge=1,
        le=2**63 - 1,
        description="Positive object identifier within one video session.",
    )
    score: float = Field(description="Tracker confidence score for this object/frame.")
    box_xyxy: tuple[float, float, float, float] = Field(
        description="Original-frame pixel coordinates: [x0, y0, x1, y1]."
    )
    mask: CocoCompressedRleResponse = Field(description="Compressed COCO RLE mask.")


class VideoPromptResponse(VideoContract):
    """Immediate result after applying one object prompt to a session frame."""

    frame_index: int = Field(ge=0, description="Frame on which the prompt was applied.")
    object: VideoObjectSegmentationResponse = Field(
        description="Initial or refined object result for the prompted frame."
    )


class VideoPropagationRequest(VideoContract):
    """Direction and optional scope for one streaming tracker propagation request."""

    direction: Literal["forward", "backward", "both"] = Field(
        description="Temporal direction from the service-selected prompt anchor(s)."
    )
    start_frame_index: int | None = Field(
        default=None,
        ge=0,
        description="Optional explicit zero-indexed frame from which to propagate.",
    )
    object_ids: tuple[int, ...] = Field(
        default_factory=tuple,
        max_length=256,
        description="Optional positive object-ID subset; empty means all session objects.",
    )

    @model_validator(mode="after")
    def validate_object_ids(self) -> VideoPropagationRequest:
        """Reject invalid object IDs before the service allocates tracker work."""
        if any(object_id <= 0 or object_id > 2**63 - 1 for object_id in self.object_ids):
            raise ValueError("object_ids must contain positive signed-64-bit integers")
        return self


class VideoPropagationFrameEvent(VideoContract):
    """One NDJSON line containing tracked results for an emitted video frame."""

    frame_index: int = Field(ge=0, description="Zero-indexed emitted frame index.")
    objects: tuple[VideoObjectSegmentationResponse, ...] = Field(
        description="Tracked objects emitted for this frame."
    )
    elapsed_ms: float | None = Field(
        default=None,
        ge=0,
        description="Optional tracker work elapsed time through this emitted frame.",
    )


class VideoSessionResponse(VideoContract):
    """Metadata for one in-memory decoded/tracker video session."""

    session_id: int = Field(
        ge=1,
        le=2**63 - 1,
        description="Positive opaque signed-64-bit session identifier.",
    )
    original_width: int = Field(gt=0, description="Source video width in pixels.")
    original_height: int = Field(gt=0, description="Source video height in pixels.")
    frame_count: int = Field(gt=0, description="Bounded decoded frame count in this session.")
    frames_per_second: float = Field(gt=0, description="Source/decoded nominal frame rate.")
    duration_seconds: float = Field(gt=0, description="Source video duration in seconds.")
    created_at: datetime = Field(description="UTC session creation timestamp.")
    expires_at: datetime = Field(description="UTC idle-expiry timestamp.")
    has_active_propagation: bool = Field(
        default=False,
        description="Whether this session currently owns its single propagation slot.",
    )
