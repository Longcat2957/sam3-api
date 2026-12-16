# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from facebookresearch/sam3 at commit
# 46957e47805eaa273f4aa7bbbd25a88bca9108ce, especially
# sam3/model/sam3_tracker_base.py. Adapted code remains subject to the SAM
# License distributed with this service.

"""Session-local native SAM 3 video tracking inference.

The upstream video predictor combines UI state, object association, media
decoding, detector prompting, static SAM decoding, and temporal memory in one
large class.  This module retains only the model-side portion, expressed in
small typed records:

``RGB frame -> shared FPN -> prompt or propagation decoder -> memory``.

It deliberately owns no FastAPI types, video decoder, CUDA queue, recovery
policy, or RLE serialization.  The application service supplies decoded
``VideoFrame`` values serially and owns the surrounding resource policy.

SAM 3.1 packs the selected prompts at the common anchor and keeps bounded
directional histories for the group. Legacy SAM 3 keeps per-object banks.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Literal, Protocol, cast

import numpy as np
import torch
import torch.nn.functional as functional
from torch import Tensor

from sam3_api.errors import ErrorCode, Sam3ApiError
from sam3_api.media.images import ImageGeometry, PreparedImage, prepare_image
from sam3_api.media.video import VideoFrame, VideoProbe

from .image_predictor import CachedImageState, ImageGroundingResult, Sam3ImagePredictor
from .interactive import (
    HighResolutionFeatures,
    InteractiveMaskOutput,
    PointPrompts,
    merge_boxes_as_point_prompts,
)
from .multiplex import MultiplexHistory, MultiplexMemoryCore, ObjectMasks, PropagationGrid
from .tracker import TrackerFrameOutput, TrackerMemoryBank
from .video_model import NativeVideoTrackerModel, VideoFrameBackboneFeatures

type PixelBox = tuple[float, float, float, float]
"""One original-video-frame ``(x0, y0, x1, y1)`` box."""

type PixelPoint = tuple[float, float, int]
"""One original-video-frame ``(x, y, foreground/background label)`` point."""

type PropagationDirection = Literal["forward", "backward"]
"""Runtime-validated propagation direction: ``forward`` or ``backward``."""

_MAX_OBJECT_ID = 2**63 - 1
"""Largest signed 64-bit numeric object identifier accepted by the API boundary."""


class FrameEncoder(Protocol):
    """Injectable frame encoder used by the predictor and small CPU tests."""

    def __call__(self, prepared: PreparedImage) -> VideoFrameBackboneFeatures:
        """Return native detector/interactive FPN tensors for one prepared frame."""


class ConceptPredictor(Protocol):
    """Narrow cached detector surface needed for text/complex-box initialization."""

    def predict(
        self,
        state: CachedImageState,
        *,
        text: str | None,
        positive_boxes: Tensor | None = None,
        negative_boxes: Tensor | None = None,
        confidence_threshold: float | None = None,
    ) -> ImageGroundingResult:
        """Ground a concept using the already-encoded detector visual features."""


@dataclass(frozen=True, slots=True)
class VideoTrackingPrompt:
    """Model-facing prompt data in original-frame pixel coordinates.

    The application service may pass its own structurally equivalent prompt
    record.  This record exists for CLI/model tests and documents the complete
    model contract without importing application or HTTP code.
    """

    object_id: int | None = None
    frame_index: int | None = None
    text: str | None = None
    positive_boxes: tuple[PixelBox, ...] = ()
    negative_boxes: tuple[PixelBox, ...] = ()
    points: tuple[PixelPoint, ...] = ()


@dataclass(frozen=True, slots=True)
class TrackedVideoObject:
    """One original-frame tracker result ready for application RLE encoding.

    ``mask`` is always a two-dimensional boolean NumPy array in the source
    frame's width/height, never a model tensor.  ``is_present`` distinguishes
    a meaningful zero-sized mask from an object that the native object-score
    head marked absent.  The application layer may omit absent propagation
    results while retaining their temporal no-object memory internally.
    """

    object_id: int
    frame_index: int
    mask: np.ndarray
    score: float
    box_xyxy: PixelBox
    is_present: bool


@dataclass(slots=True)
class _Anchor:
    """Latest prompt and the shared propagation grid at that frame."""

    grid: PropagationGrid
    masks: ObjectMasks
    result: TrackedVideoObject


@dataclass(slots=True)
class _TrackedObjectState:
    """Mutable model state for exactly one object in one video session."""

    object_id: int
    forward_memory: TrackerMemoryBank = field(default_factory=TrackerMemoryBank.empty)
    backward_memory: TrackerMemoryBank = field(default_factory=TrackerMemoryBank.empty)
    conditioning_results: dict[int, TrackedVideoObject] = field(default_factory=dict)
    anchor: _Anchor | None = None


@dataclass(slots=True)
class _CachedVideoFrame:
    """At-most-one-frame GPU cache shared by all objects at that frame index."""

    frame_index: int
    prepared: PreparedImage
    features: VideoFrameBackboneFeatures
    high_res_features: HighResolutionFeatures


@dataclass(slots=True)
class NativeVideoTrackerSession:
    """Process-local temporal state for one decoded video.

    This is intentionally not serializable or recoverable.  It contains GPU
    tensors through its memory banks and a one-frame feature cache, so a CUDA
    recovery or worker restart must discard it rather than attempting a stale
    session restore.
    """

    frame_count: int
    objects: dict[int, _TrackedObjectState] = field(default_factory=dict)
    next_object_id: int = 1
    closed: bool = False
    _frame_cache: _CachedVideoFrame | None = None
    histories: dict[PropagationDirection, MultiplexHistory] = field(default_factory=dict)
    selection: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class _PromptValues:
    """Validated structural prompt fields independent of application classes."""

    object_id: int | None
    frame_index: int | None
    text: str | None
    positive_boxes: tuple[PixelBox, ...]
    negative_boxes: tuple[PixelBox, ...]
    points: tuple[PixelPoint, ...]


class NativeVideoTrackerPredictor:
    """Run native static-SAM and temporal-memory video tracking.

    The predictor has no current-video global.  Its caller creates a
    :class:`NativeVideoTrackerSession` per decoded input and serializes calls
    through the service's GPU executor.  This separation is important: the
    predictor can be reused by CLI and FastAPI while queue admission, OOM
    handling, TTL, and temporary-video cleanup stay in the application layer.
    """

    def __init__(
        self,
        model: NativeVideoTrackerModel,
        *,
        frame_encoder: FrameEncoder | None = None,
        concept_predictor: ConceptPredictor | None = None,
        use_bfloat16_autocast: bool = True,
    ) -> None:
        """Bind one strict-loaded video graph and optional test-only adapters.

        ``frame_encoder`` preserves the production image-preprocessing path but
        lets CPU contract tests inject tiny FPN tensors instead of allocating a
        full SAM 3 graph.  ``concept_predictor`` similarly makes detector
        grounding testable without a text encoder; production lazily creates a
        :class:`Sam3ImagePredictor` over the detector submodule.
        """
        self.model = model.eval()
        self.device = self.model.device
        self._frame_encoder = frame_encoder or self._encode_with_model
        self._concept_predictor = concept_predictor
        self.use_bfloat16_autocast = use_bfloat16_autocast

    @contextmanager
    def _inference_context(self) -> Iterator[None]:
        """Make no-grad/BF16 policy explicit at the model-side public boundary."""
        with torch.inference_mode():
            if self.device.type == "cuda" and self.use_bfloat16_autocast:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    yield
            else:
                yield

    def create_session(self, probe: VideoProbe) -> NativeVideoTrackerSession:
        """Create empty model state for a previously bounded/probed video."""
        if probe.frame_count <= 0:
            raise ValueError("video probe frame_count must be positive")
        return NativeVideoTrackerSession(frame_count=probe.frame_count)

    def warm_up(self) -> None:
        """Exercise visual FPN, static SAM, and temporal memory before readiness.

        The synthetic frame is deliberately tiny at the source boundary; native
        preprocessing still produces the checkpoint-required 1008-square input.
        Running a foreground prompt makes this a real tracker-core warm-up,
        rather than a shallow checkpoint/device check.
        """
        state = NativeVideoTrackerSession(frame_count=2)
        frame = VideoFrame(
            index=0,
            timestamp_seconds=0.0,
            pixels=np.zeros((2, 2, 3), dtype=np.uint8),
        )
        try:
            result = self.prompt_frame(
                state,
                frame,
                VideoTrackingPrompt(points=((0.5, 0.5, 1),)),
            )
            if isinstance(self.model.temporal_core, MultiplexMemoryCore):
                following = VideoFrame(index=1, timestamp_seconds=1 / 30, pixels=frame.pixels)
                self.advance_objects(state, following, (result.object_id,), direction="forward")
        finally:
            self.close(state)

    def prompt_frame(
        self,
        state: NativeVideoTrackerSession,
        frame: VideoFrame,
        prompt: VideoTrackingPrompt | object,
    ) -> TrackedVideoObject:
        """Create or refine one object on a conditioning frame.

        Point and one positive-box prompts run directly through static SAM.
        Text, negative boxes, or multiple positive boxes first run the native
        detector over the *same cached visual FPN*; its best mask becomes a
        dense static-SAM prior.  Thus no accepted prompt modality is silently
        discarded when temporal tracking begins.
        """
        self._require_open_state(state)
        self._validate_frame_index(state, frame)
        values = self._coerce_prompt(prompt)
        if values.frame_index is not None and values.frame_index != frame.index:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="video prompt frame_index does not match the supplied source frame",
            )
        object_state, is_new_object = self._prepare_object_for_prompt(state, values.object_id)
        with self._inference_context():
            cached_frame = self._get_frame_cache(state, frame)
            previous_mask_logits = (
                self._detector_mask_prior(cached_frame, values)
                if self._requires_detector_prior(values)
                else None
            )
            points, static_box = self._static_prompt_inputs(cached_frame.prepared.geometry, values)
            core = self.model.temporal_core
            if isinstance(core, MultiplexMemoryCore):
                anchor = self._prompt_multiplex(
                    core,
                    cached_frame,
                    object_state.object_id,
                    points,
                    static_box,
                    previous_mask_logits,
                )
                object_state.anchor = anchor
                state.objects[object_state.object_id] = object_state
                state.next_object_id = max(state.next_object_id, object_state.object_id + 1)
                state.histories.clear()
                return anchor.result
            tracker_features, tracker_positions = cached_frame.features.as_tracker_tokens()
            conditioned = core.condition_current_features(
                frame_index=frame.index,
                is_initial_conditioning_frame=True,
                current_vision_features=tracker_features,
                current_vision_positions=tracker_positions,
                feature_size=cached_frame.features.feature_size,
                memory_bank=object_state.forward_memory,
                num_frames=state.frame_count,
            )
            static_output = self.model.static_sam.forward(
                conditioned.features,
                points=points,
                boxes=static_box,
                previous_mask_logits=previous_mask_logits,
                high_res_features=cached_frame.high_res_features,
                multimask_output=True,
            )
            frame_output, result = self._commit_static_output(
                cached_frame=cached_frame,
                frame_index=frame.index,
                object_id=object_state.object_id,
                tracker_features=tracker_features,
                static_output=static_output,
                is_mask_from_points=points is not None or static_box is not None,
            )

        # Prompted frames are conditioning frames for *both* independent time
        # directions.  This lets one click anchor a later forward/backward
        # propagation without leaking non-conditioning history between them.
        object_state.forward_memory = object_state.forward_memory.with_frame(
            frame_output,
            is_conditioning=True,
        )
        object_state.backward_memory = object_state.backward_memory.with_frame(
            frame_output,
            is_conditioning=True,
        )
        object_state.conditioning_results[frame.index] = result
        if is_new_object:
            state.objects[object_state.object_id] = object_state
            state.next_object_id = max(state.next_object_id, object_state.object_id + 1)
        return result

    def _prompt_multiplex(
        self,
        core: MultiplexMemoryCore,
        cached: _CachedVideoFrame,
        object_id: int,
        points: PointPrompts | None,
        box: Tensor | None,
        prior: Tensor | None,
    ) -> _Anchor:
        """Decode clicks with the interactive head and retain a compact anchor for replays."""
        grid = cached.features.propagation
        if grid is None:
            raise RuntimeError("SAM 3.1 prompt has no propagation features")
        points = merge_boxes_as_point_prompts(points, box)
        dense = None
        if prior is not None:
            dense = core.interactive_mask_downsample((prior > 0).float())
        if points is None:
            points = (
                torch.zeros(1, 1, 2, device=self.device),
                torch.full((1, 1), -1, device=self.device, dtype=torch.long),
            )
        output = self.model.static_sam.forward(
            cached.features.image_embeddings + core.no_mem_embed.reshape(1, 256, 1, 1),
            points=points,
            previous_mask_logits=dense,
            high_res_features=cached.high_res_features,
            multimask_output=points[0].size(1) <= 1 and dense is None,
        )
        selected = ObjectMasks.select(output)
        result = self._restore_tracked_result(
            geometry=cached.prepared.geometry,
            frame_index=cached.frame_index,
            object_id=object_id,
            selected_low_res=selected.logits,
            selected_iou=selected.iou,
            object_scores=selected.scores,
        )
        return _Anchor(grid, selected, result)

    def advance_objects(
        self,
        state: NativeVideoTrackerSession,
        frame: VideoFrame,
        object_ids: tuple[int, ...],
        *,
        direction: PropagationDirection,
    ) -> tuple[TrackedVideoObject | None, ...]:
        """Track a common-anchor group in stable request order, including absent slots."""
        core = self.model.temporal_core
        if not isinstance(core, MultiplexMemoryCore):
            return tuple(
                self.advance_frame(state, frame, oid, direction=direction) for oid in object_ids
            )
        self._require_open_state(state)
        self._validate_frame_index(state, frame)
        if direction not in {"forward", "backward"}:
            raise ValueError("direction must be 'forward' or 'backward'")
        if not object_ids or len(set(object_ids)) != len(object_ids):
            raise ValueError("multiplex tracking requires distinct object IDs")
        anchors: list[_Anchor] = []
        for oid in object_ids:
            anchor = self._get_existing_object(state, oid).anchor
            if anchor is None:
                raise ValueError("multiplex object has no conditioning prompt")
            anchors.append(anchor)
        start = anchors[0].result.frame_index
        if any(a.result.frame_index != start for a in anchors):
            raise ValueError("multiplex objects require a common prompt frame")
        if frame.index == start or state.selection != object_ids:
            state.histories.clear()
            state.selection = object_ids
        if frame.index == start:
            return tuple(a.result if a.result.is_present else None for a in anchors)

        step = 1 if direction == "forward" else -1
        history = state.histories.get(direction)
        if frame.index != (history.last_index if history else start) + step:
            raise ValueError("multiplex tracking requires consecutive frames from the prompt")
        with self._inference_context():
            if history is None:
                prompts = ObjectMasks.stack([a.masks for a in anchors])
                history = core.start(start, anchors[0].grid, prompts)
                state.histories[direction] = history
            state._frame_cache = None
            prepared = prepare_image(frame.pixels)
            grid, high_res = self.model.encode_propagation(prepared.tensor.to(self.device))
            masks = core.advance(
                grid, high_res, history, frame.index, state.frame_count, len(object_ids)
            )
            return tuple(
                self._restore_tracked_result(
                    geometry=prepared.geometry,
                    frame_index=frame.index,
                    object_id=oid,
                    selected_low_res=masks.logits[i : i + 1],
                    selected_iou=masks.iou[i : i + 1],
                    object_scores=masks.scores[i : i + 1],
                )
                if present
                else None
                for i, (oid, present) in enumerate(
                    zip(object_ids, (masks.scores[:, 0] > 0).tolist(), strict=True)
                )
            )

    def advance_frame(
        self,
        state: NativeVideoTrackerSession,
        frame: VideoFrame,
        object_id: int,
        *,
        direction: PropagationDirection,
    ) -> TrackedVideoObject | None:
        """Propagate one object to one frame in an isolated temporal direction.

        A call for an already-prompted anchor returns its stored conditioning
        result without rebuilding temporal memory.  For ordinary frames, a
        no-object score still commits the native no-object pointer/memory but
        returns ``None`` so an NDJSON application adapter can omit that object.
        """
        core = self.model.temporal_core
        if isinstance(core, MultiplexMemoryCore):
            return self.advance_objects(state, frame, (object_id,), direction=direction)[0]
        self._require_open_state(state)
        self._validate_frame_index(state, frame)
        if direction not in {"forward", "backward"}:
            raise ValueError("direction must be 'forward' or 'backward'")
        object_state = self._get_existing_object(state, object_id)
        conditioning_result = object_state.conditioning_results.get(frame.index)
        if conditioning_result is not None:
            return conditioning_result if conditioning_result.is_present else None

        track_in_reverse = direction == "backward"
        memory_bank = (
            object_state.backward_memory if track_in_reverse else object_state.forward_memory
        )
        if not memory_bank.conditioning_frames:
            raise Sam3ApiError(
                code=ErrorCode.REQUEST_REJECTED,
                message="video object needs a conditioning prompt before propagation",
            )
        with self._inference_context():
            cached_frame = self._get_frame_cache(state, frame)
            tracker_features, tracker_positions = cached_frame.features.as_tracker_tokens()
            conditioned = core.condition_current_features(
                frame_index=frame.index,
                is_initial_conditioning_frame=False,
                current_vision_features=tracker_features,
                current_vision_positions=tracker_positions,
                feature_size=cached_frame.features.feature_size,
                memory_bank=memory_bank,
                num_frames=state.frame_count,
                track_in_reverse=track_in_reverse,
            )
            static_output = self.model.static_sam.forward(
                conditioned.features,
                high_res_features=cached_frame.high_res_features,
                multimask_output=True,
            )
            frame_output, result = self._commit_static_output(
                cached_frame=cached_frame,
                frame_index=frame.index,
                object_id=object_state.object_id,
                tracker_features=tracker_features,
                static_output=static_output,
                is_mask_from_points=False,
            )

        if track_in_reverse:
            object_state.backward_memory = object_state.backward_memory.with_frame(
                frame_output,
                is_conditioning=False,
            )
        else:
            object_state.forward_memory = object_state.forward_memory.with_frame(
                frame_output,
                is_conditioning=False,
            )
        return result if result.is_present else None

    def remove_object(self, state: NativeVideoTrackerSession, object_id: int) -> None:
        """Release one object's forward/backward GPU memory banks."""
        self._require_open_state(state)
        if object_id not in state.objects:
            raise Sam3ApiError(
                code=ErrorCode.SESSION_NOT_FOUND,
                message=f"video object {object_id} was not found in this session",
            )
        del state.objects[object_id]
        state.histories.clear()

    def reset(self, state: NativeVideoTrackerSession) -> None:
        """Discard prompts, temporal banks, and the current frame cache."""
        self._require_open_state(state)
        state.objects.clear()
        state.histories.clear()
        state.selection = ()
        state.next_object_id = 1
        state._frame_cache = None

    def close(self, state: NativeVideoTrackerSession) -> None:
        """Release model-side session tensors without touching decoded media ownership."""
        if state.closed:
            return
        self.reset(state)
        state.closed = True

    def _encode_with_model(self, prepared: PreparedImage) -> VideoFrameBackboneFeatures:
        """Move the shared native preprocessing tensor to the loaded model once."""
        image_tensor = prepared.tensor.to(device=self.device, dtype=torch.float32)
        return self.model.encode_frame(image_tensor)

    def _get_frame_cache(
        self,
        state: NativeVideoTrackerSession,
        frame: VideoFrame,
    ) -> _CachedVideoFrame:
        """Encode/project at most one source frame and reuse it across objects."""
        existing = state._frame_cache
        if existing is not None and existing.frame_index == frame.index:
            return existing
        prepared = prepare_image(frame.pixels)
        features = self._frame_encoder(prepared)
        high_res_features = self.model.static_sam.project_high_res_features(
            features.raw_high_res_features
        )
        cached = _CachedVideoFrame(
            frame_index=frame.index,
            prepared=prepared,
            features=features,
            high_res_features=high_res_features,
        )
        state._frame_cache = cached
        return cached

    def _detector_mask_prior(
        self,
        cached_frame: _CachedVideoFrame,
        prompt: _PromptValues,
    ) -> Tensor:
        """Use detector grounding as a dense static-SAM prompt without a second ViT pass."""
        predictor = self._get_concept_predictor()
        positive_boxes = self._detector_boxes(
            prompt.positive_boxes,
            cached_frame.prepared.geometry,
            field_name="positive_boxes",
        )
        negative_boxes = self._detector_boxes(
            prompt.negative_boxes,
            cached_frame.prepared.geometry,
            field_name="negative_boxes",
        )
        detector_state = CachedImageState(
            prepared=cached_frame.prepared,
            backbone_out=cached_frame.features.detector_backbone,
            device=self.device,
        )
        result = predictor.predict(
            detector_state,
            text=prompt.text,
            positive_boxes=positive_boxes,
            negative_boxes=negative_boxes,
            # Text initialization must expose the detector's best available
            # result. A user-facing threshold belongs to the application API,
            # not to this internal static-SAM prior bridge.
            confidence_threshold=0.0,
        )
        if result.scores.numel() == 0 or result.mask_logits.shape[0] == 0:
            raise Sam3ApiError(
                code=ErrorCode.REQUEST_REJECTED,
                message="the concept/box prompt did not produce an initial video object",
            )
        candidate_index = int(torch.argmax(result.scores).item())
        selected_logits = result.mask_logits[candidate_index : candidate_index + 1]
        if selected_logits.ndim != 3:
            raise RuntimeError(
                "grounding result mask logits must have shape [candidate, height, width]"
            )
        model_size = self._memory_image_size()
        prior = functional.interpolate(
            selected_logits.unsqueeze(1).float(),
            size=(model_size, model_size),
            mode="bilinear",
            align_corners=False,
        )
        # The static SAM prompt encoder is trained on stable transport logits;
        # detector values outside this range do not add useful prompt signal.
        return torch.clamp(prior, min=-32.0, max=32.0)

    def _get_concept_predictor(self) -> ConceptPredictor:
        """Lazily create the detector adapter only when a prompt needs grounding."""
        predictor = self._concept_predictor
        if predictor is None:
            predictor = Sam3ImagePredictor(
                self.model.detector,
                device=self.device,
                use_bfloat16_autocast=self.use_bfloat16_autocast,
            )
            self._concept_predictor = predictor
        return predictor

    def _static_prompt_inputs(
        self,
        geometry: ImageGeometry,
        prompt: _PromptValues,
    ) -> tuple[PointPrompts | None, Tensor | None]:
        """Map one frame's public points/box to static SAM model coordinates."""
        point_prompts = self._static_points(prompt.points, geometry)
        # Multiple positive boxes use detector grounding as a complete prior;
        # passing an arbitrary first box to static SAM would hide user intent.
        static_box = (
            self._static_box(prompt.positive_boxes[0], geometry)
            if len(prompt.positive_boxes) == 1
            else None
        )
        if (
            point_prompts is None
            and static_box is None
            and not self._requires_detector_prior(prompt)
        ):
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="video prompt needs text, a box, or a point",
            )
        return point_prompts, static_box

    def _static_points(
        self,
        points: tuple[PixelPoint, ...],
        geometry: ImageGeometry,
    ) -> PointPrompts | None:
        """Validate/move original-frame clicks into native square-model pixels."""
        if not points:
            return None
        coordinates = torch.tensor(
            [[point[0], point[1]] for point in points],
            device=self.device,
            dtype=torch.float32,
        ).unsqueeze(0)
        labels = torch.tensor(
            [[point[2] for point in points]],
            device=self.device,
            dtype=torch.long,
        )
        if not bool(torch.isfinite(coordinates).all()):
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="video points must be finite",
            )
        x_coordinates = coordinates[..., 0]
        y_coordinates = coordinates[..., 1]
        if (
            bool((x_coordinates < 0).any())
            or bool((x_coordinates > geometry.original_width).any())
            or bool((y_coordinates < 0).any())
            or bool((y_coordinates > geometry.original_height).any())
        ):
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="video points must lie inside the original frame bounds",
            )
        if not bool(((labels == 0) | (labels == 1)).all()):
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="video point labels must be 0 (background) or 1 (foreground)",
            )
        return geometry.points_pixels_to_model(coordinates), labels

    def _static_box(self, box: PixelBox, geometry: ImageGeometry) -> Tensor:
        """Validate/map one original-frame xyxy box for static SAM corner prompts."""
        self._validate_boxes((box,), geometry, field_name="positive_boxes")
        source = torch.tensor([box], device=self.device, dtype=torch.float32)
        corners = geometry.points_pixels_to_model(source.reshape(1, 2, 2))
        return corners.reshape(1, 4)

    def _detector_boxes(
        self,
        boxes: tuple[PixelBox, ...],
        geometry: ImageGeometry,
        *,
        field_name: str,
    ) -> Tensor:
        """Convert all original-frame boxes to detector normalized cxcywh tensors."""
        self._validate_boxes(boxes, geometry, field_name=field_name)
        if not boxes:
            return torch.empty((0, 4), device=self.device, dtype=torch.float32)
        source = torch.tensor(boxes, device=self.device, dtype=torch.float32)
        return geometry.xyxy_pixels_to_normalized_cxcywh(source)

    def _commit_static_output(
        self,
        *,
        cached_frame: _CachedVideoFrame,
        frame_index: int,
        object_id: int,
        tracker_features: Tensor,
        static_output: InteractiveMaskOutput,
        is_mask_from_points: bool,
    ) -> tuple[TrackerFrameOutput, TrackedVideoObject]:
        """Choose one SAM candidate, encode memory, and restore source-frame output."""
        low_res_masks = static_output.low_res_masks
        iou_predictions = static_output.iou_predictions
        mask_tokens = static_output.mask_tokens
        object_scores = static_output.object_score_logits
        if (
            low_res_masks.ndim != 4
            or low_res_masks.size(0) != 1
            or iou_predictions.ndim != 2
            or iou_predictions.shape[:1] != (1,)
            or mask_tokens.ndim != 3
            or mask_tokens.size(0) != 1
        ):
            raise RuntimeError(
                "native video tracker supports exactly one object/frame prompt batch"
            )
        if low_res_masks.size(1) != iou_predictions.size(1) or mask_tokens.size(
            1
        ) != iou_predictions.size(1):
            raise RuntimeError("static SAM candidate masks, scores, and tokens must align")
        candidate_index = int(torch.argmax(iou_predictions[0]).item())
        selected_low_res = low_res_masks[:, candidate_index : candidate_index + 1].float()
        selected_token = mask_tokens[:, candidate_index]
        selected_iou = iou_predictions[:, candidate_index : candidate_index + 1]
        model_size = self._memory_image_size()
        high_res_for_memory = functional.interpolate(
            selected_low_res,
            size=(model_size, model_size),
            mode="bilinear",
            align_corners=False,
        )
        core = self.model.temporal_core
        if isinstance(core, MultiplexMemoryCore):
            raise RuntimeError("per-object memory is exclusive to the legacy tracker")
        frame_output = core.build_frame_output(
            frame_index=frame_index,
            current_vision_features=tracker_features,
            feature_size=cached_frame.features.feature_size,
            predicted_mask_logits=high_res_for_memory,
            sam_output_token=selected_token,
            object_score_logits=object_scores,
            is_mask_from_points=is_mask_from_points,
            iou_scores=selected_iou,
        )
        return frame_output, self._restore_tracked_result(
            geometry=cached_frame.prepared.geometry,
            frame_index=frame_index,
            object_id=object_id,
            selected_low_res=selected_low_res,
            selected_iou=selected_iou,
            object_scores=object_scores,
        )

    def _restore_tracked_result(
        self,
        *,
        geometry: ImageGeometry,
        frame_index: int,
        object_id: int,
        selected_low_res: Tensor,
        selected_iou: Tensor,
        object_scores: Tensor,
    ) -> TrackedVideoObject:
        """Restore selected logits to source pixels and compute safe public metadata."""
        if object_scores.ndim == 1:
            object_scores = object_scores.unsqueeze(1)
        if object_scores.shape != (1, 1):
            raise RuntimeError("static SAM object_score_logits must have shape [1, 1]")
        is_present = bool(object_scores[0, 0] > 0)
        restored_logits = geometry.restore_mask_logits(selected_low_res)
        if is_present:
            mask = restored_logits[0, 0].detach().to("cpu").numpy() > 0.0
            score = float(
                torch.clamp(selected_iou[0, 0].float() * object_scores[0, 0].sigmoid(), 0.0, 1.0)
                .detach()
                .cpu()
                .item()
            )
            box = _mask_box(mask)
        else:
            height = geometry.original_height
            width = geometry.original_width
            mask = np.zeros((height, width), dtype=np.bool_)
            score = 0.0
            box = (0.0, 0.0, 0.0, 0.0)
        return TrackedVideoObject(
            object_id=object_id,
            frame_index=frame_index,
            mask=np.asarray(mask, dtype=np.bool_),
            score=score,
            box_xyxy=box,
            is_present=is_present,
        )

    def _memory_image_size(self) -> int:
        """Return the tracker-configured full-resolution memory-mask size."""
        core = self.model.temporal_core
        if isinstance(core, MultiplexMemoryCore):
            return self.model.static_sam.config.input_image_size[0]
        image_size = core.config.image_size
        if image_size <= 0:
            raise RuntimeError("native tracker memory image_size must be positive")
        return image_size

    @staticmethod
    def _requires_detector_prior(prompt: _PromptValues) -> bool:
        """Choose detector grounding for modalities static SAM cannot represent alone."""
        return bool(
            prompt.text is not None or prompt.negative_boxes or len(prompt.positive_boxes) > 1
        )

    def _prepare_object_for_prompt(
        self,
        state: NativeVideoTrackerSession,
        requested_object_id: int | None,
    ) -> tuple[_TrackedObjectState, bool]:
        """Resolve prompt target without leaking a failed initialization into state."""
        if requested_object_id is not None:
            if requested_object_id <= 0 or requested_object_id > _MAX_OBJECT_ID:
                raise Sam3ApiError(
                    code=ErrorCode.INVALID_REQUEST,
                    message="video object_id must be a positive signed-64-bit integer",
                )
            existing = state.objects.get(requested_object_id)
            if existing is not None:
                return existing, False
            object_id = requested_object_id
        else:
            if state.next_object_id > _MAX_OBJECT_ID:
                raise Sam3ApiError(
                    code=ErrorCode.REQUEST_REJECTED,
                    message="video object ID counter is exhausted",
                )
            object_id = state.next_object_id
        tracked = _TrackedObjectState(object_id=object_id)
        return tracked, True

    @staticmethod
    def _get_existing_object(
        state: NativeVideoTrackerSession,
        object_id: int,
    ) -> _TrackedObjectState:
        """Return one object or expose a safe client-facing missing-object error."""
        object_state = state.objects.get(object_id)
        if object_state is None:
            raise Sam3ApiError(
                code=ErrorCode.SESSION_NOT_FOUND,
                message=f"video object {object_id} was not found in this session",
            )
        return object_state

    @staticmethod
    def _require_open_state(state: NativeVideoTrackerSession) -> None:
        """Reject use-after-close before allocating image or CUDA tensors."""
        if state.closed:
            raise Sam3ApiError(
                code=ErrorCode.SESSION_NOT_FOUND,
                message="video session model state is already closed",
            )

    @staticmethod
    def _validate_frame_index(state: NativeVideoTrackerSession, frame: VideoFrame) -> None:
        """Keep tracker indices in the bounded decode range supplied by the service."""
        if frame.index < 0 or frame.index >= state.frame_count:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message=(
                    f"video frame_index {frame.index} is outside [0, {state.frame_count - 1}]"
                ),
            )

    @staticmethod
    def _coerce_prompt(prompt: VideoTrackingPrompt | object) -> _PromptValues:
        """Read application/test prompt records without importing their transport types."""
        object_id_value = getattr(prompt, "object_id", None)
        if object_id_value is not None and (
            not isinstance(object_id_value, int) or isinstance(object_id_value, bool)
        ):
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="video object_id must be an integer when supplied",
            )
        frame_index_value = getattr(prompt, "frame_index", None)
        if frame_index_value is not None and (
            not isinstance(frame_index_value, int) or isinstance(frame_index_value, bool)
        ):
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="video frame_index must be an integer when supplied",
            )
        text_value = getattr(prompt, "text", None)
        if text_value is not None and not isinstance(text_value, str):
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="video text must be a string",
            )
        text = text_value.strip() if isinstance(text_value, str) else None
        if text == "":
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="video text must not be blank",
            )
        positive = _coerce_boxes(
            getattr(prompt, "positive_boxes_xyxy", getattr(prompt, "positive_boxes", ())),
            "positive_boxes",
        )
        negative = _coerce_boxes(
            getattr(prompt, "negative_boxes_xyxy", getattr(prompt, "negative_boxes", ())),
            "negative_boxes",
        )
        points = _coerce_points(getattr(prompt, "points_xy_label", getattr(prompt, "points", ())))
        if text is None and not positive and not negative and not points:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="video prompt needs text, a box, or a point",
            )
        return _PromptValues(
            object_id=object_id_value,
            frame_index=frame_index_value,
            text=text,
            positive_boxes=positive,
            negative_boxes=negative,
            points=points,
        )

    @staticmethod
    def _validate_boxes(
        boxes: tuple[PixelBox, ...],
        geometry: ImageGeometry,
        *,
        field_name: str,
    ) -> None:
        """Reject non-finite, inverted, and out-of-frame boxes before model conversion."""
        for box in boxes:
            x0, y0, x1, y1 = box
            if not all(math.isfinite(value) for value in box):
                raise Sam3ApiError(
                    code=ErrorCode.INVALID_REQUEST,
                    message=f"{field_name} must contain finite coordinates",
                )
            if x0 < 0 or y0 < 0 or x1 > geometry.original_width or y1 > geometry.original_height:
                raise Sam3ApiError(
                    code=ErrorCode.INVALID_REQUEST,
                    message=f"{field_name} must lie inside the original frame bounds",
                )
            if x1 <= x0 or y1 <= y0:
                raise Sam3ApiError(
                    code=ErrorCode.INVALID_REQUEST,
                    message=f"{field_name} boxes must satisfy x1 > x0 and y1 > y0",
                )


def _coerce_boxes(value: object, field_name: str) -> tuple[PixelBox, ...]:
    """Normalize tuples or records exposing ``xyxy`` into model-side boxes."""
    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise Sam3ApiError(
            code=ErrorCode.INVALID_REQUEST,
            message=f"{field_name} must be a sequence",
        )
    boxes: list[PixelBox] = []
    for raw_box in value:
        coordinates = getattr(raw_box, "xyxy", raw_box)
        if not isinstance(coordinates, Sequence) or isinstance(coordinates, (str, bytes)):
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message=f"{field_name} values must be xyxy coordinate sequences",
            )
        if len(coordinates) != 4:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message=f"{field_name} values must contain four xyxy coordinates",
            )
        try:
            box = cast(PixelBox, tuple(float(item) for item in coordinates))
        except (TypeError, ValueError) as error:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message=f"{field_name} coordinates must be numeric",
            ) from error
        boxes.append(box)
    return tuple(boxes)


def _coerce_points(value: object) -> tuple[PixelPoint, ...]:
    """Normalize tuples or x/y/label records into original-frame point prompts."""
    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise Sam3ApiError(code=ErrorCode.INVALID_REQUEST, message="points must be a sequence")
    points: list[PixelPoint] = []
    for raw_point in value:
        if all(hasattr(raw_point, name) for name in ("x", "y", "label")):
            raw_values = (raw_point.x, raw_point.y, raw_point.label)
        else:
            raw_values = raw_point
        if not isinstance(raw_values, Sequence) or isinstance(raw_values, (str, bytes)):
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="points must contain x, y, label values",
            )
        if len(raw_values) != 3:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="points must contain exactly x, y, label",
            )
        try:
            x_coordinate = float(raw_values[0])
            y_coordinate = float(raw_values[1])
        except (TypeError, ValueError) as error:
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="point coordinates must be numeric",
            ) from error
        label = raw_values[2]
        if not isinstance(label, int) or isinstance(label, bool):
            raise Sam3ApiError(
                code=ErrorCode.INVALID_REQUEST,
                message="point labels must be integer 0 or 1",
            )
        points.append((x_coordinate, y_coordinate, label))
    return tuple(points)


def _mask_box(mask: np.ndarray) -> PixelBox:
    """Return exclusive xyxy bounds for a 2-D binary mask, or a zero box when empty."""
    if mask.ndim != 2:
        raise RuntimeError("tracked source mask must be two-dimensional")
    y_indices, x_indices = np.nonzero(mask)
    if x_indices.size == 0:
        return (0.0, 0.0, 0.0, 0.0)
    return (
        float(x_indices.min()),
        float(y_indices.min()),
        float(x_indices.max() + 1),
        float(y_indices.max() + 1),
    )
