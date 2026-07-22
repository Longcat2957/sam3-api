"""CPU contracts for the native model-side SAM 3 video predictor."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import torch
from torch import Tensor

from sam3_api.media.video import VideoFrame, VideoProbe
from sam3_api.model.image_predictor import ImageGroundingResult
from sam3_api.model.interactive import InteractiveMaskOutput
from sam3_api.model.tracker import (
    MemoryConditioningResult,
    TrackerFrameOutput,
    TrackerMemoryBank,
)
from sam3_api.model.video_model import NativeVideoTrackerModel, VideoFrameBackboneFeatures
from sam3_api.model.video_predictor import NativeVideoTrackerPredictor


@dataclass(frozen=True, slots=True)
class _ServicePrompt:
    """Mirror the application field names without importing application code."""

    object_id: int
    frame_index: int
    text: str | None = None
    positive_boxes_xyxy: tuple[tuple[float, float, float, float], ...] = ()
    negative_boxes_xyxy: tuple[tuple[float, float, float, float], ...] = ()
    points_xy_label: tuple[tuple[float, float, int], ...] = ()


class _FakeStaticSam:
    """Tiny static-SAM stand-in that exposes every predictor argument."""

    def __init__(self, *, object_score_logits: tuple[float, ...] = (2.0,)) -> None:
        """Store a per-call object-score sequence for present/absent tests."""
        self.calls: list[dict[str, object]] = []
        self._object_score_logits = object_score_logits

    def project_high_res_features(
        self,
        raw_features: tuple[Tensor, Tensor],
    ) -> tuple[Tensor, Tensor]:
        """Retain fake maps unchanged; production performs learned projection here."""
        return raw_features

    def forward(
        self,
        image_embeddings: Tensor,
        *,
        points: tuple[Tensor, Tensor] | None = None,
        boxes: Tensor | None = None,
        previous_mask_logits: Tensor | None = None,
        high_res_features: tuple[Tensor, Tensor],
        multimask_output: bool = False,
    ) -> InteractiveMaskOutput:
        """Return three candidates whose second candidate has the highest IoU."""
        self.calls.append(
            {
                "image_embeddings": image_embeddings,
                "points": points,
                "boxes": boxes,
                "previous_mask_logits": previous_mask_logits,
                "high_res_features": high_res_features,
                "multimask_output": multimask_output,
            }
        )
        call_index = min(len(self.calls) - 1, len(self._object_score_logits) - 1)
        masks = torch.tensor(
            [
                [
                    [[-2.0, -2.0, -2.0, -2.0]] * 4,
                    [[2.0, 2.0, 2.0, 2.0]] * 4,
                    [[-1.0, 1.0, -1.0, 1.0]] * 4,
                ]
            ]
        )
        return InteractiveMaskOutput(
            low_res_masks=masks,
            iou_predictions=torch.tensor([[0.1, 0.9, 0.2]]),
            mask_tokens=torch.tensor(
                [[[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0], [3.0, 3.0, 3.0, 3.0]]]
            ),
            object_score_logits=torch.tensor([[self._object_score_logits[call_index]]]),
        )


class _FakeTemporalCore:
    """Small temporal-core double that records bank partitioning and memory inputs."""

    def __init__(self) -> None:
        """Expose the production config field consumed by the predictor."""
        self.config = SimpleNamespace(image_size=8)
        self.condition_calls: list[dict[str, object]] = []
        self.memory_calls: list[dict[str, object]] = []

    def condition_current_features(
        self,
        *,
        frame_index: int,
        is_initial_conditioning_frame: bool,
        current_vision_features: Tensor,
        current_vision_positions: Tensor,
        feature_size: tuple[int, int],
        memory_bank: TrackerMemoryBank,
        num_frames: int,
        track_in_reverse: bool = False,
    ) -> MemoryConditioningResult:
        """Return a batch-first fake visual grid and retain temporal-call details."""
        self.condition_calls.append(
            {
                "frame_index": frame_index,
                "initial": is_initial_conditioning_frame,
                "bank": memory_bank,
                "reverse": track_in_reverse,
                "num_frames": num_frames,
            }
        )
        height, width = feature_size
        features = current_vision_features.permute(1, 2, 0).reshape(1, 4, height, width)
        return MemoryConditioningResult(
            features=features,
            source_frame_indices=(),
            object_pointer_token_count=0,
        )

    def build_frame_output(
        self,
        *,
        frame_index: int,
        current_vision_features: Tensor,
        feature_size: tuple[int, int],
        predicted_mask_logits: Tensor,
        sam_output_token: Tensor,
        object_score_logits: Tensor,
        is_mask_from_points: bool,
        iou_scores: Tensor | None = None,
    ) -> TrackerFrameOutput:
        """Capture selected candidate/token and return a memory-free typed record."""
        self.memory_calls.append(
            {
                "frame_index": frame_index,
                "predicted_mask_logits": predicted_mask_logits,
                "sam_output_token": sam_output_token,
                "is_mask_from_points": is_mask_from_points,
                "iou_scores": iou_scores,
            }
        )
        return TrackerFrameOutput(
            frame_index=frame_index,
            object_pointer=sam_output_token,
            object_score_logits=object_score_logits,
            mask_memory=None,
            effective_iou_score=iou_scores.mean() if iou_scores is not None else None,
        )


class _FakeModel:
    """NativeVideoTrackerModel-shaped double with no learned production graph."""

    def __init__(self, static_sam: _FakeStaticSam, temporal_core: _FakeTemporalCore) -> None:
        """Expose the three predictor-owned model values."""
        self.static_sam = static_sam
        self.temporal_core = temporal_core
        self.device = torch.device("cpu")
        self.detector = object()

    def eval(self) -> _FakeModel:
        """Match nn.Module.eval() for the predictor constructor."""
        return self


class _FakeFrameEncoder:
    """Provide tiny sequence-ready FPN maps without constructing native SAM 3."""

    def __init__(self) -> None:
        """Count shared-visual-pass requests."""
        self.calls = 0

    def __call__(self, _: object) -> VideoFrameBackboneFeatures:
        """Return one batch of 4-channel 2 x 2 fake tracker features."""
        self.calls += 1
        embeddings = torch.arange(16, dtype=torch.float32).reshape(1, 4, 2, 2)
        positions = torch.zeros_like(embeddings)
        raw_high_res = (
            torch.zeros((1, 4, 8, 8)),
            torch.zeros((1, 4, 4, 4)),
        )
        return VideoFrameBackboneFeatures(
            detector_backbone={
                "vision_features": embeddings,
                "vision_pos_enc": [positions],
                "backbone_fpn": [embeddings],
                "sam2_backbone_out": None,
            },
            image_embeddings=embeddings,
            image_positions=positions,
            raw_high_res_features=raw_high_res,
            feature_size=(2, 2),
        )


class _FakeConceptPredictor:
    """Capture detector-prior initialization without invoking a text backbone."""

    def __init__(self) -> None:
        """Keep received text/box inputs for assertions."""
        self.calls: list[dict[str, object]] = []

    def predict(
        self,
        state: object,
        *,
        text: str | None,
        positive_boxes: Tensor | None = None,
        negative_boxes: Tensor | None = None,
        confidence_threshold: float | None = None,
    ) -> ImageGroundingResult:
        """Return one source-space detector mask with a positive score."""
        self.calls.append(
            {
                "state": state,
                "text": text,
                "positive_boxes": positive_boxes,
                "negative_boxes": negative_boxes,
                "confidence_threshold": confidence_threshold,
            }
        )
        logits = torch.ones((1, 3, 4), dtype=torch.float32)
        return ImageGroundingResult(
            scores=torch.tensor([0.8]),
            boxes_xyxy=torch.tensor([[0.0, 0.0, 4.0, 3.0]]),
            mask_logits=logits,
            masks=logits > 0,
            raw_outputs={},
        )


def _probe() -> VideoProbe:
    """Build small valid metadata for three source frames."""
    return VideoProbe(
        duration_seconds=0.1,
        frame_count=3,
        width=4,
        height=3,
        frames_per_second=30.0,
        frame_count_is_estimate=False,
    )


def _frame(index: int) -> VideoFrame:
    """Build a small RGB frame whose source dimensions match ``_probe``."""
    return VideoFrame(
        index=index,
        timestamp_seconds=index / 30.0,
        pixels=np.zeros((3, 4, 3), dtype=np.uint8),
    )


def _predictor(
    *,
    object_score_logits: tuple[float, ...] = (2.0,),
    concept_predictor: _FakeConceptPredictor | None = None,
) -> tuple[NativeVideoTrackerPredictor, _FakeStaticSam, _FakeTemporalCore, _FakeFrameEncoder]:
    """Construct the predictor against small CPU-only model components."""
    static_sam = _FakeStaticSam(object_score_logits=object_score_logits)
    temporal_core = _FakeTemporalCore()
    encoder = _FakeFrameEncoder()
    model = _FakeModel(static_sam, temporal_core)
    predictor = NativeVideoTrackerPredictor(
        cast(NativeVideoTrackerModel, model),
        frame_encoder=cast(object, encoder),
        concept_predictor=concept_predictor,
    )
    return predictor, static_sam, temporal_core, encoder


def test_prompt_consumes_service_alias_fields_and_keeps_forward_reverse_banks_separate() -> None:
    """A service-shaped point prompt initializes both direction banks once."""
    predictor, static_sam, temporal_core, encoder = _predictor()
    state = predictor.create_session(_probe())

    prompted = predictor.prompt_frame(
        state,
        _frame(1),
        _ServicePrompt(object_id=17, frame_index=1, points_xy_label=((2.0, 1.0, 1),)),
    )

    assert prompted.object_id == 17
    assert prompted.mask.dtype == np.bool_
    assert prompted.mask.shape == (3, 4)
    assert prompted.box_xyxy == (0.0, 0.0, 4.0, 3.0)
    assert static_sam.calls[0]["points"] is not None
    assert static_sam.calls[0]["boxes"] is None
    assert temporal_core.memory_calls[0]["predicted_mask_logits"].shape == (1, 1, 8, 8)
    assert torch.equal(
        cast(Tensor, temporal_core.memory_calls[0]["sam_output_token"]),
        torch.full((1, 4), 2.0),
    )
    object_state = state.objects[17]
    assert set(object_state.forward_memory.conditioning_frames) == {1}
    assert set(object_state.backward_memory.conditioning_frames) == {1}

    # The propagation service intentionally calls the anchor once. It must not
    # encode it a second time or replace its conditioning memory.
    assert predictor.advance_frame(state, _frame(1), 17, direction="forward") == prompted
    assert len(temporal_core.memory_calls) == 1

    assert predictor.advance_frame(state, _frame(2), 17, direction="forward") is not None
    assert predictor.advance_frame(state, _frame(0), 17, direction="backward") is not None
    assert set(object_state.forward_memory.non_conditioning_frames) == {2}
    assert set(object_state.backward_memory.non_conditioning_frames) == {0}
    assert temporal_core.condition_calls[-2]["reverse"] is False
    assert temporal_core.condition_calls[-1]["reverse"] is True
    assert encoder.calls == 3


def test_text_and_detector_boxes_become_a_static_sam_prior_without_a_second_frame_encode() -> None:
    """Text/negative-box semantics reach detector grounding before static SAM."""
    concept = _FakeConceptPredictor()
    predictor, static_sam, _, encoder = _predictor(concept_predictor=concept)
    state = predictor.create_session(_probe())

    _ = predictor.prompt_frame(
        state,
        _frame(0),
        _ServicePrompt(
            object_id=3,
            frame_index=0,
            text="red mug",
            positive_boxes_xyxy=((0.0, 0.0, 4.0, 3.0),),
            negative_boxes_xyxy=((1.0, 1.0, 2.0, 2.0),),
        ),
    )

    assert encoder.calls == 1
    assert len(concept.calls) == 1
    assert concept.calls[0]["text"] == "red mug"
    assert cast(Tensor, concept.calls[0]["positive_boxes"]).shape == (1, 4)
    assert cast(Tensor, concept.calls[0]["negative_boxes"]).shape == (1, 4)
    # One positive box is legal as an additional static corner prompt, while
    # the detector prior preserves text and negative-box semantics.
    assert static_sam.calls[0]["boxes"] is not None
    assert cast(Tensor, static_sam.calls[0]["previous_mask_logits"]).shape == (1, 1, 8, 8)


def test_absent_propagation_result_still_commits_temporal_no_object_state() -> None:
    """A no-object score is omitted from output but retained for later tracking."""
    predictor, _, temporal_core, _ = _predictor(object_score_logits=(2.0, -2.0))
    state = predictor.create_session(_probe())
    _ = predictor.prompt_frame(
        state,
        _frame(0),
        _ServicePrompt(object_id=1, frame_index=0, points_xy_label=((1.0, 1.0, 1),)),
    )

    assert predictor.advance_frame(state, _frame(1), 1, direction="forward") is None
    assert 1 in state.objects[1].forward_memory.non_conditioning_frames
    assert len(temporal_core.memory_calls) == 2


def test_video_predictor_source_remains_free_of_upstream_runtime_and_fastapi() -> None:
    """The model-side video path stays independently testable and transport-free."""
    source = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "sam3_api"
        / "model"
        / "video_predictor.py"
    ).read_text()

    assert "from sam3." not in source
    assert "import sam3\n" not in source
    assert "from fastapi" not in source.lower()
    assert "import fastapi" not in source.lower()
