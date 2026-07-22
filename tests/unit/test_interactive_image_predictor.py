"""CPU integration tests for cached native static image interaction."""

from __future__ import annotations

from typing import cast

import pytest
import torch
from PIL import Image
from torch import Tensor, nn

from sam3_api.media.images import ImageGeometry, PreparedImage
from sam3_api.model.image import Sam3Image
from sam3_api.model.interactive import (
    HighResolutionFeatures,
    InteractiveMaskOutput,
    PointPrompts,
    StaticInteractiveImageSAM,
    StaticInteractiveSAM,
    StaticInteractiveSAMConfig,
    build_static_interactive_sam,
)
from sam3_api.model.interactive_image_predictor import Sam3InteractiveImagePredictor


class _RecordingStaticInteractiveHead(StaticInteractiveImageSAM):
    """Small static head that records adapter inputs while using real SAM blocks."""

    def __init__(self) -> None:
        """Use a two-by-two image embedding so CPU forwarding remains inexpensive."""
        super().__init__(
            config=StaticInteractiveSAMConfig(
                image_embedding_size=(2, 2),
                input_image_size=(28, 28),
            )
        )
        self.last_image_embeddings: Tensor | None = None
        self.last_points: PointPrompts | None = None
        self.last_boxes: Tensor | None = None
        self.last_previous_mask_logits: Tensor | None = None

    def forward(
        self,
        image_embeddings: Tensor,
        *,
        points: PointPrompts | None = None,
        boxes: Tensor | None = None,
        previous_mask_logits: Tensor | None = None,
        high_res_features: HighResolutionFeatures,
        multimask_output: bool = False,
    ) -> InteractiveMaskOutput:
        """Record native-space prompts before executing the real static decoder."""
        self.last_image_embeddings = image_embeddings
        self.last_points = points
        self.last_boxes = boxes
        self.last_previous_mask_logits = previous_mask_logits
        return super().forward(
            image_embeddings,
            points=points,
            boxes=boxes,
            previous_mask_logits=previous_mask_logits,
            high_res_features=high_res_features,
            multimask_output=multimask_output,
        )


class _InteractiveBackbone(nn.Module):
    """Emit detector and independent SAM2 FPN branches with native relative scales."""

    def __init__(self) -> None:
        """Create a device anchor and call counter for cache assertions."""
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.image_calls = 0

    def forward_image(self, image: Tensor) -> dict[str, object]:
        """Return [8, 4, 2] SAM2 maps for a two-by-two final embedding grid."""
        self.image_calls += 1
        batch_size = image.shape[0]
        device = image.device
        feature_s0 = torch.ones((batch_size, 256, 8, 8), device=device) + self.anchor
        feature_s1 = torch.ones((batch_size, 256, 4, 4), device=device) + self.anchor
        image_embedding = torch.zeros((batch_size, 256, 2, 2), device=device) + self.anchor
        sam2 = {
            "vision_features": image_embedding,
            "vision_pos_enc": [
                torch.zeros_like(feature_s0),
                torch.zeros_like(feature_s1),
                torch.zeros_like(image_embedding),
            ],
            "backbone_fpn": [feature_s0, feature_s1, image_embedding],
        }
        return {
            "vision_features": image_embedding,
            "vision_pos_enc": sam2["vision_pos_enc"],
            "backbone_fpn": sam2["backbone_fpn"],
            "sam2_backbone_out": sam2,
        }


class _InteractiveModel(nn.Module):
    """Minimal image-model facade needed by both native cache predictors."""

    def __init__(self, head: _RecordingStaticInteractiveHead | None) -> None:
        """Register backbone/head so device and eval behavior match Sam3Image."""
        super().__init__()
        self.backbone = _InteractiveBackbone()
        self.interactive_sam: StaticInteractiveImageSAM | None = head

    @property
    def device(self) -> torch.device:
        """Expose the device convention used by Sam3ImagePredictor."""
        return next(self.parameters()).device


def _prepared_image() -> PreparedImage:
    """Create a source image whose 28-pixel model geometry is easy to inspect."""
    return PreparedImage(
        image=Image.new("RGB", (14, 7), color="black"),
        tensor=torch.zeros((1, 3, 28, 28), dtype=torch.float32),
        geometry=ImageGeometry(original_width=14, original_height=7, model_size=28),
    )


def test_cached_interactive_predictor_projects_sam2_branch_and_restores_candidates() -> None:
    """One backbone pass supplies cacheable no-memory and projected static-SAM features."""
    torch.manual_seed(5)
    head = _RecordingStaticInteractiveHead().eval()
    with torch.no_grad():
        head.no_mem_embed.fill_(0.5)
    model = _InteractiveModel(head).eval()
    predictor = Sam3InteractiveImagePredictor(
        cast(Sam3Image, model),
        device="cpu",
        use_bfloat16_autocast=False,
    )

    state = predictor.set_prepared_image(_prepared_image())
    result = predictor.predict(
        state,
        point_coords=[[7.0, 3.5]],
        point_labels=[1],
        boxes_xyxy=[1.0, 1.0, 10.0, 6.0],
        previous_mask_logits=torch.zeros((7, 14)),
        multimask_output=True,
    )

    assert model.backbone.image_calls == 1
    assert state.image_embeddings.shape == (1, 256, 2, 2)
    assert torch.equal(state.image_embeddings, torch.full_like(state.image_embeddings, 0.5))
    assert state.high_res_features[0].shape == (1, 32, 8, 8)
    assert state.high_res_features[1].shape == (1, 64, 4, 4)
    assert head.last_boxes is None
    assert head.last_image_embeddings is not None
    assert head.last_points is not None
    assert head.last_previous_mask_logits is not None
    point_coordinates, point_labels = head.last_points
    assert torch.equal(
        point_coordinates,
        torch.tensor([[[2.0, 4.0], [20.0, 24.0], [14.0, 14.0]]]),
    )
    assert torch.equal(point_labels, torch.tensor([[2, 3, 1]]))
    assert head.last_previous_mask_logits.shape == (1, 1, 7, 14)
    assert result.low_res_mask_logits.shape == (1, 3, 8, 8)
    assert result.mask_logits.shape == (1, 3, 7, 14)
    assert result.masks.shape == (1, 3, 7, 14)
    assert result.masks.dtype is torch.bool
    assert result.iou_predictions.shape == (1, 3)
    assert result.best_returned_candidate_indices.shape == (1,)
    assert float(result.low_res_mask_logits.abs().max()) <= 32.0


def test_cached_interactive_predictor_returns_one_candidate_when_requested() -> None:
    """Single-mask mode preserves only one candidate even with dynamic fallback enabled."""
    head = _RecordingStaticInteractiveHead().eval()
    model = _InteractiveModel(head).eval()
    predictor = Sam3InteractiveImagePredictor(
        cast(Sam3Image, model),
        device="cpu",
        use_bfloat16_autocast=False,
    )
    state = predictor.set_prepared_image(_prepared_image())

    result = predictor.predict(
        state,
        point_coords=[[3.0, 2.0]],
        point_labels=[1],
        multimask_output=False,
    )

    assert result.low_res_mask_logits.shape == (1, 1, 8, 8)
    assert result.mask_logits.shape == (1, 1, 7, 14)
    assert result.iou_predictions.shape == (1, 1)
    assert result.best_returned_candidate_indices.tolist() == [0]


def test_cached_interactive_predictor_can_reuse_video_static_head_and_temporal_embedding() -> None:
    """The combined profile shares one video detector/head instead of loading an image clone."""
    torch.manual_seed(17)
    video_head: StaticInteractiveSAM = build_static_interactive_sam(
        image_embedding_size=(2, 2),
        input_image_size=(28, 28),
    ).eval()
    temporal_no_memory = nn.Parameter(torch.full((1, 1, 256), 0.25))
    model = _InteractiveModel(None).eval()
    predictor = Sam3InteractiveImagePredictor(
        cast(Sam3Image, model),
        static_sam=video_head,
        no_memory_embedding=temporal_no_memory,
        device="cpu",
        use_bfloat16_autocast=False,
    )

    state = predictor.set_prepared_image(_prepared_image())
    result = predictor.predict(
        state,
        point_coords=[[3.0, 2.0]],
        point_labels=[1],
        multimask_output=False,
    )

    assert torch.equal(state.image_embeddings, torch.full_like(state.image_embeddings, 0.25))
    assert result.masks.shape == (1, 1, 7, 14)


def test_cached_interactive_predictor_rejects_missing_or_invalid_public_prompts() -> None:
    """Original-pixel prompt validation occurs before the static SAM decoder runs."""
    head = _RecordingStaticInteractiveHead().eval()
    model = _InteractiveModel(head).eval()
    predictor = Sam3InteractiveImagePredictor(
        cast(Sam3Image, model),
        device="cpu",
        use_bfloat16_autocast=False,
    )
    state = predictor.set_prepared_image(_prepared_image())

    with pytest.raises(ValueError, match="at least one"):
        predictor.predict(state)
    with pytest.raises(ValueError, match="point_labels"):
        predictor.predict(state, point_coords=[[1.0, 1.0]])
    with pytest.raises(ValueError, match="original image bounds"):
        predictor.predict(
            state,
            point_coords=[[15.0, 1.0]],
            point_labels=[1],
        )
