"""CPU contract tests for cached non-interactive SAM 3 image grounding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import pytest
import torch
from PIL import Image
from torch import Tensor, nn

from sam3_api.media.images import ImageGeometry, PreparedImage
from sam3_api.model.core.geometry import Prompt, SequenceGeometryEncoder
from sam3_api.model.core.model_misc import DotProductScoring, TransformerWrapper
from sam3_api.model.core.segmentation import SegmentationHead
from sam3_api.model.image import Sam3Image
from sam3_api.model.image_predictor import Sam3ImagePredictor
from sam3_api.model.vl_backbone import SAM3VLBackbone


class _FakeBackbone(nn.Module):
    """Minimal cached visual/text backbone exposing the production output keys."""

    def __init__(self) -> None:
        """Initialize a parameter so the parent model has a discoverable device."""
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.image_calls = 0
        self.text_calls: list[list[str]] = []
        self.inference_mode_calls: list[bool] = []

    def forward_image(self, image: Tensor) -> dict[str, object]:
        """Emit one 2×2 FPN level for each incoming image."""
        self.image_calls += 1
        self.inference_mode_calls.append(torch.is_inference_mode_enabled())
        batch_size = image.shape[0]
        feature = torch.ones((batch_size, 4, 2, 2), device=image.device) + self.anchor
        return {
            "vision_features": feature,
            "vision_pos_enc": [torch.zeros_like(feature)],
            "backbone_fpn": [feature],
            "sam2_backbone_out": None,
        }

    def forward_text(
        self, captions: list[str], device: torch.device | str | None = None
    ) -> dict[str, object]:
        """Return two valid text tokens for every supplied caption."""
        self.text_calls.append(captions)
        target_device = self.anchor.device if device is None else torch.device(device)
        batch_size = len(captions)
        return {
            "language_features": torch.ones((2, batch_size, 4), device=target_device),
            "language_mask": torch.zeros((batch_size, 2), dtype=torch.bool, device=target_device),
            "language_embeds": torch.ones((2, batch_size, 4), device=target_device),
        }


class _FakeGeometryEncoder(nn.Module):
    """Record prompt boxes while returning one geometry token."""

    def __init__(self) -> None:
        """Create a small parameter and an inspection hook for the test."""
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.last_prompt: Prompt | None = None

    def forward(
        self,
        geo_prompt: Prompt,
        img_feats: list[Tensor],
        img_sizes: list[tuple[int, int]],
        img_pos_embeds: list[Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return ``[tokens, batch, channels]`` geometry features."""
        del img_sizes, img_pos_embeds
        self.last_prompt = geo_prompt
        batch_size = img_feats[-1].shape[1]
        features = torch.ones((1, batch_size, 4), device=img_feats[-1].device) + self.anchor
        return features, torch.zeros((batch_size, 1), dtype=torch.bool, device=features.device)


class _FakeFusionEncoder(nn.Module):
    """Pass through one flattened visual level in the fusion encoder format."""

    def forward(
        self,
        src: list[Tensor],
        prompt: Tensor,
        src_key_padding_mask: list[Tensor | None] | None = None,
        src_pos: list[Tensor] | None = None,
        prompt_key_padding_mask: Tensor | None = None,
        prompt_pos: Tensor | None = None,
        feat_sizes: list[tuple[int, int]] | None = None,
    ) -> dict[str, Tensor | None]:
        """Return the mapping normally emitted by ``TransformerEncoderFusion``."""
        del prompt_key_padding_mask, prompt_pos
        if src_pos is None or feat_sizes is None:
            raise AssertionError("test fusion encoder expects positions and feature sizes")
        batch_size = src[0].shape[1]
        return {
            "memory": src[0],
            "padding_mask": None,
            "pos_embed": src_pos[0],
            "memory_text": prompt,
            "level_start_index": torch.zeros((1,), dtype=torch.long, device=src[0].device),
            "spatial_shapes": torch.tensor(feat_sizes, dtype=torch.long, device=src[0].device),
            "valid_ratios": torch.ones((batch_size, 1, 2), device=src[0].device),
        }


class _FakeDecoder(nn.Module):
    """Return deterministic two-query detector states, boxes, and presence scores."""

    def __init__(self) -> None:
        """Create the checkpoint-facing query and box-head names used by Sam3Image."""
        super().__init__()
        self.query_embed = nn.Embedding(2, 4)
        self.bbox_embed = nn.Linear(4, 4)
        self.instance_bbox_embed: nn.Module | None = None
        self.num_queries = 2
        self.num_o2m_queries = 0
        self.dac = False
        with torch.no_grad():
            self.bbox_embed.weight.zero_()
            self.bbox_embed.bias.zero_()

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        **_: object,
    ) -> tuple[Tensor, Tensor, Tensor, None]:
        """Emit layer/query/batch tensors matching the real decoder layout."""
        batch_size = tgt.shape[1]
        device = memory.device
        hidden_states = torch.zeros((1, 2, batch_size, 4), device=device)
        boxes = (
            torch.tensor(
                [[0.5, 0.5, 0.5, 0.5], [0.25, 0.25, 0.25, 0.25]],
                dtype=torch.float32,
                device=device,
            )
            .view(1, 2, 1, 4)
            .repeat(1, 1, batch_size, 1)
        )
        presence_logits = torch.full((1, 1, batch_size), 10.0, device=device)
        return hidden_states, boxes, presence_logits, None


class _FakeTransformer(nn.Module):
    """Small detector transformer holder with native ``encoder``/``decoder`` names."""

    def __init__(self) -> None:
        """Install fake encoder/decoder and the d_model property expected by Sam3Image."""
        super().__init__()
        self.encoder = _FakeFusionEncoder()
        self.decoder = _FakeDecoder()
        self.d_model = 4


class _FakeScorer(nn.Module):
    """Make the first query pass the threshold and the second one fail it."""

    def __init__(self) -> None:
        """Create a state-bearing anchor to exercise checkpoint key registration."""
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def forward(self, hidden_states: Tensor, prompt: Tensor, prompt_mask: Tensor) -> Tensor:
        """Return ``[layer, batch, query, 1]`` detector confidence logits."""
        del prompt, prompt_mask
        scores = torch.full(
            (*hidden_states.shape[:3], 1),
            -10.0,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        scores[:, :, 0, :] = 10.0 + self.anchor
        return scores


class _FakeSegmentationHead(nn.Module):
    """Emit a confident first-query 2×2 mask and a rejected second-query mask."""

    instance_keys = ["pred_masks"]

    def __init__(self) -> None:
        """Create a state-bearing anchor under the native segmentation module name."""
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.last_image_ids: Tensor | None = None

    def forward(
        self,
        backbone_feats: list[Tensor],
        obj_queries: Tensor,
        image_ids: Tensor,
        encoder_hidden_states: Tensor | None = None,
        **_: object,
    ) -> dict[str, Tensor]:
        """Produce final mask logits in the expected batch/query layout."""
        del backbone_feats, encoder_hidden_states
        self.last_image_ids = image_ids
        batch_size, query_count = obj_queries.shape[1:3]
        masks = torch.full(
            (batch_size, query_count, 2, 2),
            -10.0,
            dtype=obj_queries.dtype,
            device=obj_queries.device,
        )
        masks[:, 0] = 10.0 + self.anchor
        return {"pred_masks": masks}


@dataclass(slots=True)
class _FakeParts:
    """Expose fake components whose recorded state is asserted by tests."""

    backbone: _FakeBackbone
    geometry: _FakeGeometryEncoder
    segmentation: _FakeSegmentationHead


def _make_model() -> tuple[Sam3Image, _FakeParts]:
    """Build a small checkpoint-shaped Sam3Image without a full ViT/decoder."""
    backbone = _FakeBackbone()
    geometry = _FakeGeometryEncoder()
    transformer = _FakeTransformer()
    scorer = _FakeScorer()
    segmentation = _FakeSegmentationHead()
    model = Sam3Image(
        backbone=cast(SAM3VLBackbone, backbone),
        transformer=cast(TransformerWrapper, transformer),
        input_geometry_encoder=cast(SequenceGeometryEncoder, geometry),
        segmentation_head=cast(SegmentationHead, segmentation),
        dot_prod_scoring=cast(DotProductScoring, scorer),
        use_instance_query=False,
    ).eval()
    return model, _FakeParts(backbone=backbone, geometry=geometry, segmentation=segmentation)


def _prepared_image() -> PreparedImage:
    """Return a tiny already-normalized image with non-square original geometry."""
    image = Image.new("RGB", (8, 4))
    return PreparedImage(
        image=image,
        tensor=torch.zeros((1, 3, 2, 2), dtype=torch.float32),
        geometry=ImageGeometry(original_width=8, original_height=4, model_size=2),
    )


def test_cached_predictor_reuses_visual_embedding_and_restores_original_coordinates() -> None:
    """Visual cache, prompt labels, score filtering, boxes, and mask resize share one contract."""
    model, parts = _make_model()
    predictor = Sam3ImagePredictor(model, device="cpu", confidence_threshold=0.5)
    state = predictor.set_prepared_image(_prepared_image())

    result = predictor.predict(
        state,
        text="red object",
        positive_boxes=[[0.5, 0.5, 0.2, 0.2]],
        negative_boxes=[[0.25, 0.25, 0.1, 0.1]],
    )

    assert parts.backbone.image_calls == 1
    assert parts.backbone.inference_mode_calls == [True]
    assert parts.backbone.text_calls == [["red object"]]
    assert "language_features" not in state.backbone_out
    assert state.prepared.geometry.original_width == 8
    assert result.scores.shape == (1,)
    assert torch.allclose(result.boxes_xyxy, torch.tensor([[2.0, 1.0, 6.0, 3.0]]))
    assert result.mask_logits.shape == (1, 4, 8)
    assert result.masks.shape == (1, 4, 8)
    assert bool(result.masks.all())
    prompt = parts.geometry.last_prompt
    assert prompt is not None
    assert prompt.box_embeddings is not None
    assert prompt.box_labels is not None
    assert prompt.box_mask is not None
    assert torch.equal(
        prompt.box_embeddings[:, 0],
        torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.25, 0.25, 0.1, 0.1]]),
    )
    assert torch.equal(prompt.box_labels[:, 0], torch.tensor([1, 0]))
    assert torch.equal(prompt.box_mask, torch.zeros((1, 2), dtype=torch.bool))


def test_image_module_has_native_checkpoint_roots_and_forward_grounding_outputs() -> None:
    """The high-level shell retains state-dict roots and detector/mask output names."""
    model, _ = _make_model()
    predictor = Sam3ImagePredictor(model, device="cpu")
    state = predictor.set_prepared_image(_prepared_image())
    result = predictor.predict(state, text="target")
    keys = set(model.state_dict())

    assert any(key.startswith("backbone.") for key in keys)
    assert any(key.startswith("geometry_encoder.") for key in keys)
    assert any(key.startswith("transformer.") for key in keys)
    assert any(key.startswith("segmentation_head.") for key in keys)
    assert any(key.startswith("dot_prod_scoring.") for key in keys)
    assert {"pred_logits", "pred_boxes", "pred_masks", "presence_logit_dec"} <= set(
        result.raw_outputs
    )


def test_predictor_validates_normalized_box_contract_and_geometry_only_fallback() -> None:
    """Bad public box coordinates fail clearly, while box-only grounding uses native visual text."""
    model, parts = _make_model()
    predictor = Sam3ImagePredictor(model, device="cpu")
    state = predictor.set_prepared_image(_prepared_image())

    with pytest.raises(ValueError, match="centers"):
        predictor.predict(state, text="target", positive_boxes=[[1.1, 0.5, 0.1, 0.1]])
    with pytest.raises(ValueError, match="text or at least"):
        predictor.predict(state, text=None)

    result = predictor.predict(state, text=None, positive_boxes=[[0.5, 0.5, 0.2, 0.2]])

    assert parts.backbone.text_calls[-1] == ["visual"]
    assert result.boxes_xyxy.shape == (1, 4)


def test_grounding_maps_compacted_visual_cache_ids_for_the_segmentation_head() -> None:
    """Detector and mask head select the same FPN row when a cache has an ID map."""
    model, parts = _make_model()
    predictor = Sam3ImagePredictor(model, device="cpu")
    state = predictor.set_prepared_image(_prepared_image())
    feature = state.backbone_out["backbone_fpn"][0]
    position = state.backbone_out["vision_pos_enc"][0]
    assert isinstance(feature, Tensor)
    state.backbone_out["backbone_fpn"] = [torch.cat((feature, feature), dim=0)]
    state.backbone_out["vision_pos_enc"] = [torch.cat((position, position), dim=0)]
    state.backbone_out["id_mapping"] = torch.tensor([1], dtype=torch.long)

    predictor.predict(state, text="target")

    assert parts.segmentation.last_image_ids is not None
    assert torch.equal(parts.segmentation.last_image_ids, torch.tensor([1]))
