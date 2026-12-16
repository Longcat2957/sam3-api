# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from facebookresearch/sam3 at commit
# 46957e47805eaa273f4aa7bbbd25a88bca9108ce, sam3/model/sam3_image_processor.py.
# Adapted code remains subject to the SAM License distributed with this service.

"""Cached, non-interactive SAM 3 image grounding predictor.

The predictor deliberately owns no HTTP/session policy.  It caches only an
image's visual backbone tensors, runs text and box prompts against that cache,
and maps model-space results back to the original image coordinates.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from sam3_api.media.images import ImageGeometry, PreparedImage, prepare_image

from .core.data import FindStage, NestedTensor
from .core.geometry import Prompt
from .image import GroundingOutput, ImageBackboneOutput, Sam3Image
from .vl_backbone import SAM3VLBackboneTri

type BoxInput = Tensor | Sequence[Sequence[float]]
type ImageInput = Image.Image | np.ndarray | Tensor


@dataclass(slots=True)
class CachedImageState:
    """Visual embedding cache for exactly one preprocessed source image.

    ``backbone_out`` intentionally contains no language tensors.  Each prompt
    request creates a shallow copy and inserts fresh text features, so callers
    can safely reuse one cache with different text/box combinations in serial
    without recomputing the expensive visual backbone.
    """

    prepared: PreparedImage
    backbone_out: ImageBackboneOutput
    device: torch.device

    @property
    def geometry(self) -> ImageGeometry:
        """Expose the original-coordinate transform alongside cached visual tensors."""
        return self.prepared.geometry


@dataclass(frozen=True, slots=True)
class ImageGroundingResult:
    """Filtered grounding result in the source image's coordinate system."""

    scores: Tensor
    boxes_xyxy: Tensor
    mask_logits: Tensor
    masks: Tensor
    raw_outputs: GroundingOutput


class Sam3ImagePredictor:
    """Run prompt grounding over a cached image embedding.

    The predictor boundary is the sole owner of inference mode and CUDA BF16
    autocast.  Core modules therefore remain ordinary PyTorch modules, while
    CLI/API callers receive safe cached-state and original-coordinate results.
    """

    def __init__(
        self,
        model: Sam3Image,
        *,
        device: torch.device | str | None = None,
        confidence_threshold: float = 0.5,
        use_bfloat16_autocast: bool = True,
    ) -> None:
        """Store an eval-mode model and its bounded inference execution policy."""
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0, 1]")
        self.model = model.eval()
        self.device = model.device if device is None else torch.device(device)
        self.confidence_threshold = confidence_threshold
        self.use_bfloat16_autocast = use_bfloat16_autocast

    @contextmanager
    def _inference_context(self) -> Iterator[None]:
        """Apply the required no-grad/BF16 execution policy at the public boundary."""
        with torch.inference_mode():
            if self.device.type == "cuda" and self.use_bfloat16_autocast:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    yield
            else:
                yield

    def set_image(self, image: ImageInput) -> CachedImageState:
        """Preprocess one image with :mod:`sam3_api.media.images` and cache its FPN."""
        return self.set_prepared_image(prepare_image(image))

    def set_prepared_image(self, prepared: PreparedImage) -> CachedImageState:
        """Cache the visual embedding for a caller-prepared source image.

        ``PreparedImage`` carries both the normalized ``[1, 3, S, S]`` tensor
        used by SAM 3 and the original geometry required to restore masks and
        boxes.  The typed cache retains it for request metadata, while only its
        FPN tensors participate in later grounding calls.
        """
        tensor = prepared.tensor
        if tensor.ndim != 4 or tensor.shape[:2] != (1, 3):
            raise ValueError("prepared image tensor must have shape [1, 3, height, width]")
        image_tensor = tensor.to(device=self.device, dtype=torch.float32)
        with self._inference_context():
            backbone = self.model.backbone
            raw_backbone_output = (
                backbone.forward_prompt(image_tensor)
                if isinstance(backbone, SAM3VLBackboneTri)
                else backbone.forward_image(image_tensor)
            )
        return CachedImageState(
            prepared=prepared,
            backbone_out=self._coerce_visual_backbone_output(raw_backbone_output),
            device=self.device,
        )

    def predict(
        self,
        state: CachedImageState,
        *,
        text: str | None,
        positive_boxes: BoxInput | None = None,
        negative_boxes: BoxInput | None = None,
        confidence_threshold: float | None = None,
    ) -> ImageGroundingResult:
        """Ground text and normalized positive/negative ``cxcywh`` boxes.

        Box prompts must already be normalized to ``[0, 1]`` in native SAM 3
        ``(center_x, center_y, width, height)`` order.  Output boxes are
        original-image pixel ``xyxy`` coordinates, and masks are resized to
        ``geometry.original_height × geometry.original_width``.
        """
        if state.device != self.device:
            raise ValueError("cached image state belongs to a different model device")
        threshold = (
            self.confidence_threshold if confidence_threshold is None else confidence_threshold
        )
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0, 1]")
        positive = self._coerce_normalized_boxes(positive_boxes, "positive_boxes")
        negative = self._coerce_normalized_boxes(negative_boxes, "negative_boxes")
        caption = self._resolve_caption(text, positive, negative)
        geometric_prompt = self._build_geometric_prompt(positive, negative)
        query_backbone = state.backbone_out.copy()

        with self._inference_context():
            text_output = self.model.backbone.forward_text([caption], device=self.device)
            query_backbone = self._with_text_output(query_backbone, text_output)
            find_input = FindStage(
                img_ids=torch.tensor([0], dtype=torch.long, device=self.device),
                text_ids=torch.tensor([0], dtype=torch.long, device=self.device),
                input_boxes=None,
                input_boxes_mask=None,
                input_boxes_label=None,
                input_points=None,
                input_points_mask=None,
            )
            raw_outputs = self.model.forward_grounding(
                backbone_out=query_backbone,
                find_input=find_input,
                find_target=None,
                geometric_prompt=geometric_prompt,
            )
            return self._postprocess(raw_outputs, state.geometry, threshold)

    def _coerce_normalized_boxes(self, boxes: BoxInput | None, name: str) -> Tensor:
        """Validate and move one ``[N, 4]`` native normalized box tensor."""
        if boxes is None:
            return torch.empty((0, 4), dtype=torch.float32, device=self.device)
        if isinstance(boxes, Tensor):
            tensor = boxes.detach().to(device=self.device, dtype=torch.float32)
        else:
            tensor = torch.tensor(boxes, dtype=torch.float32, device=self.device)
        if tensor.ndim == 1 and tensor.shape == (4,):
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != 2 or tensor.shape[1] != 4:
            raise ValueError(f"{name} must have shape [N, 4] in normalized cxcywh order")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name} must contain only finite values")
        if tensor.numel() == 0:
            return tensor.reshape(0, 4)
        center = tensor[:, :2]
        size = tensor[:, 2:]
        if bool((center < 0).any()) or bool((center > 1).any()):
            raise ValueError(f"{name} centers must be normalized to [0, 1]")
        if bool((size <= 0).any()) or bool((size > 1).any()):
            raise ValueError(f"{name} widths and heights must be in (0, 1]")
        return tensor.contiguous()

    @staticmethod
    def _resolve_caption(text: str | None, positive: Tensor, negative: Tensor) -> str:
        """Use native ``visual`` fallback only for geometry-only grounding."""
        if text is not None:
            if not text.strip():
                raise ValueError("text prompt must not be empty")
            return text
        if positive.numel() == 0 and negative.numel() == 0:
            raise ValueError("text or at least one positive/negative box prompt is required")
        return "visual"

    def _build_geometric_prompt(self, positive: Tensor, negative: Tensor) -> Prompt:
        """Build the sequence-first prompt layout consumed by the geometry encoder."""
        boxes = torch.cat((positive, negative), dim=0)
        labels = torch.cat(
            (
                torch.ones(len(positive), dtype=torch.long, device=self.device),
                torch.zeros(len(negative), dtype=torch.long, device=self.device),
            )
        )
        return Prompt(
            box_embeddings=boxes.unsqueeze(1),
            box_mask=torch.zeros((1, len(boxes)), dtype=torch.bool, device=self.device),
            box_labels=labels.unsqueeze(1),
        )

    @staticmethod
    def _coerce_visual_backbone_output(raw: Mapping[str, object]) -> ImageBackboneOutput:
        """Validate only the cached image tensors needed by detector inference."""
        vision_features = raw.get("vision_features")
        vision_pos_enc = raw.get("vision_pos_enc")
        backbone_fpn = raw.get("backbone_fpn")
        if not isinstance(vision_features, Tensor):
            raise TypeError("vision backbone output is missing tensor vision_features")
        if not isinstance(vision_pos_enc, list) or not all(
            isinstance(position, Tensor) for position in vision_pos_enc
        ):
            raise TypeError("vision backbone output is missing tensor vision_pos_enc levels")
        if not isinstance(backbone_fpn, list) or not all(
            isinstance(feature, (Tensor, NestedTensor)) for feature in backbone_fpn
        ):
            raise TypeError("vision backbone output is missing tensor backbone_fpn levels")
        return {
            "vision_features": vision_features,
            "vision_pos_enc": cast(list[Tensor], vision_pos_enc),
            "backbone_fpn": cast(list[Tensor | NestedTensor], backbone_fpn),
            "sam2_backbone_out": raw.get("sam2_backbone_out"),
        }

    @staticmethod
    def _with_text_output(
        backbone_out: ImageBackboneOutput,
        raw_text_output: Mapping[str, object],
    ) -> ImageBackboneOutput:
        """Return a per-query backbone mapping with validated text tensors added."""
        language_features = raw_text_output.get("language_features")
        language_mask = raw_text_output.get("language_mask")
        language_embeds = raw_text_output.get("language_embeds")
        if not isinstance(language_features, Tensor) or not isinstance(language_mask, Tensor):
            raise TypeError("text backbone output is missing language features or mask")
        if language_embeds is not None and not isinstance(language_embeds, Tensor):
            raise TypeError("text backbone language_embeds must be a tensor when present")
        output = backbone_out.copy()
        output["language_features"] = language_features
        output["language_mask"] = language_mask
        if isinstance(language_embeds, Tensor):
            output["language_embeds"] = language_embeds
        return output

    @staticmethod
    def _output_tensor(raw_outputs: GroundingOutput, name: str) -> Tensor:
        """Read a required tensor from a model output with a precise error message."""
        value = raw_outputs.get(name)
        if not isinstance(value, Tensor):
            raise RuntimeError(f"SAM 3 grounding output is missing tensor {name!r}")
        return value

    def _postprocess(
        self,
        raw_outputs: GroundingOutput,
        geometry: ImageGeometry,
        confidence_threshold: float,
    ) -> ImageGroundingResult:
        """Apply native score filtering and restore mask/box coordinates."""
        logits = self._output_tensor(raw_outputs, "pred_logits")
        boxes = self._output_tensor(raw_outputs, "pred_boxes")
        mask_logits = self._output_tensor(raw_outputs, "pred_masks")
        if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[-1] != 1:
            raise RuntimeError(
                "pred_logits must have shape [1, queries, 1] for cached single-image inference"
            )
        if boxes.shape != (1, logits.shape[1], 4):
            raise RuntimeError("pred_boxes must align with pred_logits as [1, queries, 4]")
        if mask_logits.ndim != 4 or mask_logits.shape[:2] != logits.shape[:2]:
            raise RuntimeError(
                "pred_masks must align with pred_logits as [1, queries, height, width]"
            )

        scores = logits.sigmoid()
        presence = raw_outputs.get("presence_logit_dec")
        if isinstance(presence, Tensor):
            if presence.shape != (1, 1):
                raise RuntimeError("presence_logit_dec must have shape [1, 1]")
            scores = scores * presence.sigmoid().unsqueeze(1)
        else:
            segmentation_presence = raw_outputs.get("presence_logit")
            if isinstance(segmentation_presence, Tensor):
                if segmentation_presence.shape != (1,):
                    raise RuntimeError("presence_logit must have shape [1]")
                scores = scores * segmentation_presence.sigmoid().view(1, 1, 1)
        flattened_scores = scores.squeeze(0).squeeze(-1)
        keep = flattened_scores > confidence_threshold
        selected_scores = flattened_scores[keep]
        selected_boxes = boxes[0, keep]
        selected_mask_logits = mask_logits[0, keep]
        boxes_xyxy = geometry.normalized_cxcywh_to_xyxy_pixels(selected_boxes)
        if selected_mask_logits.shape[0] == 0:
            restored_logits = selected_mask_logits.new_empty(
                (0, geometry.original_height, geometry.original_width)
            )
        else:
            restored_logits = geometry.restore_mask_logits(selected_mask_logits)
        return ImageGroundingResult(
            scores=selected_scores,
            boxes_xyxy=boxes_xyxy,
            mask_logits=restored_logits,
            masks=restored_logits.sigmoid() > 0.5,
            raw_outputs=raw_outputs,
        )
