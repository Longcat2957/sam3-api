# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from facebookresearch/sam3 at commit
# 46957e47805eaa273f4aa7bbbd25a88bca9108ce, sam3/model/sam1_task_predictor.py.
# Adapted code remains subject to the SAM License distributed with this service.

"""Cached native image interactivity over the local static SAM head.

This module is intentionally narrower than the upstream SAM3 tracker wrapper.
It caches one image's independent SAM2 FPN branch, projects its high-resolution
maps once, and then runs point, xyxy box, or prior-mask refinements without
rerunning the vision backbone. It owns no HTTP/session policy.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
from torch import Tensor

from sam3_api.media.images import ImageGeometry, PreparedImage, prepare_image

from .image import Sam3Image
from .image_predictor import CachedImageState, ImageInput, Sam3ImagePredictor
from .interactive import (
    HighResolutionFeatures,
    InteractiveMaskOutput,
    PointPrompts,
    StaticInteractiveImageSAM,
    StaticInteractiveSAM,
)

type NumericTensorInput = Tensor | np.ndarray | Sequence[object]
"""One in-process numeric tensor representation accepted at this boundary."""


@dataclass(slots=True)
class CachedInteractiveImageState:
    """One image's cached detector state plus static-SAM tensors.

    image_embeddings is the no-memory-conditioned [1, 256, 72, 72] SAM2
    feature. high_res_features contains the preprojected [1, 32, 288, 288]
    and [1, 64, 144, 144] maps consumed by the decoder. The embedded normal
    image cache remains available for a caller that also wants text grounding
    from the same backbone pass.
    """

    image_state: CachedImageState
    image_embeddings: Tensor
    high_res_features: HighResolutionFeatures
    device: torch.device

    @property
    def prepared(self) -> PreparedImage:
        """Expose original pixels and the normalized model tensor."""
        return self.image_state.prepared

    @property
    def geometry(self) -> ImageGeometry:
        """Expose the source-to-model coordinate transform."""
        return self.image_state.geometry


@dataclass(frozen=True, slots=True)
class InteractiveImageResult:
    """Native static-SAM candidates restored into original-image coordinates.

    Shapes preserve the prompt batch dimension. Ordinary single-image,
    single-object calls therefore return [1, candidate_count, height, width].
    low_res_mask_logits is clamped to the upstream [-32, 32] transport range
    and can be selected as a prior-mask input for a later refinement.
    """

    masks: Tensor
    mask_logits: Tensor
    low_res_mask_logits: Tensor
    iou_predictions: Tensor
    object_score_logits: Tensor
    mask_tokens: Tensor
    best_returned_candidate_indices: Tensor


class Sam3InteractiveImagePredictor:
    """Run native point/box/prior-mask refinement over one cached image.

    This class has no mutable current-image field. Callers retain a
    CachedInteractiveImageState, making it safe for a service layer to
    associate one cache with a numeric image-session ID while serializing GPU
    work externally.
    """

    def __init__(
        self,
        model: Sam3Image,
        *,
        static_sam: StaticInteractiveSAM | None = None,
        no_memory_embedding: Tensor | None = None,
        device: torch.device | str | None = None,
        mask_threshold: float = 0.0,
        use_bfloat16_autocast: bool = True,
    ) -> None:
        """Store one detector plus a static SAM head for image refinement.

        Normal image workers attach :class:`StaticInteractiveImageSAM` to the
        detector and therefore leave both optional component arguments unset.
        A combined image/video worker instead reuses the video model's
        148-tensor :class:`StaticInteractiveSAM` and its temporal core's
        ``no_mem_embed`` parameter.  That avoids loading a second detector or
        silently treating the video head as the image-only 149-tensor variant.
        """
        if not torch.isfinite(torch.tensor(mask_threshold)):
            raise ValueError("mask_threshold must be finite")
        attached_head = model.interactive_sam
        selected_head = attached_head if static_sam is None else static_sam
        if selected_head is None:
            raise ValueError(
                "Sam3Image has no static interactive head; attach an image head or provide "
                "static_sam with no_memory_embedding"
            )
        self.model = model.eval()
        self.device = model.device if device is None else torch.device(device)
        if self.device != model.device:
            raise ValueError("interactive predictor device must match the loaded model device")
        selected_head.eval()
        head_parameter = next(selected_head.parameters(), None)
        if head_parameter is None or head_parameter.device != self.device:
            raise ValueError("static interactive SAM head must share the loaded model device")
        if no_memory_embedding is None and not isinstance(selected_head, StaticInteractiveImageSAM):
            raise ValueError(
                "a static video SAM head requires its temporal no_memory_embedding parameter"
            )
        if no_memory_embedding is not None:
            if no_memory_embedding.shape != (1, 1, 256):
                raise ValueError("no_memory_embedding must have shape [1, 1, 256]")
            if no_memory_embedding.device != self.device:
                raise ValueError("no_memory_embedding must share the loaded model device")
        self._static_sam = selected_head
        self._no_memory_embedding = no_memory_embedding
        self.mask_threshold = mask_threshold
        self.use_bfloat16_autocast = use_bfloat16_autocast
        # Reuse the established image-preprocessing and detector-cache boundary.
        # It calls the vision backbone exactly once; this class extracts only
        # the optional SAM2 branch from that returned cache.
        self._image_cache_predictor = Sam3ImagePredictor(
            model,
            device=self.device,
            use_bfloat16_autocast=use_bfloat16_autocast,
        )

    @contextmanager
    def _inference_context(self) -> Iterator[None]:
        """Apply no-grad and optional CUDA BF16 autocast to static SAM calls."""
        with torch.inference_mode():
            if self.device.type == "cuda" and self.use_bfloat16_autocast:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    yield
            else:
                yield

    def set_image(self, image: ImageInput) -> CachedInteractiveImageState:
        """Preprocess and cache one source image for repeated interactive prompts."""
        return self.set_prepared_image(prepare_image(image))

    def set_prepared_image(self, prepared: PreparedImage) -> CachedInteractiveImageState:
        """Run the shared visual backbone once and cache static SAM tensors."""
        head = self._head()
        expected_height, expected_width = head.config.input_image_size
        if prepared.geometry.model_size != expected_height or expected_height != expected_width:
            raise ValueError(
                "prepared image model_size must match the static interactive head input size"
            )
        image_state = self._image_cache_predictor.set_prepared_image(prepared)
        with self._inference_context():
            image_embeddings, high_res_features = self._extract_static_sam_features(
                image_state,
                head,
            )
        return CachedInteractiveImageState(
            image_state=image_state,
            image_embeddings=image_embeddings,
            high_res_features=high_res_features,
            device=self.device,
        )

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
        """Refine one cache using original-pixel point, box, or mask inputs.

        Point coordinates and boxes use the source image pixel frame. A single
        input is accepted without a batch dimension; batched prompts share the
        one cached image and use native repeat-image behavior. Boxes become
        corner point tokens exactly as the upstream static image predictor does.
        """
        if state.device != self.device:
            raise ValueError("cached interactive image state belongs to another model device")
        points = self._prepare_points(state.geometry, point_coords, point_labels)
        boxes = self._prepare_boxes(state.geometry, boxes_xyxy)
        previous_masks = self._prepare_previous_masks(previous_mask_logits)
        if points is None and boxes is None and previous_masks is None:
            raise ValueError("at least one point, box, or previous mask prompt is required")
        prompt_points = self._merge_boxes_as_point_prompts(points, boxes)

        with self._inference_context():
            output = self._head().forward(
                state.image_embeddings,
                points=prompt_points,
                boxes=None,
                previous_mask_logits=previous_masks,
                high_res_features=state.high_res_features,
                multimask_output=multimask_output,
            )
            return self._restore_result(output, state.geometry)

    def _head(self) -> StaticInteractiveSAM:
        """Return the explicitly selected static SAM head for this predictor."""
        return self._static_sam

    def _extract_static_sam_features(
        self,
        image_state: CachedImageState,
        head: StaticInteractiveSAM,
    ) -> tuple[Tensor, HighResolutionFeatures]:
        """Read the independent SAM2 FPN and project features once per cached image."""
        sam2_output = image_state.backbone_out["sam2_backbone_out"]
        if not isinstance(sam2_output, Mapping):
            raise RuntimeError(
                "cached image has no SAM2 FPN branch; enable_instance_interactivity is required"
            )
        raw_features = sam2_output.get("backbone_fpn")
        if not isinstance(raw_features, list) or len(raw_features) != 3:
            raise RuntimeError("SAM2 FPN must contain stride-4, stride-2, and stride-14 maps")
        if not all(isinstance(feature, Tensor) for feature in raw_features):
            raise TypeError("static SAM2 FPN features must be plain tensors")
        feature_s0, feature_s1, image_embedding = cast(
            tuple[Tensor, Tensor, Tensor],
            tuple(raw_features),
        )
        conditioned_embedding = self._add_no_memory_embedding(image_embedding, head)
        high_res_features = head.project_high_res_features((feature_s0, feature_s1))
        return conditioned_embedding, high_res_features

    def _add_no_memory_embedding(
        self,
        image_embedding: Tensor,
        head: StaticInteractiveSAM,
    ) -> Tensor:
        """Apply the image no-memory parameter without duplicating a video head.

        The image-only head owns its ``no_mem_embed`` tensor.  The video head
        deliberately does not: the same checkpoint tensor belongs to
        :class:`TrackerMemoryCore`, where it is also needed before temporal
        cross-attention.  This narrow bridge makes the shared all-profile
        explicit and preserves both checkpoint ownership contracts.
        """
        embedding = self._no_memory_embedding
        if embedding is None:
            if not isinstance(head, StaticInteractiveImageSAM):
                raise RuntimeError(
                    "static video SAM head is missing its temporal no-memory embedding"
                )
            return head.add_no_memory_embedding(image_embedding)
        if image_embedding.device != embedding.device:
            raise RuntimeError(
                "static SAM image embedding and no-memory embedding are on different devices"
            )
        return image_embedding + embedding.reshape(1, 256, 1, 1)

    def _prepare_points(
        self,
        geometry: ImageGeometry,
        point_coords: NumericTensorInput | None,
        point_labels: NumericTensorInput | None,
    ) -> PointPrompts | None:
        """Validate original-pixel click prompts and map them to native model pixels."""
        if point_coords is None:
            if point_labels is not None:
                raise ValueError("point_labels requires point_coords")
            return None
        if point_labels is None:
            raise ValueError("point_coords requires point_labels")
        coordinates = self._coerce_tensor(point_coords, dtype=torch.float32, name="point_coords")
        labels = self._coerce_tensor(point_labels, dtype=torch.long, name="point_labels")
        if coordinates.ndim == 2:
            coordinates = coordinates.unsqueeze(0)
        if labels.ndim == 1:
            labels = labels.unsqueeze(0)
        if coordinates.ndim != 3 or coordinates.shape[-1] != 2:
            raise ValueError(
                "point_coords must have shape [point_count, 2] or [batch, point_count, 2]"
            )
        if labels.shape != coordinates.shape[:2]:
            raise ValueError("point_labels must align with point_coords as [batch, point_count]")
        if coordinates.size(0) == 0:
            raise ValueError("point prompt batch must not be empty")
        if not bool(torch.isfinite(coordinates).all()):
            raise ValueError("point_coords must contain finite values")
        x_coordinates = coordinates[..., 0]
        y_coordinates = coordinates[..., 1]
        if (
            bool((x_coordinates < 0).any())
            or bool((x_coordinates > geometry.original_width).any())
            or bool((y_coordinates < 0).any())
            or bool((y_coordinates > geometry.original_height).any())
        ):
            raise ValueError("point_coords must lie inside the original image bounds")
        if not bool(((labels == 0) | (labels == 1)).all()):
            raise ValueError("point_labels must contain only 0 (background) or 1 (foreground)")
        return geometry.points_pixels_to_model(coordinates), labels

    def _prepare_boxes(
        self,
        geometry: ImageGeometry,
        boxes_xyxy: NumericTensorInput | None,
    ) -> Tensor | None:
        """Validate original-pixel xyxy boxes and map their corners to model pixels."""
        if boxes_xyxy is None:
            return None
        boxes = self._coerce_tensor(boxes_xyxy, dtype=torch.float32, name="boxes_xyxy")
        if boxes.ndim == 1:
            boxes = boxes.unsqueeze(0)
        if boxes.ndim != 2 or boxes.shape[1] != 4 or boxes.size(0) == 0:
            raise ValueError("boxes_xyxy must have shape [4] or [batch, 4]")
        if not bool(torch.isfinite(boxes).all()):
            raise ValueError("boxes_xyxy must contain finite values")
        x0, y0, x1, y1 = boxes.unbind(dim=-1)
        if (
            bool((x0 < 0).any())
            or bool((y0 < 0).any())
            or bool((x1 > geometry.original_width).any())
            or bool((y1 > geometry.original_height).any())
            or bool((x1 <= x0).any())
            or bool((y1 <= y0).any())
        ):
            raise ValueError("boxes_xyxy must be ordered and lie inside the original image bounds")
        model_corners = geometry.points_pixels_to_model(boxes.reshape(-1, 2, 2))
        return model_corners.reshape(-1, 4)

    def _prepare_previous_masks(
        self,
        previous_mask_logits: NumericTensorInput | None,
    ) -> Tensor | None:
        """Coerce one original/model-space prior logit tensor to [batch, 1, H, W]."""
        if previous_mask_logits is None:
            return None
        masks = self._coerce_tensor(
            previous_mask_logits,
            dtype=torch.float32,
            name="previous_mask_logits",
        )
        if masks.ndim == 2:
            masks = masks.unsqueeze(0).unsqueeze(0)
        elif masks.ndim == 3:
            masks = masks.unsqueeze(1)
        if masks.ndim != 4 or masks.shape[1] != 1 or masks.size(0) == 0:
            raise ValueError(
                "previous_mask_logits must have shape [height, width], [batch, height, width], "
                "or [batch, 1, height, width]"
            )
        if not bool(torch.isfinite(masks).all()):
            raise ValueError("previous_mask_logits must contain finite values")
        return masks

    @staticmethod
    def _merge_boxes_as_point_prompts(
        points: PointPrompts | None,
        boxes: Tensor | None,
    ) -> PointPrompts | None:
        """Match upstream box handling by prepending labels 2/3 to sparse points."""
        if boxes is None:
            return points
        box_coordinates = boxes.reshape(-1, 2, 2)
        box_labels = torch.tensor([[2, 3]], dtype=torch.long, device=boxes.device).repeat(
            boxes.size(0),
            1,
        )
        if points is None:
            return box_coordinates, box_labels
        point_coordinates, point_labels = points
        if point_coordinates.size(0) != boxes.size(0):
            raise ValueError("point and box prompt batches must match")
        return (
            torch.cat((box_coordinates, point_coordinates), dim=1),
            torch.cat((box_labels, point_labels), dim=1),
        )

    def _coerce_tensor(
        self,
        value: NumericTensorInput,
        *,
        dtype: torch.dtype,
        name: str,
    ) -> Tensor:
        """Move a supported numeric representation onto this model's device."""
        try:
            if isinstance(value, Tensor):
                return value.detach().to(device=self.device, dtype=dtype)
            return torch.as_tensor(value, device=self.device, dtype=dtype)
        except (TypeError, ValueError, RuntimeError) as error:
            raise ValueError(f"{name} must be a numeric tensor or sequence") from error

    def _restore_result(
        self,
        output: InteractiveMaskOutput,
        geometry: ImageGeometry,
    ) -> InteractiveImageResult:
        """Restore candidate logits to source pixels and retain native low-resolution logits."""
        low_res_masks = output.low_res_masks.float()
        restored_logits = geometry.restore_mask_logits(low_res_masks)
        return InteractiveImageResult(
            masks=restored_logits > self.mask_threshold,
            mask_logits=restored_logits,
            low_res_mask_logits=torch.clamp(low_res_masks, min=-32.0, max=32.0),
            iou_predictions=output.iou_predictions,
            object_score_logits=output.object_score_logits,
            mask_tokens=output.mask_tokens,
            best_returned_candidate_indices=torch.argmax(output.iou_predictions, dim=-1),
        )
