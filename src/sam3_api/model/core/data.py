# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from the SAM 3 reference implementation pinned in
# `models.lock.json`.  Training-only collation is intentionally omitted.

"""Tensor containers and inference-stage records shared by model modules."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as functional
from torch.utils import _pytree

type TensorOrList = torch.Tensor | list[Any]


class NestedTensor:
    """A tensor plus optional padding mask, matching SAM 3 backbone conventions."""

    def __init__(self, tensors: torch.Tensor, mask: torch.Tensor | None) -> None:
        """Store a feature tensor and its optional boolean padding mask."""
        self.tensors = tensors
        self.mask = mask

    def to(self, *args: Any, **kwargs: Any) -> NestedTensor:
        """Move both tensor and mask using the ordinary ``Tensor.to`` contract."""
        mask = self.mask.to(*args, **kwargs) if self.mask is not None else None
        return type(self)(self.tensors.to(*args, **kwargs), mask)

    def clone(self) -> NestedTensor:
        """Clone tensor and mask without sharing storage."""
        return type(self)(self.tensors.clone(), None if self.mask is None else self.mask.clone())

    def __getitem__(self, index: Any) -> torch.Tensor:
        """Index the wrapped feature tensor."""
        return self.tensors[index]

    def __len__(self) -> int:
        """Return feature batch length."""
        return len(self.tensors)

    @property
    def device(self) -> torch.device:
        """Return the feature tensor device."""
        return self.tensors.device

    @property
    def shape(self) -> torch.Size:
        """Return the feature tensor shape."""
        return self.tensors.shape

    def pin_memory(self, device: str | torch.device | None = None) -> NestedTensor:
        """Pin feature and mask storage in place, following DataLoader protocol."""
        self.tensors = self.tensors.pin_memory(device)
        if self.mask is not None:
            self.mask = self.mask.pin_memory(device)
        return self


def _flatten_nested_tensor(value: NestedTensor) -> tuple[list[object], None]:
    """Describe ``NestedTensor`` leaves for PyTorch pytree traversal."""
    return [value.tensors, value.mask], None


def _unflatten_nested_tensor(values: Iterable[Any], _: Any) -> NestedTensor:
    """Reconstruct a ``NestedTensor`` from its pytree leaves."""
    tensors, mask = list(values)
    return NestedTensor(cast(torch.Tensor, tensors), cast(torch.Tensor | None, mask))


_pytree.register_pytree_node(NestedTensor, _flatten_nested_tensor, _unflatten_nested_tensor)


def interpolate(
    input: torch.Tensor,
    size: tuple[int, int] | list[int] | None = None,
    scale_factor: float | tuple[float, float] | None = None,
    mode: str = "nearest",
    align_corners: bool | None = None,
) -> torch.Tensor:
    """Mirror ``F.interpolate`` while retaining support for empty channel dimensions."""
    if input.numel() > 0:
        return functional.interpolate(input, size, scale_factor, mode, align_corners)
    if input.shape[0] == 0 and input.shape[1] == 0:
        raise ValueError("at least batch or channel dimension must be non-empty")
    if input.shape[1] == 0:
        return functional.interpolate(
            input.transpose(0, 1), size, scale_factor, mode, align_corners
        ).transpose(0, 1)
    return functional.interpolate(input, size, scale_factor, mode, align_corners)


@dataclass(slots=True)
class FindStage:
    """Inputs needed to ground one image feature map against prompts."""

    img_ids: TensorOrList
    text_ids: TensorOrList
    input_boxes: TensorOrList | None
    input_boxes_mask: TensorOrList | None
    input_boxes_label: TensorOrList | None
    input_points: TensorOrList | None
    input_points_mask: TensorOrList | None
    object_ids: list[list[Any]] | None = None
    img_ids_np: Any | None = None
    input_boxes_before_embed: TensorOrList | None = None
    input_points_before_embed: TensorOrList | None = None
    ptrs: Any | None = None
    ptrs_seg: Any | None = None


@dataclass(slots=True)
class BatchedFindTarget:
    """Training-shaped target record retained only for import compatibility."""

    num_boxes: TensorOrList
    boxes: TensorOrList
    boxes_padded: TensorOrList
    repeated_boxes: TensorOrList
    segments: TensorOrList | None
    semantic_segments: TensorOrList | None
    is_valid_segment: TensorOrList | None
    is_exhaustive: TensorOrList
    object_ids: TensorOrList
    object_ids_padded: TensorOrList


@dataclass(slots=True)
class BatchedInferenceMetadata:
    """Optional metadata record retained for model method type compatibility."""

    coco_image_id: TensorOrList
    original_image_id: TensorOrList
    original_category_id: TensorOrList
    original_size: TensorOrList
    object_id: TensorOrList
    frame_index: TensorOrList
    is_conditioning_only: list[bool | None]


@dataclass(slots=True)
class BatchedDatapoint:
    """Legacy whole-model input record; API inference uses lighter session state."""

    img_batch: torch.Tensor
    find_text_batch: list[str]
    find_inputs: list[FindStage]
    find_targets: list[BatchedFindTarget]
    find_metadatas: list[BatchedInferenceMetadata]
    raw_images: list[Any] | None = None
    get_queries: Any | None = None
