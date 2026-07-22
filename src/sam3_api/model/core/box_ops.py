# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from the SAM 3 reference implementation pinned in
# `models.lock.json`.

"""Bounding-box conversions and IoU operations used by inference postprocessing."""

from __future__ import annotations

import torch


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert boxes from center-x/center-y/width/height to corner coordinates."""
    center_x, center_y, width, height = boxes.unbind(dim=-1)
    return torch.stack(
        (
            center_x - 0.5 * width,
            center_y - 0.5 * height,
            center_x + 0.5 * width,
            center_y + 0.5 * height,
        ),
        dim=-1,
    )


def box_cxcywh_to_xywh(boxes: torch.Tensor) -> torch.Tensor:
    """Convert center-format boxes to top-left/width/height boxes."""
    center_x, center_y, width, height = boxes.unbind(dim=-1)
    return torch.stack((center_x - 0.5 * width, center_y - 0.5 * height, width, height), dim=-1)


def box_xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert top-left/width/height boxes to corner coordinates."""
    x, y, width, height = boxes.unbind(dim=-1)
    return torch.stack((x, y, x + width, y + height), dim=-1)


def box_xywh_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    """Convert top-left/width/height boxes to center-format boxes."""
    x, y, width, height = boxes.unbind(dim=-1)
    return torch.stack((x + 0.5 * width, y + 0.5 * height, width, height), dim=-1)


def box_xyxy_to_xywh(boxes: torch.Tensor) -> torch.Tensor:
    """Convert corner coordinates to top-left/width/height boxes."""
    x0, y0, x1, y1 = boxes.unbind(dim=-1)
    return torch.stack((x0, y0, x1 - x0, y1 - y0), dim=-1)


def box_xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    """Convert corner coordinates to center-x/center-y/width/height boxes."""
    x0, y0, x1, y1 = boxes.unbind(dim=-1)
    return torch.stack(((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0), dim=-1)


def box_area(boxes: torch.Tensor) -> torch.Tensor:
    """Return signed areas of boxes in ``(x0, y0, x1, y1)`` format."""
    x0, y0, x1, y1 = boxes.unbind(dim=-1)
    return (x1 - x0) * (y1 - y0)


def masks_to_boxes(masks: torch.Tensor) -> torch.Tensor:
    """Compute half-open corner boxes for a tensor of binary masks."""
    if masks.numel() == 0:
        return torch.zeros((0, 4), device=masks.device)
    height, width = masks.shape[-2:]
    y = torch.arange(0, height, dtype=torch.float32, device=masks.device)
    x = torch.arange(0, width, dtype=torch.float32, device=masks.device)
    y, x = torch.meshgrid(y, x, indexing="ij")
    x_mask = masks * x.unsqueeze(0)
    x_max = x_mask.flatten(1).max(dim=-1)[0] + 1
    x_min = x_mask.masked_fill(~masks.bool(), 1e8).flatten(1).min(dim=-1)[0]
    y_mask = masks * y.unsqueeze(0)
    y_max = y_mask.flatten(1).max(dim=-1)[0] + 1
    y_min = y_mask.masked_fill(~masks.bool(), 1e8).flatten(1).min(dim=-1)[0]
    boxes = torch.stack((x_min, y_min, x_max, y_max), dim=1)
    return boxes * masks.flatten(-2).any(dim=-1)


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return pairwise IoU and union for corner-format boxes."""
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)
    top_left = torch.maximum(boxes1[..., :, None, :2], boxes2[..., None, :, :2])
    bottom_right = torch.minimum(boxes1[..., :, None, 2:], boxes2[..., None, :, 2:])
    width_height = (bottom_right - top_left).clamp(min=0)
    intersection = width_height[..., 0] * width_height[..., 1]
    union = area1[..., None] + area2[..., None, :] - intersection
    return intersection / union, union


def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Return pairwise generalized IoU for corner-format boxes."""
    iou, union = box_iou(boxes1, boxes2)
    top_left = torch.minimum(boxes1[..., :, None, :2], boxes2[..., None, :, :2])
    bottom_right = torch.maximum(boxes1[..., :, None, 2:], boxes2[..., None, :, 2:])
    width_height = (bottom_right - top_left).clamp(min=0)
    enclosing_area = width_height[..., 0] * width_height[..., 1]
    return iou - (enclosing_area - union) / enclosing_area


@torch.jit.script
def fast_diag_generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Return diagonal generalized IoU, retaining the upstream TorchScript path."""
    assert len(boxes1) == len(boxes2)
    box1_max = boxes1[:, 2:]
    box1_min = boxes1[:, :2]
    box2_max = boxes2[:, 2:]
    box2_min = boxes2[:, :2]
    area1 = (box1_max - box1_min).prod(dim=-1)
    area2 = (box2_max - box2_min).prod(dim=-1)
    intersection = (
        (torch.minimum(box1_max, box2_max) - torch.maximum(box1_min, box2_min))
        .clamp(min=0)
        .prod(dim=-1)
    )
    enclosing_area = (
        (torch.maximum(box1_max, box2_max) - torch.minimum(box1_min, box2_min))
        .clamp(min=0)
        .prod(dim=-1)
    )
    union = area1 + area2 - intersection
    iou = intersection / union
    return iou - (enclosing_area - union) / enclosing_area


@torch.jit.script
def fast_diag_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Return diagonal IoU, retaining the upstream TorchScript path."""
    assert len(boxes1) == len(boxes2)
    box1_max = boxes1[:, 2:]
    box1_min = boxes1[:, :2]
    box2_max = boxes2[:, 2:]
    box2_min = boxes2[:, :2]
    area1 = (box1_max - box1_min).prod(dim=-1)
    area2 = (box2_max - box2_min).prod(dim=-1)
    intersection = (
        (torch.minimum(box1_max, box2_max) - torch.maximum(box1_min, box2_min))
        .clamp(min=0)
        .prod(dim=-1)
    )
    union = area1 + area2 - intersection
    return intersection / union


def box_xywh_inter_union(
    boxes1: torch.Tensor, boxes2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return elementwise intersection and union for ``(x, y, width, height)`` boxes."""
    if boxes1.size(-1) != 4 or boxes2.size(-1) != 4:
        raise ValueError("boxes must end in four xywh values")
    corners1 = box_xywh_to_xyxy(boxes1)
    corners2 = box_xywh_to_xyxy(boxes2)
    top_left1, bottom_right1 = corners1[..., :2], corners1[..., 2:]
    top_left2, bottom_right2 = corners2[..., :2], corners2[..., 2:]
    area1 = (bottom_right1 - top_left1).prod(dim=-1)
    area2 = (bottom_right2 - top_left2).prod(dim=-1)
    if not bool((area1 >= 0).all() and (area2 >= 0).all()):
        raise ValueError("xywh box widths and heights must be non-negative")
    overlap = torch.minimum(bottom_right1, bottom_right2) - torch.maximum(top_left1, top_left2)
    intersection = overlap.clamp(min=0).prod(dim=-1)
    return intersection, area1 + area2 - intersection
