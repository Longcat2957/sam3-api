# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from the SAM 3 reference implementation pinned in models.lock.json.
# ruff: noqa: D102, D107, E501

"""Geometric prompt records and encoders for the SAM 3 detector.

Coordinates use normalized ``cx, cy, width, height`` for boxes and normalized
``x, y`` for points.  Sequence tensors are always sequence-first; padding masks
are batch-first and use ``True`` for padding, matching ``MultiheadAttention``.
"""

from __future__ import annotations

from typing import Any, Literal, overload

import torch
import torch.nn.functional as functional
import torchvision  # type: ignore[import-untyped]
from torch import Tensor, nn

from .act_ckpt import activation_ckpt_wrapper
from .box_ops import box_cxcywh_to_xyxy
from .model_misc import get_clones
from .position_encoding import PositionEmbeddingSine


def is_right_padded(mask: Tensor) -> Tensor:
    """Return whether each batch row follows PyTorch's right-padding convention."""
    return (mask.long() == torch.sort(mask.long(), dim=-1)[0]).all()


@overload
def concat_padded_sequences(
    seq1: Tensor,
    mask1: Tensor,
    seq2: Tensor,
    mask2: Tensor,
    return_index: Literal[False] = False,
) -> tuple[Tensor, Tensor]: ...


@overload
def concat_padded_sequences(
    seq1: Tensor,
    mask1: Tensor,
    seq2: Tensor,
    mask2: Tensor,
    return_index: Literal[True],
) -> tuple[Tensor, Tensor, Tensor]: ...


def concat_padded_sequences(
    seq1: Tensor,
    mask1: Tensor,
    seq2: Tensor,
    mask2: Tensor,
    return_index: bool = False,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
    """Append each right-padded sequence without introducing interior padding."""
    seq1_length, batch_size, hidden_size = seq1.shape
    seq2_length, second_batch_size, second_hidden_size = seq2.shape
    if batch_size != second_batch_size or hidden_size != second_hidden_size:
        raise AssertionError("sequence batch and hidden dimensions must match")
    if mask1.shape != (batch_size, seq1_length) or mask2.shape != (batch_size, seq2_length):
        raise AssertionError("padding masks must be batch-first and match sequence lengths")
    torch._assert_async(is_right_padded(mask1))
    torch._assert_async(is_right_padded(mask2))
    first_lengths = (~mask1).sum(dim=-1)
    final_lengths = first_lengths + (~mask2).sum(dim=-1)
    max_length = seq1_length + seq2_length
    joined_mask = torch.arange(max_length, device=seq2.device)[None].repeat(batch_size, 1)
    joined_mask = joined_mask >= final_lengths[:, None]
    joined = torch.zeros(
        (max_length, batch_size, hidden_size), device=seq2.device, dtype=seq2.dtype
    )
    joined[:seq1_length] = seq1
    index = torch.arange(seq2_length, device=seq2.device)[:, None].repeat(1, batch_size)
    index = index + first_lengths[None]
    joined = joined.scatter(0, index[:, :, None].expand(-1, -1, hidden_size), seq2)
    if return_index:
        return joined, joined_mask, index
    return joined, joined_mask


class Prompt:
    """Mutable, sequence-first container for box, point, and mask prompts."""

    def __init__(
        self,
        box_embeddings: Tensor | None = None,
        box_mask: Tensor | None = None,
        point_embeddings: Tensor | None = None,
        point_mask: Tensor | None = None,
        box_labels: Tensor | None = None,
        point_labels: Tensor | None = None,
        mask_embeddings: Tensor | None = None,
        mask_mask: Tensor | None = None,
        mask_labels: Tensor | None = None,
    ) -> None:
        self.box_embeddings: Tensor | None
        self.box_mask: Tensor | None
        self.box_labels: Tensor | None
        self.point_embeddings: Tensor | None
        self.point_mask: Tensor | None
        self.point_labels: Tensor | None
        self.mask_embeddings: Tensor | None
        self.mask_mask: Tensor | None
        self.mask_labels: Tensor | None
        if box_embeddings is None and point_embeddings is None and mask_embeddings is None:
            self.box_embeddings = self.box_labels = self.box_mask = None
            self.point_embeddings = self.point_labels = self.point_mask = None
            self.mask_embeddings = self.mask_mask = self.mask_labels = None
            return
        box_len, point_len, mask_len, batch_size, device = self._sequence_meta(
            box_embeddings, point_embeddings, mask_embeddings
        )
        if batch_size is None or device is None:
            raise AssertionError("at least one geometric prompt tensor is required")
        self.box_embeddings = (
            torch.zeros(box_len, batch_size, 4, device=device)
            if box_embeddings is None
            else box_embeddings
        )
        self.point_embeddings = (
            torch.zeros(point_len, batch_size, 2, device=device)
            if point_embeddings is None
            else point_embeddings
        )
        self.box_labels = (
            torch.ones(box_len, batch_size, device=device, dtype=torch.long)
            if box_labels is None
            else box_labels
        )
        self.point_labels = (
            torch.ones(point_len, batch_size, device=device, dtype=torch.long)
            if point_labels is None
            else point_labels
        )
        self.box_mask = (
            torch.zeros(batch_size, box_len, device=device, dtype=torch.bool)
            if box_mask is None
            else box_mask
        )
        self.point_mask = (
            torch.zeros(batch_size, point_len, device=device, dtype=torch.bool)
            if point_mask is None
            else point_mask
        )
        self.mask_embeddings = mask_embeddings
        self.mask_labels = (
            torch.ones(mask_len, batch_size, device=device, dtype=torch.long)
            if mask_labels is None
            else mask_labels
        )
        self.mask_mask = (
            torch.zeros(batch_size, mask_len, device=device, dtype=torch.bool)
            if mask_mask is None
            else mask_mask
        )
        self._validate(box_len, point_len, mask_len, batch_size, device)

    @staticmethod
    def _sequence_meta(
        boxes: Tensor | None, points: Tensor | None, masks: Tensor | None
    ) -> tuple[int, int, int, int | None, torch.device | None]:
        lengths = [0, 0, 0]
        batch_size: int | None = None
        device: torch.device | None = None
        for index, value in enumerate((boxes, points, masks)):
            if value is None:
                continue
            lengths[index] = value.shape[0]
            if batch_size is not None and batch_size != value.shape[1]:
                raise AssertionError("all geometric prompt tensors must share a batch size")
            if device is not None and device != value.device:
                raise AssertionError("all geometric prompt tensors must share a device")
            batch_size, device = value.shape[1], value.device
        return lengths[0], lengths[1], lengths[2], batch_size, device

    def _validate(
        self, box_len: int, point_len: int, mask_len: int, batch_size: int, device: torch.device
    ) -> None:
        assert self.box_embeddings is not None and self.box_embeddings.shape[:2] == (
            box_len,
            batch_size,
        )
        assert self.point_embeddings is not None and self.point_embeddings.shape[:2] == (
            point_len,
            batch_size,
        )
        assert self.box_mask is not None and self.box_mask.shape == (batch_size, box_len)
        assert self.point_mask is not None and self.point_mask.shape == (batch_size, point_len)
        assert self.box_labels is not None and self.box_labels.shape == (box_len, batch_size)
        assert self.point_labels is not None and self.point_labels.shape == (point_len, batch_size)
        assert self.mask_embeddings is None or self.mask_embeddings.shape[:2] == (
            mask_len,
            batch_size,
        )
        assert self.mask_mask is None or self.mask_mask.shape == (batch_size, mask_len)
        for tensor in (
            self.box_embeddings,
            self.point_embeddings,
            self.box_mask,
            self.point_mask,
            self.box_labels,
            self.point_labels,
        ):
            assert tensor.device == device

    def append_boxes(self, boxes: Tensor, labels: Tensor, mask: Tensor | None = None) -> None:
        """Append normalized boxes while retaining right-padded sequence layout."""
        if self.box_embeddings is None:
            if mask is None:
                mask = torch.zeros(
                    boxes.shape[1], boxes.shape[0], dtype=torch.bool, device=boxes.device
                )
            self.box_embeddings, self.box_labels, self.box_mask = boxes, labels, mask
            return
        assert self.box_mask is not None and self.box_labels is not None
        if mask is None:
            mask = torch.zeros(
                boxes.shape[1], boxes.shape[0], dtype=torch.bool, device=boxes.device
            )
        self.box_labels = concat_padded_sequences(
            self.box_labels.unsqueeze(-1), self.box_mask, labels.unsqueeze(-1), mask
        )[0].squeeze(-1)
        self.box_embeddings, self.box_mask = concat_padded_sequences(
            self.box_embeddings, self.box_mask, boxes, mask
        )

    def append_points(self, points: Tensor, labels: Tensor, mask: Tensor | None = None) -> None:
        """Append normalized points while retaining right-padded sequence layout."""
        if self.point_embeddings is None:
            if mask is None:
                mask = torch.zeros(
                    points.shape[1], points.shape[0], dtype=torch.bool, device=points.device
                )
            self.point_embeddings, self.point_labels, self.point_mask = points, labels, mask
            return
        assert self.point_mask is not None and self.point_labels is not None
        if mask is None:
            mask = torch.zeros(
                points.shape[1], points.shape[0], dtype=torch.bool, device=points.device
            )
        self.point_labels = concat_padded_sequences(
            self.point_labels.unsqueeze(-1), self.point_mask, labels.unsqueeze(-1), mask
        )[0].squeeze(-1)
        self.point_embeddings, self.point_mask = concat_padded_sequences(
            self.point_embeddings, self.point_mask, points, mask
        )

    def append_masks(
        self, masks: Tensor, labels: Tensor | None = None, attn_mask: Tensor | None = None
    ) -> None:
        """Attach the single mask prompt format supported by the native model."""
        if self.mask_embeddings is not None:
            raise NotImplementedError("only one mask prompt sequence is supported")
        count, batch_size = masks.shape[:2]
        self.mask_embeddings = masks
        self.mask_labels = (
            torch.ones(count, batch_size, device=masks.device, dtype=torch.long)
            if labels is None
            else labels
        )
        self.mask_mask = (
            torch.zeros(batch_size, count, device=masks.device, dtype=torch.bool)
            if attn_mask is None
            else attn_mask
        )

    def clone(self) -> Prompt:
        """Clone geometry prompt tensors; mask prompts follow upstream non-clone behavior."""
        return Prompt(
            box_embeddings=None if self.box_embeddings is None else self.box_embeddings.clone(),
            box_mask=None if self.box_mask is None else self.box_mask.clone(),
            point_embeddings=None
            if self.point_embeddings is None
            else self.point_embeddings.clone(),
            point_mask=None if self.point_mask is None else self.point_mask.clone(),
            box_labels=None if self.box_labels is None else self.box_labels.clone(),
            point_labels=None if self.point_labels is None else self.point_labels.clone(),
        )


class MaskEncoder(nn.Module):
    """Downsample a mask prompt and construct matching positional encodings."""

    def __init__(self, mask_downsampler: nn.Module, position_encoding: nn.Module) -> None:
        super().__init__()
        self.mask_downsampler = mask_downsampler
        self.position_encoding = position_encoding

    def forward(self, masks: Tensor, *_: Any, **__: Any) -> tuple[Tensor, Tensor]:
        masks = self.mask_downsampler(masks)
        return masks, self.position_encoding(masks).to(masks.dtype)


class FusedMaskEncoder(MaskEncoder):
    """Fuse downsampled mask prompts with visual features before encoding them."""

    def __init__(
        self,
        mask_downsampler: nn.Module,
        position_encoding: nn.Module,
        fuser: nn.Module,
        in_dim: int = 256,
        out_dim: int = 256,
    ) -> None:
        super().__init__(mask_downsampler, position_encoding)
        self.fuser = fuser
        self.out_proj: nn.Module = (
            nn.Identity() if out_dim == in_dim else nn.Conv2d(in_dim, out_dim, 1)
        )
        self.pix_feat_proj = nn.Conv2d(in_dim, in_dim, 1)

    def forward(self, masks: Tensor, pix_feat: Tensor, **_: Any) -> tuple[Tensor, Tensor]:
        masks = self.mask_downsampler(masks)
        fused = self.fuser(self.pix_feat_proj(pix_feat.to(masks.device)) + masks)
        fused = self.out_proj(fused)
        return fused, self.position_encoding(fused).to(fused.dtype)


class SequenceGeometryEncoder(nn.Module):
    """Encode point/box/mask prompts into detector prompt tokens."""

    def __init__(
        self,
        encode_boxes_as_points: bool,
        points_direct_project: bool,
        points_pool: bool,
        points_pos_enc: bool,
        boxes_direct_project: bool,
        boxes_pool: bool,
        boxes_pos_enc: bool,
        d_model: int,
        pos_enc: PositionEmbeddingSine,
        num_layers: int,
        layer: nn.Module,
        roi_size: int = 7,
        add_cls: bool = True,
        add_post_encode_proj: bool = True,
        mask_encoder: MaskEncoder | None = None,
        add_mask_label: bool = False,
        use_act_ckpt: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.pos_enc = pos_enc
        self.encode_boxes_as_points = encode_boxes_as_points
        self.roi_size = roi_size
        self.label_embed = nn.Embedding(6 if encode_boxes_as_points else 2, d_model)
        self.cls_embed: nn.Embedding | None = nn.Embedding(1, d_model) if add_cls else None
        if not (points_direct_project or points_pos_enc or points_pool):
            raise AssertionError("at least one point encoding path is required")
        if not (encode_boxes_as_points or boxes_direct_project or boxes_pos_enc or boxes_pool):
            raise AssertionError("at least one box encoding path is required")
        self.points_direct_project = nn.Linear(2, d_model) if points_direct_project else None
        self.points_pool_project = nn.Linear(d_model, d_model) if points_pool else None
        self.points_pos_enc_project = nn.Linear(d_model, d_model) if points_pos_enc else None
        self.boxes_direct_project = (
            None if encode_boxes_as_points or not boxes_direct_project else nn.Linear(4, d_model)
        )
        self.boxes_pool_project = (
            None
            if encode_boxes_as_points or not boxes_pool
            else nn.Conv2d(d_model, d_model, roi_size)
        )
        self.boxes_pos_enc_project = (
            None if encode_boxes_as_points or not boxes_pos_enc else nn.Linear(d_model + 2, d_model)
        )
        self.final_proj: nn.Linear | None = (
            nn.Linear(d_model, d_model) if add_post_encode_proj else None
        )
        self.norm: nn.LayerNorm | None = None
        if add_post_encode_proj:
            self.norm = nn.LayerNorm(d_model)
        self.img_pre_norm: nn.Module = (
            nn.LayerNorm(d_model)
            if self.points_pool_project is not None or self.boxes_pool_project is not None
            else nn.Identity()
        )
        self.encode: nn.ModuleList | None = (
            get_clones(layer, num_layers) if num_layers > 0 else None
        )
        self.encode_norm: nn.LayerNorm | None = None
        if self.encode is not None:
            if not add_cls:
                raise AssertionError(
                    "a class token is required when using geometry transformer layers"
                )
            self.encode_norm = nn.LayerNorm(d_model)
        if mask_encoder is not None and not isinstance(mask_encoder, MaskEncoder):
            raise TypeError("mask_encoder must be a MaskEncoder")
        self.add_mask_label = add_mask_label
        self.mask_encoder = mask_encoder
        self.mask_label_embed: nn.Embedding | None = None
        if mask_encoder is not None and add_mask_label:
            self.mask_label_embed = nn.Embedding(2, d_model)
        self.use_act_ckpt = use_act_ckpt

    def _encode_points(
        self,
        points: Tensor,
        points_mask: Tensor,
        points_labels: Tensor,
        image: Tensor | list[Tensor],
    ) -> tuple[Tensor, Tensor]:
        count, batch_size = points.shape[:2]
        embedding: Tensor | None = None
        if self.points_direct_project is not None:
            embedding = self.points_direct_project(points)
        if self.points_pool_project is not None:
            if not isinstance(image, Tensor):
                raise TypeError("point pooling requires a feature-map tensor")
            grid = points.transpose(0, 1).unsqueeze(2).mul(2).sub(1)
            sampled = (
                functional.grid_sample(image, grid, align_corners=False)
                .squeeze(-1)
                .permute(2, 0, 1)
            )
            pooled = self.points_pool_project(sampled)
            embedding = pooled if embedding is None else embedding + pooled
        if self.points_pos_enc_project is not None:
            x, y = points.unbind(-1)
            encoded_x, encoded_y = self.pos_enc._encode_xy(x.flatten(), y.flatten())
            # Keep the dimension explicit instead of using ``-1``.  A
            # text-only grounding request has zero point prompts; PyTorch
            # cannot infer an unspecified dimension from an empty tensor,
            # whereas the reference's explicit view preserves a valid
            # ``[0, batch, width]`` sequence for the later class token.
            encoded_x = encoded_x.view(count, batch_size, encoded_x.shape[-1])
            encoded_y = encoded_y.view(count, batch_size, encoded_y.shape[-1])
            encoded = torch.cat((encoded_x, encoded_y), dim=-1)
            positional = self.points_pos_enc_project(encoded)
            embedding = positional if embedding is None else embedding + positional
        if embedding is None:
            raise AssertionError("no point encoding path produced an embedding")
        return self.label_embed(points_labels.long()) + embedding, points_mask

    def _encode_boxes(
        self, boxes: Tensor, boxes_mask: Tensor, boxes_labels: Tensor, image: Tensor | list[Tensor]
    ) -> tuple[Tensor, Tensor]:
        count, batch_size = boxes.shape[:2]
        embedding: Tensor | None = None
        if self.boxes_direct_project is not None:
            embedding = self.boxes_direct_project(boxes)
        if self.boxes_pool_project is not None:
            if not isinstance(image, Tensor):
                raise TypeError("box pooling requires a feature-map tensor")
            height, width = image.shape[-2:]
            boxes_xyxy = box_cxcywh_to_xyxy(boxes)
            scale = torch.tensor(
                [width, height, width, height], dtype=boxes_xyxy.dtype, device=boxes_xyxy.device
            )
            rois = boxes_xyxy.mul(scale).float().transpose(0, 1).unbind(0)
            sampled = torchvision.ops.roi_align(image, rois, self.roi_size)
            pooled = (
                self.boxes_pool_project(sampled)
                .view(batch_size, count, self.d_model)
                .transpose(0, 1)
            )
            embedding = pooled if embedding is None else embedding + pooled
        if self.boxes_pos_enc_project is not None:
            cx, cy, box_width, box_height = boxes.unbind(-1)
            encoded = self.pos_enc.encode_boxes(
                cx.flatten(), cy.flatten(), box_width.flatten(), box_height.flatten()
            )
            # Like the point branch, retain the known last dimension for an
            # empty text-only prompt sequence.
            positional = self.boxes_pos_enc_project(
                encoded.view(count, batch_size, encoded.shape[-1])
            )
            embedding = positional if embedding is None else embedding + positional
        if embedding is None:
            raise AssertionError("no box encoding path produced an embedding")
        return self.label_embed(boxes_labels.long()) + embedding, boxes_mask

    def _encode_masks(
        self, masks: Tensor, attention_mask: Tensor, labels: Tensor, image: Tensor
    ) -> tuple[Tensor, Tensor]:
        if self.mask_encoder is None:
            raise AssertionError("mask prompt supplied without mask encoder")
        count, batch_size = masks.shape[:2]
        if count != 1 or attention_mask.shape != (batch_size, count):
            raise AssertionError("SAM 3 geometry encoder supports one mask prompt per batch")
        encoded, position = self.mask_encoder(masks=masks.flatten(0, 1).float(), pix_feat=image)
        height, width = encoded.shape[-2:]
        tokens_per_mask = height * width
        encoded = (encoded + position).view(count, batch_size, *encoded.shape[1:]).flatten(-2)
        encoded = encoded.permute(0, 3, 1, 2).flatten(0, 1)
        attention_mask = attention_mask.repeat_interleave(tokens_per_mask, dim=1)
        if self.add_mask_label:
            if self.mask_label_embed is None:
                raise AssertionError("mask label embedding was not initialized")
            encoded = encoded + self.mask_label_embed(labels.long())
        return encoded, attention_mask

    def forward(
        self,
        geo_prompt: Prompt,
        img_feats: list[Tensor],
        img_sizes: list[tuple[int, int]],
        img_pos_embeds: list[Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        points, points_mask, points_labels = (
            geo_prompt.point_embeddings,
            geo_prompt.point_mask,
            geo_prompt.point_labels,
        )
        boxes, boxes_mask, boxes_labels = (
            geo_prompt.box_embeddings,
            geo_prompt.box_mask,
            geo_prompt.box_labels,
        )
        if points is None or points_mask is None or points_labels is None:
            raise AssertionError("geometry prompt must contain initialized point tensors")
        if boxes is None or boxes_mask is None or boxes_labels is None:
            raise AssertionError("geometry prompt must contain initialized box tensors")
        sequence_image = img_feats[-1]
        sequence_pos = (
            img_pos_embeds[-1] if img_pos_embeds is not None else torch.zeros_like(sequence_image)
        )
        pooled_image: Tensor | list[Tensor] = img_feats
        if self.points_pool_project is not None or self.boxes_pool_project is not None:
            height, width = img_sizes[-1]
            feature = self.img_pre_norm(img_feats[-1])
            batch_size, channels = feature.shape[-2:]
            pooled_image = feature.permute(1, 2, 0).view(batch_size, channels, height, width)
        if self.encode_boxes_as_points:
            corners = box_cxcywh_to_xyxy(boxes)
            top_left, bottom_right = corners[..., :2], corners[..., 2:]
            points, _ = concat_padded_sequences(points, points_mask, top_left, boxes_mask)
            labels, points_mask = concat_padded_sequences(
                points_labels.unsqueeze(-1),
                points_mask,
                (boxes_labels + 2).unsqueeze(-1),
                boxes_mask,
            )
            points_labels = labels.squeeze(-1)
            points, _ = concat_padded_sequences(points, points_mask, bottom_right, boxes_mask)
            labels, points_mask = concat_padded_sequences(
                points_labels.unsqueeze(-1),
                points_mask,
                (boxes_labels + 4).unsqueeze(-1),
                boxes_mask,
            )
            points_labels = labels.squeeze(-1)
        final, final_mask = self._encode_points(points, points_mask, points_labels, pooled_image)
        if not self.encode_boxes_as_points:
            box_tokens, box_token_mask = self._encode_boxes(
                boxes, boxes_mask, boxes_labels, pooled_image
            )
            final, final_mask = concat_padded_sequences(
                final, final_mask, box_tokens, box_token_mask
            )
        masks_embed: Tensor | None = None
        masks_mask: Tensor | None = None
        if geo_prompt.mask_embeddings is not None and self.mask_encoder is not None:
            if (
                geo_prompt.mask_mask is None
                or geo_prompt.mask_labels is None
                or not isinstance(pooled_image, Tensor)
            ):
                raise AssertionError(
                    "mask prompt needs image features, labels, and an attention mask"
                )
            masks_embed, masks_mask = self._encode_masks(
                geo_prompt.mask_embeddings,
                geo_prompt.mask_mask,
                geo_prompt.mask_labels,
                pooled_image,
            )
            if points.size(0) == boxes.size(0) == 0:
                return masks_embed, masks_mask
        batch_size = final.shape[1]
        if self.cls_embed is not None:
            cls = self.cls_embed.weight.view(1, 1, self.d_model).repeat(1, batch_size, 1)
            cls_mask = torch.zeros(batch_size, 1, dtype=final_mask.dtype, device=final_mask.device)
            final, final_mask = concat_padded_sequences(final, final_mask, cls, cls_mask)
        if self.final_proj is not None:
            if self.norm is None:
                raise AssertionError("final projection normalization was not initialized")
            final = self.norm(self.final_proj(final))
        if self.encode is not None:
            for layer in self.encode:
                final = activation_ckpt_wrapper(layer)(
                    tgt=final,
                    memory=sequence_image,
                    tgt_key_padding_mask=final_mask,
                    pos=sequence_pos,
                    act_ckpt_enable=self.training and self.use_act_ckpt,
                )
            if self.encode_norm is None:
                raise AssertionError("geometry transformer normalization was not initialized")
            final = self.encode_norm(final)
        if masks_embed is not None and masks_mask is not None:
            final, final_mask = concat_padded_sequences(final, final_mask, masks_embed, masks_mask)
        return final, final_mask
