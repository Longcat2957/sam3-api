# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from the SAM 3 reference implementation pinned in models.lock.json.
# This module contains only the native PyTorch detector fusion encoder; optional
# xFormers/FA3 branches are deliberately not part of the reconstructed runtime.
# ruff: noqa: D102, D107, E501
# mypy: disable-error-code=override

"""Checkpoint-compatible visual-language transformer encoder blocks.

The detector consumes sequence-first image features (``HW, batch, channel``)
and prompt tokens.  ``TransformerEncoderFusion`` restores the feature maps,
performs prompt-to-image cross-attention, and returns the dictionary expected by
the SAM 3 detector decoder.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import Tensor, nn

from .act_ckpt import activation_ckpt_wrapper
from .model_misc import get_activation_fn, get_clones, get_valid_ratio


class TransformerEncoderLayer(nn.Module):
    """One pre/post-norm detector fusion layer with checkpoint-stable names."""

    def __init__(
        self,
        activation: str,
        cross_attention: nn.Module,
        d_model: int,
        dim_feedforward: int,
        dropout: float,
        pos_enc_at_attn: bool,
        pos_enc_at_cross_attn_keys: bool,
        pos_enc_at_cross_attn_queries: bool,
        pre_norm: bool,
        self_attention: nn.Module,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.dim_feedforward = dim_feedforward
        self.dropout_value = dropout
        self.self_attn = self_attention
        self.cross_attn_image = cross_attention
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation_str = activation
        self.activation = get_activation_fn(activation)
        self.pre_norm = pre_norm
        self.pos_enc_at_attn = pos_enc_at_attn
        self.pos_enc_at_cross_attn_queries = pos_enc_at_cross_attn_queries
        self.pos_enc_at_cross_attn_keys = pos_enc_at_cross_attn_keys
        self.layer_idx: int | None = None

    @staticmethod
    def _with_position(tensor: Tensor, position: Tensor | None, enabled: bool) -> Tensor:
        """Add an optional position tensor when the configured attention needs it."""
        if not enabled:
            return tensor
        if position is None:
            raise ValueError("configured positional attention requires a position tensor")
        return tensor + position

    def forward_post(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Tensor | None = None,
        memory_mask: Tensor | None = None,
        tgt_key_padding_mask: Tensor | None = None,
        memory_key_padding_mask: Tensor | None = None,
        pos: Tensor | None = None,
        query_pos: Tensor | None = None,
        **_: Any,
    ) -> Tensor:
        q = k = self._with_position(tgt, query_pos, self.pos_enc_at_attn)
        tgt2 = cast(
            tuple[Tensor, Tensor | None],
            self.self_attn(
                q, k, value=tgt, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask
            ),
        )[0]
        tgt = self.norm1(tgt + self.dropout1.forward(tgt2))
        tgt2 = cast(
            tuple[Tensor, Tensor | None],
            self.cross_attn_image(
                query=self._with_position(tgt, query_pos, self.pos_enc_at_cross_attn_queries),
                key=self._with_position(memory, pos, self.pos_enc_at_cross_attn_keys),
                value=memory,
                attn_mask=memory_mask,
                key_padding_mask=memory_key_padding_mask,
            ),
        )[0]
        tgt = self.norm2(tgt + self.dropout2.forward(tgt2))
        tgt2 = self.linear2(self.dropout.forward(self.activation(self.linear1(tgt))))
        return self.norm3.forward(tgt + self.dropout3.forward(tgt2))

    def forward_pre(
        self,
        tgt: Tensor,
        memory: Tensor,
        dac: bool = False,
        tgt_mask: Tensor | None = None,
        memory_mask: Tensor | None = None,
        tgt_key_padding_mask: Tensor | None = None,
        memory_key_padding_mask: Tensor | None = None,
        pos: Tensor | None = None,
        query_pos: Tensor | None = None,
    ) -> Tensor:
        if dac:
            if tgt.shape[0] % 2:
                raise AssertionError("DAC requires an even query count")
            other_tgt = tgt[tgt.shape[0] // 2 :]
            tgt = tgt[: tgt.shape[0] // 2]
        normalized = self.norm1(tgt)
        q = k = self._with_position(normalized, query_pos, self.pos_enc_at_attn)
        attended = cast(
            tuple[Tensor, Tensor | None],
            self.self_attn(
                q, k, value=normalized, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask
            ),
        )[0]
        tgt = tgt + self.dropout1.forward(attended)
        if dac:
            tgt = torch.cat((tgt, other_tgt), dim=0)
        normalized = self.norm2(tgt)
        attended = cast(
            tuple[Tensor, Tensor | None],
            self.cross_attn_image(
                query=self._with_position(
                    normalized, query_pos, self.pos_enc_at_cross_attn_queries
                ),
                key=self._with_position(memory, pos, self.pos_enc_at_cross_attn_keys),
                value=memory,
                attn_mask=memory_mask,
                key_padding_mask=memory_key_padding_mask,
            ),
        )[0]
        tgt = tgt + self.dropout2.forward(attended)
        normalized = self.norm3(tgt)
        return tgt + self.dropout3.forward(
            self.linear2(self.dropout.forward(self.activation(self.linear1(normalized))))
        )

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        dac: bool = False,
        tgt_mask: Tensor | None = None,
        memory_mask: Tensor | None = None,
        tgt_key_padding_mask: Tensor | None = None,
        memory_key_padding_mask: Tensor | None = None,
        pos: Tensor | None = None,
        query_pos: Tensor | None = None,
    ) -> Tensor:
        method = self.forward_pre if self.pre_norm else self.forward_post
        return method(
            tgt,
            memory,
            dac=dac,
            tgt_mask=tgt_mask,
            memory_mask=memory_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
            pos=pos,
            query_pos=query_pos,
        )


class TransformerEncoder(nn.Module):
    """Flattened multi-level feature encoder used under the detector fusion block."""

    def __init__(
        self,
        layer: nn.Module,
        num_layers: int,
        d_model: int,
        num_feature_levels: int,
        frozen: bool = False,
        use_act_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.layers = get_clones(layer, num_layers)
        self.num_layers = num_layers
        self.num_feature_levels = num_feature_levels
        self.level_embed: nn.Parameter | None = None
        if num_feature_levels > 1:
            self.level_embed = nn.Parameter(torch.Tensor(num_feature_levels, d_model))
        if frozen:
            for parameter in self.parameters():
                parameter.requires_grad_(False)
        self.use_act_checkpoint = use_act_checkpoint
        for index, cloned_layer in enumerate(self.layers):
            if not isinstance(cloned_layer, TransformerEncoderLayer):
                raise TypeError("detector encoder layer has an incompatible type")
            cloned_layer.layer_idx = index

    @staticmethod
    def get_reference_points(
        spatial_shapes: Tensor, valid_ratios: Tensor, device: torch.device
    ) -> Tensor:
        with torch.no_grad():
            references: list[Tensor] = []
            for level, shape in enumerate(spatial_shapes):
                height, width = int(shape[0]), int(shape[1])
                ref_y, ref_x = torch.meshgrid(
                    torch.linspace(0.5, height - 0.5, height, dtype=torch.float32, device=device),
                    torch.linspace(0.5, width - 0.5, width, dtype=torch.float32, device=device),
                    indexing="ij",
                )
                ref_y = ref_y.reshape(-1)[None] / (valid_ratios[:, None, level, 1] * height)
                ref_x = ref_x.reshape(-1)[None] / (valid_ratios[:, None, level, 0] * width)
                references.append(torch.stack((ref_x, ref_y), dim=-1))
            joined = torch.cat(references, dim=1)
            return joined[:, :, None] * valid_ratios[:, None]

    def _prepare_multilevel_features(
        self,
        srcs: list[Tensor],
        masks: list[Tensor | None] | None,
        pos_embeds: list[Tensor],
    ) -> tuple[Tensor, Tensor | None, Tensor, Tensor, Tensor, Tensor]:
        if len(srcs) != self.num_feature_levels:
            raise AssertionError("mismatch between expected and received feature levels")
        src_flatten: list[Tensor] = []
        mask_flatten: list[Tensor] = []
        pos_flatten: list[Tensor] = []
        spatial_shapes: list[tuple[int, int]] = []
        has_mask = masks is not None and masks[0] is not None
        effective_masks = masks if masks is not None else [None] * len(srcs)
        for level, (src, mask, pos_embed) in enumerate(
            zip(srcs, effective_masks, pos_embeds, strict=True)
        ):
            batch_size, _, height, width = src.shape
            del batch_size
            spatial_shapes.append((height, width))
            flat_src = src.flatten(2).transpose(1, 2)
            flat_pos = pos_embed.flatten(2).transpose(1, 2)
            if self.level_embed is not None:
                flat_pos = flat_pos + self.level_embed[level].view(1, 1, -1)
            src_flatten.append(flat_src)
            pos_flatten.append(flat_pos)
            if has_mask:
                if mask is None:
                    raise AssertionError("all levels require masks when first level has one")
                mask_flatten.append(mask.flatten(1))
        sources = torch.cat(src_flatten, dim=1)
        padding = torch.cat(mask_flatten, dim=1) if has_mask else None
        positions = torch.cat(pos_flatten, dim=1)
        shapes = torch.tensor(spatial_shapes, dtype=torch.long, device=sources.device)
        starts = torch.cat((shapes.new_zeros((1,)), shapes.prod(1).cumsum(0)[:-1]))
        if has_mask:
            valid = torch.stack(
                [get_valid_ratio(mask) for mask in effective_masks if mask is not None], dim=1
            )
        else:
            valid = torch.ones(
                (sources.shape[0], self.num_feature_levels, 2), device=sources.device
            )
        return sources, padding, positions, starts, valid, shapes

    def forward(
        self,
        src: list[Tensor],
        src_key_padding_masks: list[Tensor | None] | None = None,
        pos: list[Tensor] | None = None,
        prompt: Tensor | None = None,
        prompt_key_padding_mask: Tensor | None = None,
        encoder_extra_kwargs: dict[str, Any] | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor, Tensor, Tensor, Tensor]:
        if len(src) != self.num_feature_levels:
            raise AssertionError("must be equal to num_feature_levels")
        if pos is None:
            raise ValueError("SAM 3 detector encoder requires positional embeddings")
        if prompt is None:
            raise ValueError("SAM 3 detector encoder requires prompt tokens")
        sources, padding, positions, starts, valid, shapes = self._prepare_multilevel_features(
            src, src_key_padding_masks, pos
        )
        _ = self.get_reference_points(shapes, valid, device=sources.device)
        output = sources
        for layer in self.layers:
            if not isinstance(layer, TransformerEncoderLayer):
                raise TypeError("detector encoder layer has an incompatible type")
            kwargs: dict[str, Any] = {
                "memory": prompt,
                "memory_key_padding_mask": prompt_key_padding_mask,
                "query_pos": positions,
                "tgt": output,
                "tgt_key_padding_mask": padding,
            }
            if encoder_extra_kwargs is not None:
                kwargs.update(encoder_extra_kwargs)
            output = activation_ckpt_wrapper(layer)(
                **kwargs, act_ckpt_enable=self.training and self.use_act_checkpoint
            )
        return (
            output.transpose(0, 1),
            padding.transpose(0, 1) if padding is not None else None,
            positions.transpose(0, 1),
            starts,
            shapes,
            valid,
        )


class TransformerEncoderFusion(TransformerEncoder):
    """Detector encoder that fuses language prompt tokens into visual features."""

    def __init__(
        self,
        layer: nn.Module,
        num_layers: int,
        d_model: int,
        num_feature_levels: int,
        add_pooled_text_to_img_feat: bool = True,
        pool_text_with_mask: bool = False,
        compile_mode: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(layer, num_layers, d_model, num_feature_levels, **kwargs)
        self.add_pooled_text_to_img_feat = add_pooled_text_to_img_feat
        self.text_pooling_proj: nn.Linear | None = None
        if self.add_pooled_text_to_img_feat:
            self.text_pooling_proj = nn.Linear(d_model, d_model)
        self.pool_text_with_mask = pool_text_with_mask
        if compile_mode is not None:
            self.forward = torch.compile(self.forward, mode=compile_mode, fullgraph=True)  # type: ignore[method-assign]

    @staticmethod
    def get_reference_points(
        spatial_shapes: Tensor, valid_ratios: Tensor, device: torch.device
    ) -> None:
        del spatial_shapes, valid_ratios, device
        return None

    def forward(
        self,
        src: list[Tensor],
        prompt: Tensor,
        src_key_padding_mask: list[Tensor | None] | None = None,
        src_pos: list[Tensor] | None = None,
        prompt_key_padding_mask: Tensor | None = None,
        prompt_pos: Tensor | None = None,
        feat_sizes: list[tuple[int, int]] | None = None,
        encoder_extra_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Tensor | None]:
        del prompt_pos
        if src_pos is None:
            raise ValueError("SAM 3 fusion encoder requires source positional embeddings")
        batch_size = src[0].shape[1]
        if feat_sizes is not None:
            if len(feat_sizes) != len(src):
                raise AssertionError("feature-size count must match source levels")
            masks = src_key_padding_mask or [None] * len(src)
            restored_src: list[Tensor] = []
            restored_pos: list[Tensor] = []
            restored_masks: list[Tensor | None] = []
            for feature, feature_pos, mask, (height, width) in zip(
                src, src_pos, masks, feat_sizes, strict=True
            ):
                restored_src.append(
                    feature.reshape(height, width, batch_size, -1).permute(2, 3, 0, 1)
                )
                restored_pos.append(
                    feature_pos.reshape(height, width, batch_size, -1).permute(2, 3, 0, 1)
                )
                restored_masks.append(
                    mask.reshape(height, width, batch_size).permute(2, 0, 1)
                    if mask is not None
                    else None
                )
            src, src_pos, src_key_padding_mask = restored_src, restored_pos, restored_masks
        elif any(feature.dim() != 4 for feature in src):
            raise AssertionError("expected list of (batch, channel, height, width) tensors")
        if self.add_pooled_text_to_img_feat:
            if self.text_pooling_proj is None:
                raise AssertionError("text pooling projection was not initialized")
            pooled = pool_text_feat(prompt, prompt_key_padding_mask, self.pool_text_with_mask)
            pooled = self.text_pooling_proj(pooled)[..., None, None]
            src = [feature + pooled for feature in src]
        output, padding, positions, starts, shapes, valid = super().forward(
            src,
            src_key_padding_masks=src_key_padding_mask,
            pos=src_pos,
            prompt=prompt.transpose(0, 1),
            prompt_key_padding_mask=prompt_key_padding_mask,
            encoder_extra_kwargs=encoder_extra_kwargs,
        )
        return {
            "memory": output,
            "padding_mask": padding,
            "pos_embed": positions,
            "memory_text": prompt,
            "level_start_index": starts,
            "spatial_shapes": shapes,
            "valid_ratios": valid,
        }


def pool_text_feat(prompt: Tensor, prompt_mask: Tensor | None, pool_with_mask: bool) -> Tensor:
    """Mean-pool sequence-first prompt tokens using SAM 3 mask semantics."""
    if not pool_with_mask:
        return prompt.mean(dim=0)
    if prompt_mask is None or prompt_mask.dim() != 2:
        raise AssertionError("masked text pooling requires a (batch, sequence) mask")
    valid = (~prompt_mask).float().permute(1, 0)[..., None]
    count = torch.clamp(valid.sum(dim=0), min=1.0)
    return (prompt * valid).sum(dim=0) / count
