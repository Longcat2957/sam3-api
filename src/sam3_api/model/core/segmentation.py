# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from the SAM 3 reference implementation pinned in models.lock.json.
# ruff: noqa: D107, E501

"""Pixel decoder and mask heads used by SAM 3 detector queries."""

from __future__ import annotations

import math
from typing import Any, cast

import torch
import torch.nn.functional as functional
import torch.utils.checkpoint as checkpoint
from torch import Tensor, nn

from .data import NestedTensor
from .model_misc import MLP


class LinearPresenceHead(nn.Sequential):
    """Legacy three-index presence head layout retained for checkpoint loading."""

    def __init__(self, d_model: int) -> None:
        super().__init__(nn.Identity(), nn.Identity(), nn.Linear(d_model, 1))

    def forward(  # type: ignore[override]
        self, hs: Tensor, prompt: Tensor, prompt_mask: Tensor
    ) -> Tensor:
        """Ignore prompt inputs; their presence preserves the scorer interface."""
        del prompt, prompt_mask
        return cast(nn.Linear, self[2]).forward(hs)


class MaskPredictor(nn.Module):
    """Project object queries and contract them with per-pixel embeddings."""

    def __init__(self, hidden_dim: int, mask_dim: int) -> None:
        super().__init__()
        self.mask_embed = MLP(hidden_dim, hidden_dim, mask_dim, 3)

    def forward(self, obj_queries: Tensor, pixel_embed: Tensor) -> Tensor:
        """Return masks for final-only or auxiliary decoder query tensors."""
        if obj_queries.ndim == 3:
            if pixel_embed.ndim == 3:
                return torch.einsum("bqc,chw->bqhw", self.mask_embed(obj_queries), pixel_embed)
            return torch.einsum("bqc,bchw->bqhw", self.mask_embed(obj_queries), pixel_embed)
        if pixel_embed.ndim == 3:
            return torch.einsum("lbqc,chw->lbqhw", self.mask_embed(obj_queries), pixel_embed)
        return torch.einsum("lbqc,bchw->lbqhw", self.mask_embed(obj_queries), pixel_embed)


class SegmentationHead(nn.Module):
    """Base detector segmentation head with a checkpoint-compatible pixel decoder."""

    def __init__(
        self,
        hidden_dim: int,
        upsampling_stages: int,
        use_encoder_inputs: bool = False,
        aux_masks: bool = False,
        no_dec: bool = False,
        pixel_decoder: PixelDecoder | None = None,
        act_ckpt: bool = False,
        shared_conv: bool = False,
        compile_mode_pixel_decoder: str | None = None,
    ) -> None:
        super().__init__()
        self.use_encoder_inputs = use_encoder_inputs
        self.aux_masks = aux_masks
        self.pixel_decoder: PixelDecoder = (
            PixelDecoder(
                hidden_dim,
                upsampling_stages,
                shared_conv=shared_conv,
                compile_mode=compile_mode_pixel_decoder,
            )
            if pixel_decoder is None
            else pixel_decoder
        )
        self.no_dec = no_dec
        self.mask_predictor: nn.Conv2d | MaskPredictor = (
            nn.Conv2d(hidden_dim, 1, kernel_size=3, stride=1, padding=1)
            if no_dec
            else MaskPredictor(hidden_dim, mask_dim=hidden_dim)
        )
        self.act_ckpt = act_ckpt
        self.instance_keys = ["pred_masks"]
        self._device: torch.device | None = None

    @property
    def device(self) -> torch.device:
        """Return the parameter device while invalidating stale cache after ``to``."""
        self._device = self._device or next(self.parameters()).device
        return self._device

    def to(self, *args: Any, **kwargs: Any) -> SegmentationHead:
        """Move the module and reset the cached device used by feature transfer."""
        self._device = None
        return super().to(*args, **kwargs)

    @staticmethod
    def _unwrap(feature: Tensor | NestedTensor) -> Tensor:
        """Support the lightweight nested feature container used by video paths."""
        return feature.tensors if isinstance(feature, NestedTensor) else feature

    def _embed_pixels(
        self,
        backbone_feats: list[Tensor | NestedTensor],
        image_ids: Tensor,
        encoder_hidden_states: Tensor | None,
    ) -> Tensor:
        feature_device = self._unwrap(backbone_feats[0]).device
        model_device = self.device
        ids = image_ids.to(feature_device)
        if self.use_encoder_inputs:
            if encoder_hidden_states is None:
                raise AssertionError("encoder hidden states are required")
            if self._unwrap(backbone_feats[0]).shape[0] > 1:
                visual = [self._unwrap(feature)[ids].to(model_device) for feature in backbone_feats]
            else:
                visual = [self._unwrap(feature).clone() for feature in backbone_feats]
            flattened_encoder = encoder_hidden_states.permute(1, 2, 0)
            spatial_dim = math.prod(self._unwrap(backbone_feats[-1]).shape[-2:])
            visual[-1] = flattened_encoder[..., :spatial_dim].reshape(
                -1, *self._unwrap(backbone_feats[-1]).shape[1:]
            )
            if self.act_ckpt:
                return cast(
                    Tensor, checkpoint.checkpoint(self.pixel_decoder, visual, use_reentrant=False)
                )
            return self.pixel_decoder.forward(visual)
        visual = [self._unwrap(feature).to(model_device) for feature in backbone_feats]
        embed = self.pixel_decoder.forward(visual)
        return embed.squeeze(0) if embed.shape[0] == 1 else embed[ids]

    def forward(
        self,
        backbone_feats: list[Tensor | NestedTensor],
        obj_queries: Tensor,
        image_ids: Tensor,
        encoder_hidden_states: Tensor | None = None,
        **_: Any,
    ) -> dict[str, Tensor | None]:
        """Produce detector mask logits from decoder queries."""
        if self.use_encoder_inputs and encoder_hidden_states is None:
            raise AssertionError("encoder hidden states are required")
        pixel_embed = self._embed_pixels(backbone_feats, image_ids, encoder_hidden_states)
        if self.no_dec:
            if not isinstance(self.mask_predictor, nn.Conv2d):
                raise AssertionError("no-decoder segmentation requires a Conv2d mask predictor")
            mask = self.mask_predictor.forward(pixel_embed)
        elif self.aux_masks:
            if not isinstance(self.mask_predictor, MaskPredictor):
                raise AssertionError("decoded segmentation requires a MaskPredictor")
            mask = self.mask_predictor.forward(obj_queries, pixel_embed)
        else:
            if not isinstance(self.mask_predictor, MaskPredictor):
                raise AssertionError("decoded segmentation requires a MaskPredictor")
            mask = self.mask_predictor.forward(obj_queries[-1], pixel_embed)
        return {"pred_masks": mask}


class PixelDecoder(nn.Module):
    """FPN-style upsampling decoder with checkpoint-stable convolution names."""

    def __init__(
        self,
        hidden_dim: int,
        num_upsampling_stages: int,
        interpolation_mode: str = "nearest",
        shared_conv: bool = False,
        compile_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_upsampling_stages = num_upsampling_stages
        self.interpolation_mode = interpolation_mode
        num_convs = 1 if shared_conv else num_upsampling_stages
        self.conv_layers = nn.ModuleList(
            [nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1) for _ in range(num_convs)]
        )
        self.norms = nn.ModuleList([nn.GroupNorm(8, hidden_dim) for _ in range(num_convs)])
        self.shared_conv = shared_conv
        self.out_dim: int = hidden_dim
        if compile_mode is not None:
            self.forward = torch.compile(  # type: ignore[method-assign]
                self.forward, mode=compile_mode, dynamic=True, fullgraph=True
            )
            torch._dynamo.config.optimize_ddp = False

    def forward(self, backbone_feats: list[Tensor]) -> Tensor:
        """Fuse high-to-low FPN tensors, assuming all have ``hidden_dim`` channels."""
        previous = backbone_feats[-1]
        for index, current in enumerate(backbone_feats[:-1][::-1]):
            previous = current + functional.interpolate(
                previous, size=current.shape[-2:], mode=self.interpolation_mode
            )
            layer_index = 0 if self.shared_conv else index
            conv = self.conv_layers[layer_index]
            norm = self.norms[layer_index]
            if not isinstance(conv, nn.Conv2d) or not isinstance(norm, nn.GroupNorm):
                raise AssertionError("pixel decoder contains an incompatible FPN module")
            previous = functional.relu(norm.forward(conv.forward(previous)))
        return previous


class UniversalSegmentationHead(SegmentationHead):
    """SAM 3 instance/semantic mask head with optional prompt cross-attention."""

    def __init__(
        self,
        hidden_dim: int,
        upsampling_stages: int,
        pixel_decoder: PixelDecoder,
        aux_masks: bool = False,
        no_dec: bool = False,
        act_ckpt: bool = False,
        presence_head: bool = False,
        dot_product_scorer: nn.Module | None = None,
        cross_attend_prompt: nn.Module | None = None,
        normalized_residual: bool = False,
    ) -> None:
        super().__init__(
            hidden_dim=hidden_dim,
            upsampling_stages=upsampling_stages,
            use_encoder_inputs=True,
            aux_masks=aux_masks,
            no_dec=no_dec,
            pixel_decoder=pixel_decoder,
            act_ckpt=act_ckpt,
        )
        self.d_model = hidden_dim
        if dot_product_scorer is not None and not presence_head:
            raise AssertionError("a dot-product scorer requires presence_head=True")
        self.presence_head: nn.Module | None = None
        if presence_head:
            self.presence_head = dot_product_scorer or LinearPresenceHead(hidden_dim)
        self.cross_attend_prompt = cross_attend_prompt
        self.normalized_residual = normalized_residual
        self.cross_attn_norm: nn.LayerNorm | None = None
        if cross_attend_prompt is not None:
            self.cross_attn_norm = nn.LayerNorm(hidden_dim)
        self.semantic_seg_head = nn.Conv2d(self.pixel_decoder.out_dim, 1, kernel_size=1)
        self.instance_seg_head = nn.Conv2d(self.pixel_decoder.out_dim, hidden_dim, kernel_size=1)

    def forward(
        self,
        backbone_feats: list[Tensor | NestedTensor],
        obj_queries: Tensor,
        image_ids: Tensor,
        encoder_hidden_states: Tensor | None = None,
        prompt: Tensor | None = None,
        prompt_mask: Tensor | None = None,
        **_: Any,
    ) -> dict[str, Tensor | None]:
        """Return masks, semantic logits, and optional decoder-presence logits."""
        if encoder_hidden_states is None:
            raise AssertionError("encoder hidden states are required")
        batch_size = encoder_hidden_states.shape[1]
        if self.cross_attend_prompt is not None:
            if prompt is None or prompt_mask is None:
                raise AssertionError(
                    "prompt tokens and mask are required for prompt cross-attention"
                )
            if self.cross_attn_norm is None:
                raise AssertionError("prompt cross-attention normalization was not initialized")
            normalized = self.cross_attn_norm(encoder_hidden_states)
            encoder_hidden_states = (
                normalized if self.normalized_residual else encoder_hidden_states
            ) + cast(
                tuple[Tensor, Tensor | None],
                self.cross_attend_prompt(
                    query=normalized, key=prompt, value=prompt, key_padding_mask=prompt_mask
                ),
            )[0]
        presence: Tensor | None = None
        if self.presence_head is not None:
            pooled = encoder_hidden_states.mean(0)
            if prompt is None or prompt_mask is None:
                raise AssertionError("presence scoring requires prompt tokens and mask")
            presence = (
                cast(
                    Tensor,
                    self.presence_head(
                        pooled.view(1, batch_size, 1, self.d_model),
                        prompt=prompt,
                        prompt_mask=prompt_mask,
                    ),
                )
                .squeeze(0)
                .squeeze(1)
            )
        pixel = self._embed_pixels(backbone_feats, image_ids, encoder_hidden_states)
        instance = self.instance_seg_head(pixel)
        if self.no_dec:
            if not isinstance(self.mask_predictor, nn.Conv2d):
                raise AssertionError("no-decoder segmentation requires a Conv2d mask predictor")
            masks = self.mask_predictor.forward(instance)
        elif self.aux_masks:
            if not isinstance(self.mask_predictor, MaskPredictor):
                raise AssertionError("decoded segmentation requires a MaskPredictor")
            masks = self.mask_predictor.forward(obj_queries, instance)
        else:
            if not isinstance(self.mask_predictor, MaskPredictor):
                raise AssertionError("decoded segmentation requires a MaskPredictor")
            masks = self.mask_predictor.forward(obj_queries[-1], instance)
        return {
            "pred_masks": masks,
            "semantic_seg": self.semantic_seg_head(pixel),
            "presence_logit": presence,
        }
