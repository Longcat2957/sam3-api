# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from the SAM 3 reference implementation pinned in models.lock.json.
# Accelerator-only FA3/xFormers paths are intentionally replaced by native
# PyTorch attention so this module has no runtime dependency on sam3.
# ruff: noqa: D102, D107, E501

"""Checkpoint-compatible transformer decoder blocks for SAM 3.

Detector tensors use the sequence-first layout (tokens, batch, channels).
The detector decoder iteratively refines object queries and their reference
boxes.  Tracker-oriented layers are defined below the detector classes so that
the future video graph can use the same self-contained module.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any, cast

import torch
import torch.nn.functional as functional
from torch import Tensor, nn
from torchvision.ops import RoIAlign  # type: ignore[import-untyped]

from .act_ckpt import activation_ckpt_wrapper
from .box_ops import box_cxcywh_to_xyxy
from .model_misc import (
    MLP,
    gen_sineembed_for_position,
    get_activation_fn,
    get_clones,
    inverse_sigmoid,
)
from .rope import apply_rotary_enc, apply_rotary_enc_real, compute_axial_cis


class TransformerDecoderLayer(nn.Module):
    """One detector query-refinement layer with upstream checkpoint names."""

    def __init__(
        self,
        activation: str,
        d_model: int,
        dim_feedforward: int,
        dropout: float,
        cross_attention: nn.Module,
        n_heads: int,
        use_text_cross_attention: bool = False,
    ) -> None:
        super().__init__()
        self.cross_attn = cross_attention
        self.dropout1: nn.Module = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.norm1 = nn.LayerNorm(d_model)

        self.use_text_cross_attention = use_text_cross_attention
        self.ca_text: nn.MultiheadAttention | None = None
        self.catext_dropout: nn.Module | None = None
        self.catext_norm: nn.LayerNorm | None = None
        if use_text_cross_attention:
            self.ca_text = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
            self.catext_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            self.catext_norm = nn.LayerNorm(d_model)

        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout2: nn.Module = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.activation = get_activation_fn(activation)
        self.dropout3: nn.Module = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout4: nn.Module = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.norm3 = nn.LayerNorm(d_model)
        self.layer_idx: int | None = None

    @staticmethod
    def with_pos_embed(tensor: Tensor, pos: Tensor | None) -> Tensor:
        """Add positions only when they are present."""
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt: Tensor) -> Tensor:
        """Run the float32 feed-forward branch used by the reference model."""
        with torch.amp.autocast(device_type="cuda", enabled=False):  # type: ignore[attr-defined]
            update = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
        return self.norm3.forward(tgt + self.dropout4(update))

    def forward(
        self,
        tgt: Tensor | None,
        tgt_query_pos: Tensor | None = None,
        tgt_query_sine_embed: Tensor | None = None,
        tgt_key_padding_mask: Tensor | None = None,
        tgt_reference_points: Tensor | None = None,
        memory_text: Tensor | None = None,
        text_attention_mask: Tensor | None = None,
        memory: Tensor | None = None,
        memory_key_padding_mask: Tensor | None = None,
        memory_level_start_index: Tensor | None = None,
        memory_spatial_shapes: Tensor | None = None,
        memory_pos: Tensor | None = None,
        self_attn_mask: Tensor | None = None,
        cross_attn_mask: Tensor | None = None,
        dac: bool = False,
        dac_use_selfatt_ln: bool = True,
        presence_token: Tensor | None = None,
        identity: float = 0.0,
        **_: Any,
    ) -> tuple[Tensor, Tensor | None]:
        """Refine object queries and return a separate presence token when used."""
        del tgt_query_sine_embed, tgt_key_padding_mask, tgt_reference_points
        del memory_level_start_index, memory_spatial_shapes, identity
        if tgt is None or memory is None:
            raise ValueError("detector decoder layer requires target and image memory")

        tgt_query_pos_o2o: Tensor | None
        if dac:
            if tgt.shape[0] % 2:
                raise AssertionError("DAC requires an even number of query tokens")
            number_of_o2o = tgt.shape[0] // 2
            tgt_o2o = tgt[:number_of_o2o]
            if tgt_query_pos is None:
                raise AssertionError("DAC self-attention requires query positions")
            tgt_query_pos_o2o = tgt_query_pos[:number_of_o2o]
            tgt_o2m = tgt[number_of_o2o:]
        else:
            tgt_o2o = tgt
            tgt_query_pos_o2o = tgt_query_pos

        if presence_token is not None:
            tgt_o2o = torch.cat((presence_token, tgt_o2o), dim=0)
            zero_position = torch.zeros_like(presence_token)
            if tgt_query_pos_o2o is None:
                tgt_query_pos_o2o = zero_position
                tgt_query_pos = zero_position
            else:
                tgt_query_pos_o2o = torch.cat((zero_position, tgt_query_pos_o2o), dim=0)
                if tgt_query_pos is not None:
                    tgt_query_pos = torch.cat((zero_position, tgt_query_pos), dim=0)

        query = key = self.with_pos_embed(tgt_o2o, tgt_query_pos_o2o)
        self_attended = self.self_attn(query, key, tgt_o2o, attn_mask=self_attn_mask)[0]
        tgt_o2o = tgt_o2o + self.dropout2(self_attended)
        if dac:
            if not dac_use_selfatt_ln:
                tgt_o2o = self.norm2(tgt_o2o)
            tgt = torch.cat((tgt_o2o, tgt_o2m), dim=0)
            if dac_use_selfatt_ln:
                tgt = self.norm2(tgt)
        else:
            tgt = self.norm2(tgt_o2o)

        if self.use_text_cross_attention:
            if self.ca_text is None or self.catext_dropout is None or self.catext_norm is None:
                raise AssertionError("text cross-attention modules were not initialized")
            if memory_text is None:
                raise ValueError("text cross-attention requires memory_text")
            text_attended = self.ca_text(
                self.with_pos_embed(tgt, tgt_query_pos),
                memory_text,
                memory_text,
                key_padding_mask=text_attention_mask,
            )[0]
            tgt = self.catext_norm(tgt + self.catext_dropout(text_attended))

        # The relative box bias has one row per object query.  The extra
        # presence query is intentionally un-biased.
        if presence_token is not None and cross_attn_mask is not None:
            presence_mask = torch.zeros_like(cross_attn_mask[:, :1, :])
            cross_attn_mask = torch.cat((presence_mask, cross_attn_mask), dim=1)

        cross_attended = self.cross_attn(
            query=self.with_pos_embed(tgt, tgt_query_pos),
            key=self.with_pos_embed(memory, memory_pos),
            value=memory,
            attn_mask=cross_attn_mask,
            key_padding_mask=(
                memory_key_padding_mask.transpose(0, 1)
                if memory_key_padding_mask is not None
                else None
            ),
        )[0]
        tgt = self.norm1(tgt + self.dropout1(cross_attended))
        tgt = self.forward_ffn(tgt)

        presence_token_out: Tensor | None = None
        if presence_token is not None:
            presence_token_out = tgt[:1]
            tgt = tgt[1:]
        return tgt, presence_token_out


class TransformerDecoder(nn.Module):
    """SAM 3 detector decoder with iterative box refinement."""

    def __init__(
        self,
        d_model: int,
        frozen: bool,
        interaction_layer: nn.Module | None,
        layer: nn.Module,
        num_layers: int,
        num_queries: int,
        return_intermediate: bool,
        box_refine: bool = False,
        num_o2m_queries: int = 0,
        dac: bool = False,
        boxRPB: str = "none",
        instance_query: bool = False,
        num_instances: int = 1,
        dac_use_selfatt_ln: bool = True,
        use_act_checkpoint: bool = False,
        compile_mode: str | None = None,
        presence_token: bool = False,
        clamp_presence_logits: bool = True,
        clamp_presence_logit_max_val: float = 10.0,
        use_normed_output_consistently: bool = True,
        separate_box_head_instance: bool = False,
        separate_norm_instance: bool = False,
        resolution: int | None = None,
        stride: int | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.layers = get_clones(layer, num_layers)
        self.fine_layers: nn.ModuleList | list[None] = (
            get_clones(interaction_layer, num_layers)
            if interaction_layer is not None
            else [None] * num_layers
        )
        self.num_layers = num_layers
        self.num_queries = num_queries
        self.dac = dac
        if dac:
            self.num_o2m_queries = num_queries
            total_num_queries = num_queries
        else:
            self.num_o2m_queries = num_o2m_queries
            total_num_queries = num_queries + num_o2m_queries
        self.norm = nn.LayerNorm(d_model)
        self.return_intermediate = return_intermediate
        self.bbox_embed = MLP(d_model, d_model, 4, 3)
        self.query_embed = nn.Embedding(total_num_queries, d_model)
        self.instance_query_embed: nn.Embedding | None = None
        self.instance_query_reference_points: nn.Embedding | None = None
        self.instance_reference_points: nn.Embedding | None = None
        self.use_instance_query = instance_query
        self.num_instances = num_instances
        self.use_normed_output_consistently = use_normed_output_consistently
        self.instance_norm: nn.LayerNorm | None = (
            nn.LayerNorm(d_model) if separate_norm_instance else None
        )
        self.instance_bbox_embed: MLP | None = (
            MLP(d_model, d_model, 4, 3) if separate_box_head_instance else None
        )
        if instance_query:
            self.instance_query_embed = nn.Embedding(num_instances, d_model)

        self.box_refine = box_refine
        self.reference_points: nn.Embedding | None = None
        if box_refine:
            last_box_layer = self.bbox_embed.layers[-1]
            if not isinstance(last_box_layer, nn.Linear):
                raise AssertionError("box head must end in a linear layer")
            nn.init.constant_(last_box_layer.weight.data, 0)
            nn.init.constant_(last_box_layer.bias.data, 0)
            self.reference_points = nn.Embedding(num_queries, 4)
            if instance_query:
                self.instance_reference_points = nn.Embedding(num_instances, 4)

        if boxRPB not in {"none", "log", "linear", "both"}:
            raise ValueError("boxRPB must be one of none/log/linear/both")
        self.boxRPB = boxRPB
        self.boxRPB_embed_x: MLP | None = None
        self.boxRPB_embed_y: MLP | None = None
        self.compilable_cord_cache: tuple[Tensor, Tensor] | None = None
        self.compilable_stored_size: tuple[int, int] | None = None
        self.coord_cache: dict[tuple[int, int], tuple[Tensor, Tensor]] = {}
        if boxRPB != "none":
            first_layer = self.layers[0]
            attention = getattr(first_layer, "cross_attn_image", None)
            if attention is None:
                attention = getattr(first_layer, "cross_attn", None)
            number_of_heads = getattr(attention, "num_heads", None)
            if not isinstance(number_of_heads, int):
                raise TypeError("boxRPB requires a multi-head cross-attention module")
            number_of_inputs = 4 if boxRPB == "both" else 2
            self.boxRPB_embed_x = MLP(number_of_inputs, d_model, number_of_heads, 2)
            self.boxRPB_embed_y = MLP(number_of_inputs, d_model, number_of_heads, 2)
            if resolution is not None and stride is not None:
                feature_size = resolution // stride
                # The upstream eagerly used CUDA here.  A CPU cache makes
                # construction safe before device selection and moves on demand.
                self.compilable_cord_cache = self._get_coords(feature_size, feature_size, None)
                self.compilable_stored_size = (feature_size, feature_size)

        self.roi_pooler: RoIAlign | None = (
            RoIAlign(output_size=7, spatial_scale=1, sampling_ratio=-1, aligned=True)
            if interaction_layer is not None
            else None
        )
        if frozen:
            for parameter in self.parameters():
                parameter.requires_grad_(False)

        self.presence_token: nn.Embedding | None = None
        self.clamp_presence_logits = clamp_presence_logits
        self.clamp_presence_logit_max_val = clamp_presence_logit_max_val
        self.presence_token_head: MLP | None = None
        self.presence_token_out_norm: nn.LayerNorm | None = None
        if presence_token:
            self.presence_token = nn.Embedding(1, d_model)
            self.presence_token_head = MLP(d_model, d_model, 1, 3)
            self.presence_token_out_norm = nn.LayerNorm(d_model)

        self.ref_point_head = MLP(2 * self.d_model, self.d_model, self.d_model, 2)
        self.dac_use_selfatt_ln = dac_use_selfatt_ln
        self.use_act_checkpoint = use_act_checkpoint
        nn.init.normal_(self.query_embed.weight.data)
        if self.instance_query_embed is not None:
            nn.init.normal_(self.instance_query_embed.weight.data)

        if self.roi_pooler is not None:
            raise NotImplementedError("ROI interaction layers are not part of the SAM 3 profile")
        if not self.return_intermediate:
            raise NotImplementedError("SAM 3 requires intermediate decoder outputs")
        if not self.box_refine:
            raise NotImplementedError("SAM 3 requires iterative box refinement")
        self.compile_mode = compile_mode
        self.compiled = False
        for layer_index, decoder_layer in enumerate(self.layers):
            if not isinstance(decoder_layer, TransformerDecoderLayer):
                raise TypeError("detector decoder layer has an incompatible type")
            decoder_layer.layer_idx = layer_index

    @staticmethod
    def _get_coords(
        height: int, width: int, device: torch.device | str | None
    ) -> tuple[Tensor, Tensor]:
        """Return normalized feature-grid axes for relative box bias."""
        coords_h = torch.arange(0, height, device=device, dtype=torch.float32) / height
        coords_w = torch.arange(0, width, device=device, dtype=torch.float32) / width
        return coords_h, coords_w

    def _get_rpb_matrix(self, reference_boxes: Tensor, feat_size: tuple[int, int]) -> Tensor:
        """Create per-head query-to-pixel relative-position attention biases."""
        if self.boxRPB_embed_x is None or self.boxRPB_embed_y is None:
            raise AssertionError("relative-position bias is disabled")
        height, width = feat_size
        boxes_xyxy = box_cxcywh_to_xyxy(reference_boxes).transpose(0, 1)
        batch_size, number_of_queries, _ = boxes_xyxy.shape
        if self.compilable_cord_cache is None:
            self.compilable_cord_cache = self._get_coords(height, width, reference_boxes.device)
            self.compilable_stored_size = (height, width)

        if torch.compiler.is_dynamo_compiling() or self.compilable_stored_size == (height, width):
            coords_h, coords_w = self.compilable_cord_cache
            coords_h, coords_w = (
                coords_h.to(reference_boxes.device),
                coords_w.to(reference_boxes.device),
            )
        else:
            if (height, width) not in self.coord_cache:
                self.coord_cache[(height, width)] = self._get_coords(
                    height, width, reference_boxes.device
                )
            coords_h, coords_w = self.coord_cache[(height, width)]

        deltas_y = coords_h.view(1, -1, 1) - boxes_xyxy.reshape(-1, 1, 4)[:, :, 1:4:2]
        deltas_y = deltas_y.view(batch_size, number_of_queries, -1, 2)
        deltas_x = coords_w.view(1, -1, 1) - boxes_xyxy.reshape(-1, 1, 4)[:, :, 0:3:2]
        deltas_x = deltas_x.view(batch_size, number_of_queries, -1, 2)
        if self.boxRPB in {"log", "both"}:
            log_scale = math.log2(8)
            deltas_x_log = torch.sign(deltas_x * 8) * torch.log2(torch.abs(deltas_x * 8) + 1.0)
            deltas_y_log = torch.sign(deltas_y * 8) * torch.log2(torch.abs(deltas_y * 8) + 1.0)
            deltas_x_log = deltas_x_log / log_scale
            deltas_y_log = deltas_y_log / log_scale
            if self.boxRPB == "log":
                deltas_x, deltas_y = deltas_x_log, deltas_y_log
            else:
                deltas_x = torch.cat((deltas_x, deltas_x_log), dim=-1)
                deltas_y = torch.cat((deltas_y, deltas_y_log), dim=-1)

        deltas_x = activation_ckpt_wrapper(self.boxRPB_embed_x)(
            x=deltas_x, act_ckpt_enable=self.training and self.use_act_checkpoint
        )
        deltas_y = activation_ckpt_wrapper(self.boxRPB_embed_y)(
            x=deltas_y, act_ckpt_enable=self.training and self.use_act_checkpoint
        )
        return (
            (deltas_y.unsqueeze(3) + deltas_x.unsqueeze(2))
            .flatten(2, 3)
            .permute(0, 3, 1, 2)
            .contiguous()
        )

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Tensor | None = None,
        memory_mask: Tensor | None = None,
        tgt_key_padding_mask: Tensor | None = None,
        memory_key_padding_mask: Tensor | None = None,
        pos: Tensor | None = None,
        reference_boxes: Tensor | None = None,
        level_start_index: Tensor | None = None,
        spatial_shapes: Tensor | None = None,
        valid_ratios: Tensor | None = None,
        memory_text: Tensor | None = None,
        text_attention_mask: Tensor | None = None,
        apply_dac: bool | None = None,
        is_instance_prompt: bool = False,
        decoder_extra_kwargs: dict[str, Any] | None = None,
        obj_roi_memory_feat: Tensor | None = None,
        obj_roi_memory_mask: Tensor | None = None,
        box_head_trk: nn.Module | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
        """Return layerwise states, refined boxes, presence logits, and features."""
        del obj_roi_memory_feat, obj_roi_memory_mask
        if memory_mask is not None and self.boxRPB != "none":
            raise AssertionError("memory_mask and boxRPB cannot be combined")
        if valid_ratios is None:
            raise ValueError("SAM 3 box refinement requires valid_ratios")

        apply_dac = self.dac if apply_dac is None else apply_dac
        if apply_dac:
            expected_queries = (
                self.instance_query_embed.num_embeddings
                if self.use_instance_query and self.instance_query_embed is not None
                else self.num_queries
            )
            if tgt.shape[0] != expected_queries:
                raise AssertionError("DAC input has an unexpected number of queries")
            tgt = tgt.repeat(2, 1, 1)
            if reference_boxes is not None:
                if reference_boxes.shape[0] != expected_queries:
                    raise AssertionError("DAC reference boxes have an unexpected query count")
                reference_boxes = reference_boxes.repeat(2, 1, 1)

        batch_size = tgt.shape[1]
        if self.reference_points is None:
            raise AssertionError("box refinement requires reference-point embeddings")
        if reference_boxes is None:
            reference_boxes = self.reference_points.weight.unsqueeze(1)
            reference_boxes = (
                reference_boxes.repeat(2, batch_size, 1)
                if apply_dac
                else reference_boxes.repeat(1, batch_size, 1)
            ).sigmoid()
        intermediate: list[Tensor] = []
        intermediate_ref_boxes: list[Tensor] = [reference_boxes]
        intermediate_presence_logits: list[Tensor] = []
        presence_features: Tensor | None = None
        output = tgt
        presence_out: Tensor | None = None
        if self.presence_token is not None and not is_instance_prompt:
            presence_out = self.presence_token.weight[None].expand(1, batch_size, -1)

        box_head: nn.Module = (
            self.instance_bbox_embed
            if is_instance_prompt and self.instance_bbox_embed is not None
            else self.bbox_embed
        )
        output_norm: nn.Module = (
            self.instance_norm
            if is_instance_prompt and self.instance_norm is not None
            else self.norm
        )

        for layer_index, decoder_layer in enumerate(self.layers):
            reference_points_input = (
                reference_boxes[:, :, None]
                * torch.cat((valid_ratios, valid_ratios), dim=-1)[None, :]
            )
            query_sine_embed = gen_sineembed_for_position(
                reference_points_input[:, :, 0, :], self.d_model
            )
            query_pos = self.ref_point_head(query_sine_embed)
            layer_memory_mask = memory_mask
            if self.boxRPB != "none":
                if spatial_shapes is None or spatial_shapes.shape[0] != 1:
                    raise ValueError("boxRPB requires one spatial feature level")
                layer_memory_mask = self._get_rpb_matrix(
                    reference_boxes, (int(spatial_shapes[0, 0]), int(spatial_shapes[0, 1]))
                ).flatten(0, 1)

            output, presence_out = activation_ckpt_wrapper(decoder_layer)(
                tgt=output,
                tgt_query_pos=query_pos,
                tgt_query_sine_embed=query_sine_embed,
                tgt_key_padding_mask=tgt_key_padding_mask,
                tgt_reference_points=reference_points_input,
                memory_text=memory_text,
                text_attention_mask=text_attention_mask,
                memory=memory,
                memory_key_padding_mask=memory_key_padding_mask,
                memory_level_start_index=level_start_index,
                memory_spatial_shapes=spatial_shapes,
                memory_pos=pos,
                self_attn_mask=tgt_mask,
                cross_attn_mask=layer_memory_mask,
                dac=apply_dac,
                dac_use_selfatt_ln=self.dac_use_selfatt_ln,
                presence_token=presence_out,
                **(decoder_extra_kwargs or {}),
                act_ckpt_enable=self.training and self.use_act_checkpoint,
            )

            reference_before_sigmoid = inverse_sigmoid(reference_boxes)
            if box_head_trk is None:
                box_input = output_norm(output) if self.use_normed_output_consistently else output
                delta = box_head(box_input)
            else:
                if decoder_extra_kwargs is None or "Q_det" not in decoder_extra_kwargs:
                    raise ValueError("tracking box head requires decoder_extra_kwargs['Q_det']")
                number_of_detection_queries = int(decoder_extra_kwargs["Q_det"])
                if output.size(0) < number_of_detection_queries:
                    raise AssertionError("tracking query partition exceeds decoder output")
                delta = torch.cat(
                    (
                        self.bbox_embed(output[:number_of_detection_queries]),
                        box_head_trk(output[number_of_detection_queries:]),
                    ),
                    dim=0,
                )
            new_reference_points = (delta + reference_before_sigmoid).sigmoid()
            reference_boxes = new_reference_points.detach()
            if layer_index != self.num_layers - 1:
                intermediate_ref_boxes.append(new_reference_points)
            intermediate.append(output_norm(output))

            if self.presence_token is not None and not is_instance_prompt:
                if (
                    presence_out is None
                    or self.presence_token_head is None
                    or self.presence_token_out_norm is None
                ):
                    raise AssertionError("presence-token modules were not initialized")
                logits = self.presence_token_head(
                    self.presence_token_out_norm(presence_out)
                ).squeeze(-1)
                if self.clamp_presence_logits:
                    logits.clamp_(
                        min=-self.clamp_presence_logit_max_val,
                        max=self.clamp_presence_logit_max_val,
                    )
                intermediate_presence_logits.append(logits)
                presence_features = presence_out.clone()

        if not self.compiled and self.compile_mode is not None:
            self.forward = torch.compile(  # type: ignore[method-assign]
                self.forward, mode=self.compile_mode, fullgraph=True
            )
            self.compiled = True
        return (
            torch.stack(intermediate),
            torch.stack(intermediate_ref_boxes),
            torch.stack(intermediate_presence_logits)
            if self.presence_token is not None and not is_instance_prompt
            else None,
            presence_features,
        )


class TransformerEncoderCrossAttention(nn.Module):
    """Stack tracker cross-attention layers with a stable state-dict layout."""

    def __init__(
        self,
        d_model: int,
        frozen: bool,
        pos_enc_at_input: bool,
        layer: nn.Module,
        num_layers: int,
        use_act_checkpoint: bool = False,
        batch_first: bool = False,
        remove_cross_attention_layers: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.layers = get_clones(layer, num_layers)
        self.num_layers = num_layers
        self.norm = nn.LayerNorm(d_model)
        self.pos_enc_at_input = pos_enc_at_input
        self.use_act_checkpoint = use_act_checkpoint
        if frozen:
            for parameter in self.parameters():
                parameter.requires_grad_(False)
        self.batch_first = batch_first
        self.remove_cross_attention_layers = [False] * self.num_layers
        if remove_cross_attention_layers is not None:
            for layer_index in remove_cross_attention_layers:
                self.remove_cross_attention_layers[layer_index] = True
        if len(self.remove_cross_attention_layers) != len(self.layers):
            raise AssertionError("cross-attention removal mask must match layer count")
        for layer_index, remove_cross_attention in enumerate(self.remove_cross_attention_layers):
            if remove_cross_attention:
                decoder_layer = self.layers[layer_index]
                if not isinstance(decoder_layer, TransformerDecoderLayerv1):
                    raise TypeError("tracker layer cannot remove cross-attention")
                decoder_layer.cross_attn_image = None
                decoder_layer.norm2 = None
                decoder_layer.dropout2 = None

    def forward(
        self,
        src: Tensor | list[Tensor],
        prompt: Tensor,
        src_mask: Tensor | None = None,
        prompt_mask: Tensor | None = None,
        src_key_padding_mask: Tensor | list[Tensor | None] | None = None,
        prompt_key_padding_mask: Tensor | None = None,
        src_pos: Tensor | list[Tensor] | None = None,
        prompt_pos: Tensor | None = None,
        feat_sizes: list[tuple[int, int]] | None = None,
        num_obj_ptr_tokens: int = 0,
    ) -> dict[str, Tensor | None]:
        """Fuse source tokens with tracker memory/prompt tokens."""
        del feat_sizes
        if isinstance(src, list):
            if (
                not isinstance(src_key_padding_mask, list)
                or not isinstance(src_pos, list)
                or len(src) != 1
                or len(src_key_padding_mask) != 1
                or len(src_pos) != 1
            ):
                raise AssertionError("list-form tracker inputs require one aligned feature level")
            src, src_key_padding_mask, src_pos = src[0], src_key_padding_mask[0], src_pos[0]
        if not isinstance(src, Tensor):
            raise TypeError("tracker source must be a tensor")
        if src.shape[1] != prompt.shape[1]:
            raise AssertionError("tracker source and prompt batch sizes must match")
        if src_pos is not None and not isinstance(src_pos, Tensor):
            raise TypeError("tracker source position must be a tensor")
        if src_key_padding_mask is not None and not isinstance(src_key_padding_mask, Tensor):
            raise TypeError("tracker source padding mask must be a tensor")

        output = src + 0.1 * src_pos if self.pos_enc_at_input and src_pos is not None else src
        if self.batch_first:
            if src_pos is None or prompt_pos is None:
                raise ValueError("batch-first tracker layers require source and prompt positions")
            output, src_pos = output.transpose(0, 1), src_pos.transpose(0, 1)
            prompt, prompt_pos = prompt.transpose(0, 1), prompt_pos.transpose(0, 1)

        normed_output = output
        for decoder_layer in self.layers:
            rope_kwargs: dict[str, Any] = {}
            if (
                num_obj_ptr_tokens > 0
                and getattr(decoder_layer, "cross_attn_image", None) is not None
            ):
                rope_kwargs["num_k_exclude_rope"] = num_obj_ptr_tokens
            output = activation_ckpt_wrapper(decoder_layer)(
                tgt=output,
                memory=prompt,
                tgt_mask=src_mask,
                memory_mask=prompt_mask,
                tgt_key_padding_mask=src_key_padding_mask,
                memory_key_padding_mask=prompt_key_padding_mask,
                pos=prompt_pos,
                query_pos=src_pos,
                dac=False,
                attn_bias=None,
                act_ckpt_enable=self.training and self.use_act_checkpoint,
                **rope_kwargs,
            )
            normed_output = self.norm(output)

        if self.batch_first:
            normed_output = normed_output.transpose(0, 1)
            src_pos = src_pos.transpose(0, 1) if src_pos is not None else None
        return {
            "memory": normed_output,
            "pos_embed": src_pos,
            "padding_mask": src_key_padding_mask,
        }


class TransformerDecoderLayerv1(nn.Module):
    """Legacy pre/post-norm tracker layer retained for checkpoint compatibility."""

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
        self.cross_attn_image: nn.Module | None = cross_attention
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2: nn.LayerNorm | None = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2: nn.Dropout | None = nn.Dropout(dropout)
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
        """Add a position tensor only when this attention branch is configured to use it."""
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
        query = key = self._with_position(tgt, query_pos, self.pos_enc_at_attn)
        self_attended = cast(
            tuple[Tensor, Tensor | None],
            self.self_attn(
                query, key, value=tgt, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask
            ),
        )[0]
        tgt = self.norm1(tgt + self.dropout1.forward(self_attended))
        if self.cross_attn_image is not None:
            if self.norm2 is None or self.dropout2 is None:
                raise AssertionError("cross-attention norm/dropout were removed unexpectedly")
            cross_attended = cast(
                tuple[Tensor, Tensor | None],
                self.cross_attn_image(
                    query=self._with_position(tgt, query_pos, self.pos_enc_at_cross_attn_queries),
                    key=self._with_position(memory, pos, self.pos_enc_at_cross_attn_keys),
                    value=memory,
                    attn_mask=memory_mask,
                    key_padding_mask=memory_key_padding_mask,
                ),
            )[0]
            tgt = self.norm2(tgt + self.dropout2.forward(cross_attended))
        update = self.linear2(self.dropout.forward(self.activation(self.linear1(tgt))))
        return self.norm3.forward(tgt + self.dropout3.forward(update))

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
        attn_bias: Tensor | None = None,
        **_: Any,
    ) -> Tensor:
        if dac:
            if tgt.shape[0] % 2:
                raise AssertionError("DAC requires an even query count")
            other_tgt, tgt = tgt[tgt.shape[0] // 2 :], tgt[: tgt.shape[0] // 2]
        normalized = self.norm1(tgt)
        query = key = self._with_position(normalized, query_pos, self.pos_enc_at_attn)
        self_attended = cast(
            tuple[Tensor, Tensor | None],
            self.self_attn(
                query,
                key,
                value=normalized,
                attn_mask=tgt_mask,
                key_padding_mask=tgt_key_padding_mask,
            ),
        )[0]
        tgt = tgt + self.dropout1.forward(self_attended)
        if dac:
            tgt = torch.cat((tgt, other_tgt), dim=0)
        if self.cross_attn_image is not None:
            if self.norm2 is None or self.dropout2 is None:
                raise AssertionError("cross-attention norm/dropout were removed unexpectedly")
            normalized = self.norm2(tgt)
            cross_attended = cast(
                tuple[Tensor, Tensor | None],
                self.cross_attn_image(
                    query=self._with_position(
                        normalized, query_pos, self.pos_enc_at_cross_attn_queries
                    ),
                    key=self._with_position(memory, pos, self.pos_enc_at_cross_attn_keys),
                    value=memory,
                    attn_mask=memory_mask,
                    key_padding_mask=memory_key_padding_mask,
                    attn_bias=attn_bias,
                ),
            )[0]
            tgt = tgt + self.dropout2.forward(cross_attended)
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
        attn_bias: Tensor | None = None,
        **kwargs: Any,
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
            attn_bias=attn_bias,
            **kwargs,
        )


def _rope_attention_output(
    attention: nn.Module, q: Tensor, k: Tensor, v: Tensor, **kwargs: Any
) -> Tensor:
    """Call a q/k/v tracker attention module and normalize tuple/tensor output."""
    output = attention(q=q, k=k, v=v, **kwargs)
    if isinstance(output, tuple):
        return cast(Tensor, output[0])
    return cast(Tensor, output)


class TransformerDecoderLayerv2(TransformerDecoderLayerv1):
    """Tracker layer for the upstream RoPEAttention q/k/v interface."""

    def __init__(self, cross_attention_first: bool = False, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.cross_attention_first = cross_attention_first

    def _forward_sa(self, tgt: Tensor, query_pos: Tensor | None) -> Tensor:
        normalized = self.norm1(tgt)
        query = key = self._with_position(normalized, query_pos, self.pos_enc_at_attn)
        attended = _rope_attention_output(self.self_attn, query, key, normalized)
        return tgt + self.dropout1.forward(attended)

    def _forward_ca(
        self,
        tgt: Tensor,
        memory: Tensor,
        query_pos: Tensor | None,
        pos: Tensor | None,
        num_k_exclude_rope: int = 0,
    ) -> Tensor:
        if self.cross_attn_image is None:
            return tgt
        if self.norm2 is None or self.dropout2 is None:
            raise AssertionError("cross-attention norm/dropout were removed unexpectedly")
        normalized = self.norm2(tgt)
        query = self._with_position(normalized, query_pos, self.pos_enc_at_cross_attn_queries)
        key = self._with_position(memory, pos, self.pos_enc_at_cross_attn_keys)
        kwargs: dict[str, Any] = {}
        if num_k_exclude_rope > 0:
            kwargs["num_k_exclude_rope"] = num_k_exclude_rope
        attended = _rope_attention_output(self.cross_attn_image, query, key, memory, **kwargs)
        return tgt + self.dropout2.forward(attended)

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
        attn_bias: Tensor | None = None,
        num_k_exclude_rope: int = 0,
        **_: Any,
    ) -> Tensor:
        if (
            dac
            or tgt_mask is not None
            or memory_mask is not None
            or tgt_key_padding_mask is not None
            or memory_key_padding_mask is not None
            or attn_bias is not None
        ):
            raise AssertionError("RoPE tracker layer supports unmasked non-DAC attention only")
        if self.cross_attention_first:
            tgt = self._forward_ca(tgt, memory, query_pos, pos, num_k_exclude_rope)
            tgt = self._forward_sa(tgt, query_pos)
        else:
            tgt = self._forward_sa(tgt, query_pos)
            tgt = self._forward_ca(tgt, memory, query_pos, pos, num_k_exclude_rope)
        normalized = self.norm3(tgt)
        return tgt + self.dropout3.forward(
            self.linear2(self.dropout.forward(self.activation(self.linear1(normalized))))
        )

    def forward(self, *args: Any, **kwargs: Any) -> Tensor:
        if not self.pre_norm:
            raise NotImplementedError("SAM 3 tracker v2 uses pre-norm layers only")
        return self.forward_pre(*args, **kwargs)


def functional_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    dropout: float,
    num_heads: int,
    num_k_exclude_rope: int = 0,
    freqs_cis: Tensor | None = None,
    freqs_cis_real: Tensor | None = None,
    freqs_cis_imag: Tensor | None = None,
    use_fa3: bool = False,
    use_rope_real: bool = False,
    rope_k_repeat: bool,
) -> Tensor:
    """Apply rotary embedding and native SDPA to batch-first q/k/v tensors.

    The use_fa3 argument remains accepted for builder compatibility but does
    not select an optional third-party kernel in this reconstructed runtime.
    """
    del use_fa3
    batch_size, query_tokens, query_channels = q.shape
    key_batch_size, key_tokens, key_channels = k.shape
    value_batch_size, value_tokens, value_channels = v.shape
    if key_batch_size != batch_size or value_batch_size != batch_size or value_tokens != key_tokens:
        raise AssertionError("rotary attention q/k/v batch and key-token dimensions must match")
    if (
        query_channels % num_heads
        or key_channels % num_heads
        or value_channels % num_heads
        or query_channels != key_channels
    ):
        raise AssertionError("rotary attention channels must match and divide evenly into heads")

    q_heads = q.reshape(batch_size, query_tokens, num_heads, query_channels // num_heads).transpose(
        1, 2
    )
    k_heads = k.reshape(batch_size, key_tokens, num_heads, key_channels // num_heads).transpose(
        1, 2
    )
    v_heads = v.reshape(batch_size, value_tokens, num_heads, value_channels // num_heads).transpose(
        1, 2
    )
    if freqs_cis is not None:
        number_of_rotary_keys = k_heads.size(-2) - num_k_exclude_rope
        if number_of_rotary_keys < 0:
            raise AssertionError("excluded rotary key count exceeds available keys")
        if use_rope_real:
            if freqs_cis_real is None or freqs_cis_imag is None:
                raise AssertionError("real RoPE requires real and imaginary frequencies")
            q_heads, k_heads[:, :, :number_of_rotary_keys] = apply_rotary_enc_real(
                q_heads,
                k_heads[:, :, :number_of_rotary_keys],
                freqs_cis_real=freqs_cis_real,
                freqs_cis_imag=freqs_cis_imag,
                repeat_freqs_k=rope_k_repeat,
            )
        else:
            q_heads, k_heads[:, :, :number_of_rotary_keys] = apply_rotary_enc(
                q_heads,
                k_heads[:, :, :number_of_rotary_keys],
                freqs_cis,
                repeat_freqs_k=rope_k_repeat,
            )
    output = functional.scaled_dot_product_attention(q_heads, k_heads, v_heads, dropout_p=dropout)
    return output.transpose(1, 2).reshape(batch_size, query_tokens, value_channels)


class SimpleRoPEAttention(nn.Module):
    """Projection-free batch-first rotary attention for multiplex memory blocks."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout_p: float,
        rope_theta: float = 10000.0,
        rope_k_repeat: bool = False,
        feat_sizes: tuple[int, int] | list[int] = (64, 64),
        use_fa3: bool = False,
        use_rope_real: bool = False,
    ) -> None:
        super().__init__()
        if d_model % num_heads:
            raise ValueError("d_model must divide evenly into num_heads")
        self.num_heads = num_heads
        self.dropout_p = dropout_p
        self.compute_cis = partial(compute_axial_cis, dim=d_model // num_heads, theta=rope_theta)
        # This is intentionally a normal attribute, not a registered buffer:
        # reference checkpoints do not contain frequency-table state keys.
        self.freqs_cis = self.compute_cis(end_x=int(feat_sizes[0]), end_y=int(feat_sizes[1]))
        self.use_fa3 = use_fa3
        self.use_rope_real = use_rope_real
        if use_rope_real:
            self.freqs_cis_real = self.freqs_cis.real
            self.freqs_cis_imag = self.freqs_cis.imag
        self.rope_k_repeat = rope_k_repeat

    def forward(self, q: Tensor, k: Tensor, v: Tensor, num_k_exclude_rope: int = 0) -> Tensor:
        """Apply spatial rotary frequencies to q/k before native SDPA."""
        grid_width = math.isqrt(q.shape[-2])
        if grid_width * grid_width != q.shape[-2]:
            raise ValueError("SimpleRoPEAttention requires a square query feature grid")
        self.freqs_cis = self.freqs_cis.to(q.device)
        if self.freqs_cis.shape[0] != q.shape[-2]:
            self.freqs_cis = self.compute_cis(end_x=grid_width, end_y=grid_width, device=q.device)
            if self.use_rope_real:
                self.freqs_cis_real = self.freqs_cis.real
                self.freqs_cis_imag = self.freqs_cis.imag
        if q.shape[-2] != k.shape[-2] and not self.rope_k_repeat:
            raise AssertionError("different q/k token counts require rope_k_repeat=True")
        return functional_attention(
            q,
            k,
            v,
            dropout=self.dropout_p if self.training else 0.0,
            num_heads=self.num_heads,
            num_k_exclude_rope=num_k_exclude_rope,
            freqs_cis=self.freqs_cis,
            freqs_cis_real=self.freqs_cis_real if self.use_rope_real else None,
            freqs_cis_imag=self.freqs_cis_imag if self.use_rope_real else None,
            use_fa3=self.use_fa3,
            use_rope_real=self.use_rope_real,
            rope_k_repeat=self.rope_k_repeat,
        )


class DecoupledTransformerDecoderLayerv2(nn.Module):
    """Multiplex layer with separate image and object-token projections."""

    def __init__(
        self,
        *,
        activation: str,
        d_model: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float,
        pos_enc_at_attn: bool,
        pos_enc_at_cross_attn_keys: bool,
        pos_enc_at_cross_attn_queries: bool,
        pre_norm: bool,
        cross_attention_first: bool = False,
        self_attention_rope: SimpleRoPEAttention,
        cross_attention_rope: SimpleRoPEAttention,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.dim_feedforward = dim_feedforward
        self.dropout_value = dropout
        self.self_attn_q_proj = nn.Linear(d_model, d_model)
        self.self_attn_k_proj = nn.Linear(d_model, d_model)
        self.self_attn_v_proj = nn.Linear(d_model, d_model)
        self.self_attn_out_proj = nn.Linear(d_model, d_model)
        self.cross_attn_q_proj = nn.Linear(d_model, d_model)
        self.cross_attn_k_proj = nn.Linear(d_model, d_model)
        self.cross_attn_v_proj = nn.Linear(d_model, d_model)
        self.cross_attn_out_proj = nn.Linear(d_model, d_model)
        self.image_cross_attn_q_proj = nn.Linear(d_model, d_model)
        self.image_cross_attn_k_proj = nn.Linear(d_model, d_model)
        self.self_attention_rope = self_attention_rope
        self.cross_attention_rope = cross_attention_rope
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
        self.cross_attention_first = cross_attention_first

    def _forward_sa(self, tgt: Tensor, query_pos: Tensor | None) -> Tensor:
        normalized = self.norm1(tgt)
        query = key = normalized + query_pos if self.pos_enc_at_attn else normalized
        attended = self.self_attention_rope.forward(
            self.self_attn_q_proj(query),
            self.self_attn_k_proj(key),
            self.self_attn_v_proj(normalized),
        )
        return tgt + self.dropout1.forward(self.self_attn_out_proj(attended))

    def _forward_ca(
        self,
        *,
        image: Tensor,
        tgt: Tensor,
        memory_image: Tensor,
        memory: Tensor,
        query_pos: Tensor | None,
        memory_image_pos: Tensor | None,
        num_k_exclude_rope: int = 0,
    ) -> Tensor:
        normalized = self.norm2(tgt)
        query = self.image_cross_attn_q_proj(image) + self.cross_attn_q_proj(normalized)
        if self.pos_enc_at_cross_attn_queries and query_pos is not None:
            query = query + query_pos
        key = self.image_cross_attn_k_proj(memory_image) + self.cross_attn_k_proj(memory)
        if self.pos_enc_at_cross_attn_keys and memory_image_pos is not None:
            key = key + memory_image_pos
        attended = self.cross_attention_rope.forward(
            query,
            key,
            self.cross_attn_v_proj(memory),
            num_k_exclude_rope=num_k_exclude_rope,
        )
        return tgt + self.dropout2.forward(self.cross_attn_out_proj(attended))

    def forward_pre(
        self,
        *,
        image: Tensor,
        tgt: Tensor,
        memory_image: Tensor,
        memory: Tensor,
        image_pos: Tensor | None = None,
        query_pos: Tensor | None = None,
        memory_image_pos: Tensor | None = None,
        memory_pos: Tensor | None = None,
        num_k_exclude_rope: int = 0,
    ) -> tuple[Tensor, Tensor]:
        del image_pos, memory_pos
        if self.cross_attention_first:
            tgt = self._forward_ca(
                image=image,
                tgt=tgt,
                memory_image=memory_image,
                memory=memory,
                query_pos=query_pos,
                memory_image_pos=memory_image_pos,
                num_k_exclude_rope=num_k_exclude_rope,
            )
            tgt = self._forward_sa(tgt, query_pos)
        else:
            tgt = self._forward_sa(tgt, query_pos)
            tgt = self._forward_ca(
                image=image,
                tgt=tgt,
                memory_image=memory_image,
                memory=memory,
                query_pos=query_pos,
                memory_image_pos=memory_image_pos,
                num_k_exclude_rope=num_k_exclude_rope,
            )
        normalized = self.norm3(tgt)
        tgt = tgt + self.dropout3.forward(
            self.linear2(self.dropout.forward(self.activation(self.linear1(normalized))))
        )
        return image, tgt

    def forward(self, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
        if not self.pre_norm:
            raise NotImplementedError("SAM 3 decoupled tracker layers use pre-norm only")
        return self.forward_pre(*args, **kwargs)


class TransformerEncoderDecoupledCrossAttention(nn.Module):
    """Stack decoupled multiplex layers and return object-memory embeddings."""

    def __init__(
        self,
        d_model: int,
        frozen: bool,
        pos_enc_at_input: bool,
        layer: nn.Module,
        num_layers: int,
        use_act_checkpoint: bool = False,
        batch_first: bool = False,
        use_image_in_output: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.layers = get_clones(layer, num_layers)
        self.num_layers = num_layers
        self.norm = nn.LayerNorm(d_model)
        self.pos_enc_at_input = pos_enc_at_input
        self.use_act_checkpoint = use_act_checkpoint
        self.use_image_in_output = use_image_in_output
        if frozen:
            for parameter in self.parameters():
                parameter.requires_grad_(False)
        self.batch_first = batch_first

    def forward(
        self,
        image: Tensor,
        src: Tensor,
        memory_image: Tensor,
        memory: Tensor,
        image_pos: Tensor | None = None,
        src_pos: Tensor | None = None,
        memory_image_pos: Tensor | None = None,
        memory_pos: Tensor | None = None,
        num_obj_ptr_tokens: int = 0,
    ) -> dict[str, Tensor | None]:
        """Run multiplex object-to-memory cross-attention."""
        if src.shape[1] != memory.shape[1] or image.shape[1] != memory_image.shape[1]:
            raise AssertionError("decoupled tracker source and memory batch sizes must match")
        output = src + 0.1 * src_pos if self.pos_enc_at_input and src_pos is not None else src
        if self.batch_first:
            if (
                src_pos is None
                or image_pos is None
                or memory_pos is None
                or memory_image_pos is None
            ):
                raise ValueError(
                    "batch-first decoupled tracker layers require all position tensors"
                )
            output, src_pos = output.transpose(0, 1), src_pos.transpose(0, 1)
            image, image_pos = image.transpose(0, 1), image_pos.transpose(0, 1)
            memory, memory_pos = memory.transpose(0, 1), memory_pos.transpose(0, 1)
            memory_image, memory_image_pos = (
                memory_image.transpose(0, 1),
                memory_image_pos.transpose(0, 1),
            )

        if memory_image.shape[1] != memory.shape[1]:
            if memory.shape[1] - memory_image.shape[1] != num_obj_ptr_tokens:
                raise AssertionError("object pointers do not account for memory-image length")
            memory_image = torch.cat(
                (
                    memory_image,
                    torch.zeros(
                        (memory_image.shape[0], num_obj_ptr_tokens, *memory_image.shape[2:]),
                        dtype=memory_image.dtype,
                        device=memory_image.device,
                    ),
                ),
                dim=1,
            )
            if memory_image_pos is not None:
                if (
                    memory_pos is None
                    or memory_pos.shape[1] - memory_image_pos.shape[1] != num_obj_ptr_tokens
                ):
                    raise AssertionError("object pointers do not account for memory positions")
                memory_image_pos = torch.cat(
                    (memory_image_pos, memory_pos[0:1, -num_obj_ptr_tokens:]), dim=1
                )

        for decoder_layer in self.layers:
            image, output = activation_ckpt_wrapper(decoder_layer)(
                image=image,
                tgt=output,
                memory_image=memory_image,
                memory=memory,
                image_pos=image_pos,
                query_pos=src_pos,
                memory_image_pos=memory_image_pos,
                memory_pos=memory_pos,
                num_k_exclude_rope=num_obj_ptr_tokens,
                act_ckpt_enable=self.training and self.use_act_checkpoint,
            )
        normed_output = self.norm(output + image) if self.use_image_in_output else self.norm(output)
        if self.batch_first:
            normed_output = normed_output.transpose(0, 1)
            src_pos = src_pos.transpose(0, 1) if src_pos is not None else None
        return {"memory": normed_output, "pos_embed": src_pos}
