# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from facebookresearch/sam3 at a922b94a49a24e442a452361d1cc661bd969d2f4,
# sam3/model_builder.py and sam3/model/{multiplex_mask_decoder,
# video_tracking_multiplex,multiplex_utils}.py under the SAM License.

"""SAM 3.1 Object Multiplex for a fixed set of objects sharing a prompt frame."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .core.common import LayerNorm2d
from .core.decoder import (
    DecoupledTransformerDecoderLayerv2,
    SimpleRoPEAttention,
    TransformerEncoderDecoupledCrossAttention,
)
from .core.model_misc import TransformerWrapper
from .core.position_encoding import PositionEmbeddingSine
from .interactive import (
    MLP,
    HighResolutionFeatures,
    InteractiveMaskOutput,
    PositionEmbeddingRandom,
    TwoWayTransformer,
)
from .memory import CXBlock, SimpleFuser, SimpleMaskDownSampler, SimpleMaskEncoder

SLOTS = 16
_SPATIAL_FRAMES = 7
_POINTER_FRAMES = 16


@dataclass(frozen=True, slots=True)
class PropagationGrid:
    """Unconditioned propagation FPN grid and its positional embedding (BCHW)."""

    image: Tensor
    position: Tensor


@dataclass(frozen=True, slots=True)
class ObjectMasks:
    """One selected mask, IoU, pointer token and presence logit per real object."""

    logits: Tensor
    iou: Tensor
    tokens: Tensor
    scores: Tensor

    @classmethod
    def select(cls, output: InteractiveMaskOutput) -> ObjectMasks:
        """Select each object's highest-IoU candidate and suppress absent masks."""
        rows = torch.arange(output.low_res_masks.size(0), device=output.low_res_masks.device)
        best = output.iou_predictions.argmax(dim=1)
        scores = output.object_score_logits
        masks = output.low_res_masks[rows, best].float().unsqueeze(1)
        return cls(
            torch.where(scores[..., None, None] > 0, masks, -1024.0),
            output.iou_predictions[rows, best, None].float().sigmoid(),
            output.mask_tokens[rows, best],
            scores,
        )

    @classmethod
    def stack(cls, prompts: list[ObjectMasks]) -> ObjectMasks:
        """Pack prompt results in request order, independent of external IDs."""
        return cls(
            torch.cat([p.logits for p in prompts]),
            torch.cat([p.iou for p in prompts]),
            torch.cat([p.tokens for p in prompts]),
            torch.cat([p.scores for p in prompts]),
        )


def _pack(values: Tensor) -> Tensor:
    """Zero-fill the final bucket only, retaining all trailing dimensions."""
    count = values.size(0)
    if count == 0:
        raise ValueError("at least one multiplex object is required")
    padding = -count % SLOTS
    if padding:
        values = torch.cat((values, values.new_zeros((padding, *values.shape[1:]))))
    return values.reshape(-1, SLOTS, *values.shape[1:])


@dataclass(frozen=True, slots=True)
class SpatialMemory:
    """One frame's shared image grid and one encoded mask grid per bucket."""

    index: int
    grid: PropagationGrid
    features: Tensor
    position: Tensor


@dataclass(slots=True)
class MultiplexHistory:
    """Causal window for one direction. The anchor survives both rolling windows."""

    anchor: SpatialMemory
    anchor_pointers: Tensor
    spatial: deque[SpatialMemory] = field(default_factory=lambda: deque(maxlen=_SPATIAL_FRAMES - 1))
    pointers: deque[tuple[int, Tensor]] = field(
        default_factory=lambda: deque(maxlen=_POINTER_FRAMES - 1)
    )

    @property
    def last_index(self) -> int:
        """Return the last successfully committed frame."""
        return self.spatial[-1].index if self.spatial else self.anchor.index


class MultiplexMaskDecoder(nn.Module):
    """Decode 16 object slots with three candidate masks per slot in one pass."""

    def __init__(self) -> None:
        """Build the SAM 3.1 propagation decoder under its native checkpoint keys."""
        super().__init__()
        self.transformer = TwoWayTransformer(depth=2, embedding_dim=256, num_heads=8, mlp_dim=2048)
        self.obj_score_token = nn.Embedding(SLOTS, 256)
        self.iou_token = nn.Embedding(SLOTS, 256)
        self.mask_tokens = nn.Embedding(3 * SLOTS, 256)
        self.conv_s0 = nn.Conv2d(256, 32, 1)
        self.conv_s1 = nn.Conv2d(256, 64, 1)
        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(256, 64, 2, stride=2),
            LayerNorm2d(64),
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, 2, stride=2),
            nn.GELU(),
        )
        self.output_hypernetworks_mlps = nn.ModuleList(MLP(256, 256, 32, 3) for _ in range(3))
        self.iou_prediction_head = MLP(256, 256, 3, 3)
        self.pred_obj_score_head = MLP(256, 256, 1, 3)

    def forward(
        self,
        image: Tensor,
        position: Tensor,
        high_res: HighResolutionFeatures,
        slot_embeddings: Tensor,
        count: int,
    ) -> ObjectMasks:
        """Project high-resolution skips once and remove padding before mask selection."""
        batch, channels, height, width = image.shape
        masks = self.mask_tokens.weight.view(1, SLOTS, 3, channels) + slot_embeddings.unsqueeze(2)
        attributes = torch.cat((self.obj_score_token.weight, self.iou_token.weight))
        tokens = torch.cat((attributes.expand(batch, -1, -1), masks.flatten(1, 2)), dim=1)
        hidden, pixels = self.transformer.forward(image, position.expand_as(image), tokens)
        presence, quality, mask_tokens = torch.split(hidden, [SLOTS, SLOTS, SLOTS * 3], dim=1)
        mask_tokens = mask_tokens.view(batch, SLOTS, 3, channels)
        pixels = pixels.transpose(1, 2).reshape(batch, channels, height, width)
        up1, norm, activation1, up2, activation2 = self.output_upscaling
        pixels = activation1(norm(up1(pixels) + self.conv_s1(high_res[1])))
        pixels = activation2(up2(pixels) + self.conv_s0(high_res[0]))
        weights = torch.stack(
            [mlp(mask_tokens[:, :, i]) for i, mlp in enumerate(self.output_hypernetworks_mlps)],
            dim=2,
        )
        logits = torch.bmm(weights.flatten(1, 2), pixels.flatten(2))
        return ObjectMasks.select(
            InteractiveMaskOutput(
                logits.reshape(-1, 3, height * 4, width * 4)[:count],
                self.iou_prediction_head(quality).flatten(0, 1)[:count],
                mask_tokens.flatten(0, 1)[:count],
                self.pred_obj_score_head(presence).flatten(0, 1)[:count],
            )
        )


def _memory_transformer() -> TransformerWrapper:
    """Build the decoupled image and mask cross-attention stack."""
    layer = DecoupledTransformerDecoderLayerv2(
        activation="gelu",
        d_model=256,
        num_heads=8,
        dim_feedforward=2048,
        dropout=0.1,
        pos_enc_at_attn=False,
        pos_enc_at_cross_attn_keys=True,
        pos_enc_at_cross_attn_queries=False,
        pre_norm=True,
        self_attention_rope=SimpleRoPEAttention(256, 8, 0.1, feat_sizes=(72, 72)),
        cross_attention_rope=SimpleRoPEAttention(
            256, 8, 0.1, feat_sizes=(72, 72), rope_k_repeat=True
        ),
    )
    encoder = TransformerEncoderDecoupledCrossAttention(
        d_model=256,
        frozen=False,
        pos_enc_at_input=True,
        layer=layer,
        num_layers=4,
        batch_first=True,
        use_image_in_output=False,
    )
    return TransformerWrapper(encoder=encoder, decoder=None, d_model=256)


def _tokens(grid: Tensor) -> Tensor:
    """Flatten a BCHW grid to sequence-first attention tokens."""
    return grid.flatten(2).permute(2, 0, 1)


class MultiplexMemoryCore(nn.Module):
    """Strictly loaded temporal components of the native SAM 3.1 graph."""

    def __init__(self) -> None:
        """Build the checkpoint's propagation, pointer and spatial memory modules."""
        super().__init__()
        self.interactivity_no_mem_embed = nn.Parameter(torch.zeros(1, 1, 256))
        self.output_valid_embed = nn.Parameter(torch.zeros(SLOTS, 256))
        self.output_invalid_embed = nn.Parameter(torch.zeros(SLOTS, 256))
        self.no_obj_embed_spatial = nn.Parameter(torch.zeros(SLOTS, 256))
        self.maskmem_tpos_enc = nn.Parameter(torch.zeros(_SPATIAL_FRAMES, 1, 1, 256))
        self.interactive_mask_downsample = nn.Conv2d(1, 1, 4, stride=4)
        self.interactive_obj_ptr_proj = MLP(256, 256, 256, 3)
        self.obj_ptr_proj = MLP(256, 256, 256, 3)
        self.no_obj_ptr_linear = nn.Linear(256, 256)
        self.obj_ptr_tpos_proj = nn.Linear(256, 256)
        self.image_pe_layer = PositionEmbeddingRandom(128)
        self.sam_mask_decoder = MultiplexMaskDecoder()
        self.transformer = _memory_transformer()
        self.maskmem_backbone = SimpleMaskEncoder(
            out_dim=256,
            position_encoding=PositionEmbeddingSine(256),
            mask_downsampler=SimpleMaskDownSampler(
                kernel_size=3,
                stride=2,
                padding=1,
                interpol_size=(1152, 1152),
                multiplex_count=SLOTS,
                starting_out_chan=4,
                input_channel_multiplier=2,
            ),
            fuser=SimpleFuser(CXBlock(256), num_layers=2),
        )

    @property
    def no_mem_embed(self) -> Tensor:
        """Share the interactive no-memory embedding with the image adapter."""
        return self.interactivity_no_mem_embed

    def _encode(
        self, index: int, grid: PropagationGrid, masks: ObjectMasks, *, prompt: bool
    ) -> tuple[SpatialMemory, Tensor]:
        logits = F.interpolate(
            masks.logits, size=(1008, 1008), mode="bilinear", align_corners=False
        )
        # The reference uses an autocast matrix multiply to assign masks to slots.
        # Reshaping instead keeps the same precision without a dense routing matrix.
        packed = _pack((logits.sigmoid() * 2 - 1).to(grid.image.dtype)).squeeze(2)
        flags = _pack(packed.new_full(masks.scores.shape, float(prompt))).unsqueeze(-1)
        inputs = torch.cat((packed, flags.expand_as(packed)), dim=1)
        features = grid.image.expand(packed.size(0), -1, -1, -1)
        encoded = self.maskmem_backbone.forward(features, inputs, skip_mask_sigmoid=True)
        missing = (_pack(masks.scores) <= 0).float()
        bias = (missing * self.no_obj_embed_spatial).sum(1)
        features = (encoded.features + bias[..., None, None]).to(encoded.features.dtype)
        memory = SpatialMemory(index, grid, features, encoded.position_encodings[-1])
        project = self.interactive_obj_ptr_proj if prompt else self.obj_ptr_proj
        pointers = project(masks.tokens)
        pointers = torch.where(masks.scores > 0, pointers, self.no_obj_ptr_linear(pointers))
        return memory, _pack(pointers)

    def start(self, index: int, grid: PropagationGrid, prompts: ObjectMasks) -> MultiplexHistory:
        """Encode the common anchor after the client's object selection is known."""
        memory, pointers = self._encode(index, grid, prompts, prompt=True)
        return MultiplexHistory(memory, pointers)

    def _condition(
        self, grid: PropagationGrid, history: MultiplexHistory, index: int, frame_count: int
    ) -> Tensor:
        """Attend to the anchor, six recent spatial memories and up to 16 pointer sets."""
        buckets = history.anchor_pointers.size(0)
        current = _tokens(grid.image)
        position = _tokens(grid.position)
        images, positions, masks, mask_positions = [], [], [], []
        for frame in (history.anchor, *history.spatial):
            distance = abs(index - frame.index)
            # SAM 3.1 uses a distinct time index for conditioning frames.
            if frame is history.anchor:
                slot = _SPATIAL_FRAMES - 1
                if 0 < distance < _SPATIAL_FRAMES:
                    slot -= distance
            else:
                slot = distance - 1
            time = self.maskmem_tpos_enc[slot]
            images.append(_tokens(frame.grid.image))
            positions.append(_tokens(frame.grid.position) + time)
            masks.append(_tokens(frame.features))
            mask_positions.append(_tokens(frame.position) + time)

        pointer_sets = [
            (history.anchor.index, history.anchor_pointers),
            *reversed(history.pointers),
        ]
        pointers = torch.cat([p for _, p in pointer_sets], dim=1).transpose(0, 1)
        offsets = torch.tensor([abs(index - i) for i, _ in pointer_sets], device=grid.image.device)
        normalized = offsets.float() / max(1, min(frame_count, _POINTER_FRAMES) - 1)
        dims = torch.arange(128, device=grid.image.device, dtype=torch.float32)
        angles = normalized[:, None] / (10000 ** (2 * (dims // 2) / 128))
        times = self.obj_ptr_tpos_proj(torch.cat((angles.sin(), angles.cos()), dim=-1))
        masks.append(pointers)
        mask_positions.append(
            times.repeat_interleave(SLOTS, dim=0)[:, None].expand(-1, buckets, -1)
        )
        encoded = self.transformer.encoder(
            image=current,
            src=current.expand(-1, buckets, -1),
            memory_image=torch.cat(images),
            memory=torch.cat(masks),
            image_pos=position,
            src_pos=position.expand(-1, buckets, -1),
            memory_image_pos=torch.cat(positions),
            memory_pos=torch.cat(mask_positions),
            num_obj_ptr_tokens=pointers.size(0),
        )
        output = cast(Tensor, encoded["memory"])
        return output.permute(1, 2, 0).reshape(buckets, 256, *grid.image.shape[-2:])

    def advance(
        self,
        grid: PropagationGrid,
        high_res: HighResolutionFeatures,
        history: MultiplexHistory,
        index: int,
        frame_count: int,
        count: int,
    ) -> ObjectMasks:
        """Advance every selected object with one shared memory attention and decode."""
        image = self._condition(grid, history, index, frame_count)
        valid = torch.arange(image.size(0) * SLOTS, device=image.device).view(-1, SLOTS) < count
        slots = torch.where(valid[..., None], self.output_valid_embed, self.output_invalid_embed)
        position = self.image_pe_layer((image.size(-2), image.size(-1))).unsqueeze(0)
        masks = self.sam_mask_decoder.forward(image, position, high_res, slots, count)
        memory, pointers = self._encode(index, grid, masks, prompt=False)
        history.spatial.append(memory)
        history.pointers.append((index, pointers))
        return masks
