# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from facebookresearch/sam3 at commit
# 46957e47805eaa273f4aa7bbbd25a88bca9108ce, especially
# sam3/model/sam3_tracker_base.py, sam3/model/sam3_tracker_utils.py, and
# sam3/model_builder.py.
# Adapted code remains subject to the SAM License distributed with this service.

"""The minimal temporal-memory core required by native SAM 3 v1 video inference.

This module intentionally stops below video decoding, HTTP, object association,
and session ownership.  It exposes the model-side flow in explicit records:

``static SAM mask head -> object pointer + spatial memory -> TrackerMemoryBank
 -> temporal cross-attention -> next static SAM mask head``.

The static prompt/mask head itself is reconstructed in :mod:`interactive`.
For a video profile it owns 148 ``tracker.sam_*`` tensors, while this module
owns the remaining 161 tracker tensors (including ``no_mem_embed``).  Keeping
that division explicit lets a future builder strict-load all 309 native tracker
tensors without duplicated or hidden checkpoint ownership.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import cast

import torch
from torch import Tensor, nn

from .core.decoder import (
    TransformerDecoderLayerv2,
    TransformerEncoderCrossAttention,
    functional_attention,
)
from .core.model_misc import MLP, TransformerWrapper
from .core.position_encoding import PositionEmbeddingSine
from .core.rope import compute_axial_cis
from .memory import (
    CXBlock,
    MemoryEncoding,
    SimpleFuser,
    SimpleMaskDownSampler,
    SimpleMaskEncoder,
)

_STATIC_SAM_TRACKER_PREFIXES = ("sam_prompt_encoder.", "sam_mask_decoder.")
"""The 148 tracker state keys owned by the reusable static SAM prompt head."""

__all__ = [
    "DEFAULT_TRACKER_MEMORY_CONFIG",
    "MemoryConditioningResult",
    "TrackerFrameOutput",
    "TrackerMemoryBank",
    "TrackerMemoryConfig",
    "TrackerMemoryCore",
    "TrackerRoPEAttention",
    "VideoTrackerCheckpointPartitions",
    "build_tracker_memory_core",
    "partition_v1_video_tracker_state",
]


@dataclass(frozen=True, slots=True)
class VideoTrackerCheckpointPartitions:
    """Non-overlapping native tracker checkpoint subsets for a video profile.

    ``static_sam`` is loaded into :func:`build_static_interactive_sam` (not
    the image-only variant that also owns ``no_mem_embed``).  ``temporal_memory``
    loads into :class:`TrackerMemoryCore`.  Their union is the complete native
    ``tracker.`` namespace after its outer prefix has been stripped.
    """

    static_sam: dict[str, Tensor]
    temporal_memory: dict[str, Tensor]


def partition_v1_video_tracker_state(
    tracker_state: Mapping[str, Tensor],
) -> VideoTrackerCheckpointPartitions:
    """Partition prefix-stripped ``tracker`` weights for strict video loading.

    Unlike the image-only interactive profile, ``no_mem_embed`` belongs to the
    temporal core here because initial video frames use the same parameter
    before their prompt/mask head executes.  Unknown keys are intentionally
    retained in ``temporal_memory`` so a later exact load fails rather than
    silently discarding a changed checkpoint contract.
    """
    static_sam = {
        key: value
        for key, value in tracker_state.items()
        if any(key.startswith(prefix) for prefix in _STATIC_SAM_TRACKER_PREFIXES)
    }
    temporal_memory = {
        key: value
        for key, value in tracker_state.items()
        if key not in static_sam
    }
    if not static_sam or not temporal_memory:
        raise ValueError("video tracker state must contain static-SAM and temporal-memory tensors")
    return VideoTrackerCheckpointPartitions(
        static_sam=static_sam,
        temporal_memory=temporal_memory,
    )


@dataclass(frozen=True, slots=True)
class TrackerMemoryConfig:
    """Fixed v1 tracker dimensions, with small overrides for isolated CPU tests."""

    hidden_dim: int = 256
    memory_dim: int = 64
    num_maskmem: int = 7
    image_size: int = 1008
    backbone_stride: int = 14
    memory_mask_interpolation_size: tuple[int, int] = (1152, 1152)
    mask_memory_total_stride: int = 16
    memory_fuser_layers: int = 2
    tracker_transformer_layers: int = 4
    tracker_transformer_feedforward_dim: int = 2048
    tracker_attention_heads: int = 1
    max_cond_frames_in_attention: int = 4
    keep_first_conditioning_frame: bool = False
    max_object_pointers_in_encoder: int = 16
    memory_temporal_stride: int = 1
    use_memory_selection: bool = True
    memory_selection_threshold: float = 0.01

    def __post_init__(self) -> None:
        """Reject altered dimensions that cannot represent the v1 data flow."""
        positive = {
            "hidden_dim": self.hidden_dim,
            "memory_dim": self.memory_dim,
            "num_maskmem": self.num_maskmem,
            "image_size": self.image_size,
            "backbone_stride": self.backbone_stride,
            "mask_memory_total_stride": self.mask_memory_total_stride,
            "memory_fuser_layers": self.memory_fuser_layers,
            "tracker_transformer_layers": self.tracker_transformer_layers,
            "tracker_transformer_feedforward_dim": self.tracker_transformer_feedforward_dim,
            "tracker_attention_heads": self.tracker_attention_heads,
            "max_object_pointers_in_encoder": self.max_object_pointers_in_encoder,
            "memory_temporal_stride": self.memory_temporal_stride,
        }
        if any(value <= 0 for value in positive.values()):
            raise ValueError("tracker dimensions must be positive")
        if self.hidden_dim % self.memory_dim:
            raise ValueError("memory_dim must divide evenly into hidden_dim pointer chunks")
        if self.hidden_dim % self.tracker_attention_heads:
            raise ValueError("tracker_attention_heads must divide hidden_dim")
        if self.image_size % self.backbone_stride:
            raise ValueError("image_size must be divisible by backbone_stride")
        if len(self.memory_mask_interpolation_size) != 2 or any(
            dimension <= 0 for dimension in self.memory_mask_interpolation_size
        ):
            raise ValueError("memory_mask_interpolation_size must contain two positive dimensions")
        if any(
            dimension % self.mask_memory_total_stride
            for dimension in self.memory_mask_interpolation_size
        ):
            raise ValueError("memory mask interpolation dimensions must divide total stride")
        expected_grid = self.image_size // self.backbone_stride
        actual_grid = tuple(
            dimension // self.mask_memory_total_stride
            for dimension in self.memory_mask_interpolation_size
        )
        if actual_grid != (expected_grid, expected_grid):
            raise ValueError(
                "memory mask interpolation/stride must produce the backbone feature grid"
            )
        if self.max_cond_frames_in_attention == 0 or self.max_cond_frames_in_attention < -1:
            raise ValueError("max_cond_frames_in_attention must be -1 or positive")

    @property
    def feature_grid_size(self) -> tuple[int, int]:
        """Return the final SAM visual-grid height and width."""
        grid = self.image_size // self.backbone_stride
        return grid, grid


DEFAULT_TRACKER_MEMORY_CONFIG = TrackerMemoryConfig()
"""The checkpoint-fixed SAM 3 v1 temporal-memory configuration."""


@dataclass(frozen=True, slots=True)
class TrackerFrameOutput:
    """The minimum model state retained after one tracked frame.

    A future video session owns these records in a
    :class:`TrackerMemoryBank`; this model module never owns a user session.
    ``object_pointer`` is ``[B, hidden_dim]`` and ``mask_memory`` is absent
    only while a caller deliberately postpones memory encoding during prompt
    refinement.
    """

    frame_index: int
    object_pointer: Tensor
    object_score_logits: Tensor
    mask_memory: MemoryEncoding | None
    effective_iou_score: Tensor | None = None

    def __post_init__(self) -> None:
        """Reject invalid indices before they can corrupt temporal selection."""
        if self.frame_index < 0:
            raise ValueError("frame_index must not be negative")


@dataclass(frozen=True, slots=True)
class TrackerMemoryBank:
    """Committed conditioning and ordinary tracked-frame outputs.

    The mapping is intentionally external and immutable-by-convention: callers
    receive a fresh bank from :meth:`with_frame`, which makes reset/cancel
    behavior easy for a later service layer to reason about.
    """

    conditioning_frames: Mapping[int, TrackerFrameOutput]
    non_conditioning_frames: Mapping[int, TrackerFrameOutput]

    @classmethod
    def empty(cls) -> TrackerMemoryBank:
        """Return a bank with no model-owned frame data."""
        return cls(conditioning_frames={}, non_conditioning_frames={})

    def with_frame(
        self,
        output: TrackerFrameOutput,
        *,
        is_conditioning: bool,
    ) -> TrackerMemoryBank:
        """Return a copy with one frame committed to its current role."""
        conditioning = dict(self.conditioning_frames)
        non_conditioning = dict(self.non_conditioning_frames)
        target = conditioning if is_conditioning else non_conditioning
        other = non_conditioning if is_conditioning else conditioning
        target[output.frame_index] = output
        other.pop(output.frame_index, None)
        return TrackerMemoryBank(
            conditioning_frames=conditioning,
            non_conditioning_frames=non_conditioning,
        )


@dataclass(frozen=True, slots=True)
class MemoryConditioningResult:
    """A current frame's visual grid after temporal cross-attention."""

    features: Tensor
    source_frame_indices: tuple[int, ...]
    object_pointer_token_count: int


class TrackerRoPEAttention(nn.Module):
    """Projected rotary attention with the upstream tracker state-key layout.

    It has the same learned ``q_proj``, ``k_proj``, ``v_proj``, and
    ``out_proj`` names as ``sam3.sam.transformer.RoPEAttention``.  Native
    PyTorch SDPA replaces only the optional FA3 branch.
    """

    def __init__(
        self,
        *,
        embedding_dim: int,
        num_heads: int,
        downsample_rate: int = 1,
        dropout: float = 0.0,
        kv_in_dim: int | None = None,
        rope_theta: float = 10000.0,
        rope_k_repeat: bool = False,
        feat_sizes: tuple[int, int] = (72, 72),
        use_rope_real: bool = False,
    ) -> None:
        """Create learned projections and an unregistered RoPE frequency cache."""
        super().__init__()
        if (
            embedding_dim <= 0
            or num_heads <= 0
            or downsample_rate <= 0
            or embedding_dim % downsample_rate
        ):
            raise ValueError("invalid rotary-attention dimensions")
        self.embedding_dim = embedding_dim
        self.kv_in_dim = embedding_dim if kv_in_dim is None else kv_in_dim
        self.internal_dim = embedding_dim // downsample_rate
        self.num_heads = num_heads
        if self.internal_dim % num_heads:
            raise ValueError("num_heads must divide the projected attention dimension")
        if (self.internal_dim // num_heads) % 4:
            raise ValueError("each rotary head dimension must divide evenly into four")
        self.q_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.k_proj = nn.Linear(self.kv_in_dim, self.internal_dim)
        self.v_proj = nn.Linear(self.kv_in_dim, self.internal_dim)
        self.out_proj = nn.Linear(self.internal_dim, embedding_dim)
        self.dropout_p = dropout
        self.use_rope_real = use_rope_real
        self.compute_cis = partial(
            compute_axial_cis,
            dim=self.internal_dim // self.num_heads,
            theta=rope_theta,
        )
        self.freqs_cis = self.compute_cis(end_x=feat_sizes[0], end_y=feat_sizes[1])
        self.freqs_cis_real: Tensor | None = None
        self.freqs_cis_imag: Tensor | None = None
        if self.use_rope_real:
            self.freqs_cis_real = self.freqs_cis.real
            self.freqs_cis_imag = self.freqs_cis.imag
        # This is intentionally an ordinary attribute rather than a buffer.
        # The native checkpoint has no frequency-table tensors.
        self.rope_k_repeat = rope_k_repeat

    def _frequencies_for_query(self, query: Tensor) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Return RoPE frequencies on the query device for a square visual grid."""
        token_count = query.size(1)
        grid_size = math.isqrt(token_count)
        if grid_size * grid_size != token_count:
            raise ValueError("tracker rotary attention requires a square visual feature grid")
        if self.freqs_cis.shape[0] != token_count or self.freqs_cis.device != query.device:
            self.freqs_cis = self.compute_cis(
                end_x=grid_size,
                end_y=grid_size,
                device=query.device,
            )
            if self.use_rope_real:
                self.freqs_cis_real = self.freqs_cis.real
                self.freqs_cis_imag = self.freqs_cis.imag
        return self.freqs_cis, self.freqs_cis_real, self.freqs_cis_imag

    def forward(self, q: Tensor, k: Tensor, v: Tensor, num_k_exclude_rope: int = 0) -> Tensor:
        """Project, rotate, and attend over batch-first image/memory tokens."""
        projected_query = self.q_proj(q)
        projected_key = self.k_proj(k)
        projected_value = self.v_proj(v)
        freqs_cis, freqs_cis_real, freqs_cis_imag = self._frequencies_for_query(projected_query)
        attended = functional_attention(
            projected_query,
            projected_key,
            projected_value,
            dropout=self.dropout_p if self.training else 0.0,
            num_heads=self.num_heads,
            num_k_exclude_rope=num_k_exclude_rope,
            freqs_cis=freqs_cis,
            freqs_cis_real=freqs_cis_real,
            freqs_cis_imag=freqs_cis_imag,
            use_rope_real=self.use_rope_real,
            rope_k_repeat=self.rope_k_repeat,
        )
        return cast(Tensor, self.out_proj(attended))


class TrackerMemoryCore(nn.Module):
    """Encode masks into temporal memory and fuse prior frames into a visual grid.

    State-dict ownership deliberately mirrors the non-SAM-head portion of the
    upstream tracker root.  Its default :meth:`state_dict` has 161 tensors;
    pairing it with the 148-tensor static SAM head reproduces all 309 native
    ``tracker.*`` checkpoint tensors.
    """

    def __init__(
        self,
        config: TrackerMemoryConfig = DEFAULT_TRACKER_MEMORY_CONFIG,
    ) -> None:
        """Construct the v1 temporal modules before their exact state load."""
        super().__init__()
        self.config = config
        # This convolution is used when a binary user mask must become a
        # low-resolution dense prompt for the static SAM head.  It is not the
        # spatial-memory downsampler below; both roots exist in native weights.
        self.mask_downsample = nn.Conv2d(1, 1, kernel_size=4, stride=4)
        self.transformer = self._build_transformer(config)
        self.maskmem_backbone = self._build_mask_memory_encoder(config)
        self.hidden_dim = config.hidden_dim
        self.mem_dim = config.memory_dim
        self.num_maskmem = config.num_maskmem
        self.max_object_pointers_in_encoder = config.max_object_pointers_in_encoder
        self.max_cond_frames_in_attention = config.max_cond_frames_in_attention
        self.keep_first_conditioning_frame = config.keep_first_conditioning_frame
        self.memory_temporal_stride = config.memory_temporal_stride
        self.use_memory_selection = config.use_memory_selection
        self.memory_selection_threshold = config.memory_selection_threshold
        self.sigmoid_scale_for_mem_enc = 20.0
        self.sigmoid_bias_for_mem_enc = -10.0
        self.maskmem_tpos_enc = nn.Parameter(
            torch.zeros((config.num_maskmem, 1, 1, config.memory_dim))
        )
        # The initial-frame fast path directly adds ``no_mem_embed`` and
        # returns.  The accompanying no_mem_pos_enc is therefore deliberately
        # retained for checkpoint fidelity even though that reference fallback
        # branch is unreachable in v1 inference.
        self.no_mem_embed = nn.Parameter(torch.zeros((1, 1, config.hidden_dim)))
        self.no_mem_pos_enc = nn.Parameter(torch.zeros((1, 1, config.hidden_dim)))
        self.no_obj_ptr = nn.Parameter(torch.zeros((1, config.hidden_dim)))
        self.no_obj_embed_spatial = nn.Parameter(torch.zeros((1, config.memory_dim)))
        for parameter in (
            self.maskmem_tpos_enc,
            self.no_mem_embed,
            self.no_mem_pos_enc,
            self.no_obj_ptr,
            self.no_obj_embed_spatial,
        ):
            nn.init.trunc_normal_(parameter, std=0.02)
        self.obj_ptr_proj = MLP(
            config.hidden_dim,
            config.hidden_dim,
            config.hidden_dim,
            num_layers=3,
        )
        self.obj_ptr_tpos_proj = nn.Linear(config.hidden_dim, config.memory_dim)

    @staticmethod
    def _build_transformer(config: TrackerMemoryConfig) -> TransformerWrapper:
        """Build the four-layer memory cross-attention transformer from v1."""
        self_attention = TrackerRoPEAttention(
            embedding_dim=config.hidden_dim,
            num_heads=config.tracker_attention_heads,
            downsample_rate=1,
            dropout=0.1,
            rope_theta=10000.0,
            feat_sizes=config.feature_grid_size,
            use_rope_real=False,
        )
        cross_attention = TrackerRoPEAttention(
            embedding_dim=config.hidden_dim,
            num_heads=config.tracker_attention_heads,
            downsample_rate=1,
            dropout=0.1,
            kv_in_dim=config.memory_dim,
            rope_theta=10000.0,
            rope_k_repeat=True,
            feat_sizes=config.feature_grid_size,
            use_rope_real=False,
        )
        layer = TransformerDecoderLayerv2(
            cross_attention_first=False,
            activation="relu",
            cross_attention=cross_attention,
            d_model=config.hidden_dim,
            dim_feedforward=config.tracker_transformer_feedforward_dim,
            dropout=0.1,
            pos_enc_at_attn=False,
            pos_enc_at_cross_attn_keys=True,
            pos_enc_at_cross_attn_queries=False,
            pre_norm=True,
            self_attention=self_attention,
        )
        encoder = TransformerEncoderCrossAttention(
            remove_cross_attention_layers=[],
            batch_first=True,
            d_model=config.hidden_dim,
            frozen=False,
            pos_enc_at_input=True,
            layer=layer,
            num_layers=config.tracker_transformer_layers,
            use_act_checkpoint=False,
        )
        return TransformerWrapper(encoder=encoder, decoder=None, d_model=config.hidden_dim)

    @staticmethod
    def _build_mask_memory_encoder(config: TrackerMemoryConfig) -> SimpleMaskEncoder:
        """Build mask downsampling, ConvNeXt fusing, and 64-channel projection."""
        mask_downsampler = SimpleMaskDownSampler(
            embed_dim=config.hidden_dim,
            kernel_size=3,
            stride=2,
            padding=1,
            total_stride=config.mask_memory_total_stride,
            interpol_size=config.memory_mask_interpolation_size,
        )
        fuser_layer = CXBlock(
            dim=config.hidden_dim,
            kernel_size=7,
            padding=3,
            layer_scale_init_value=1e-6,
            use_dwconv=True,
        )
        fuser = SimpleFuser(layer=fuser_layer, num_layers=config.memory_fuser_layers)
        # ``precompute_resolution`` creates a CUDA cache in the reference
        # constructor.  It has no learned state or numerical effect, so this
        # minimal runtime computes/cache entries lazily on the actual device.
        position_encoding = PositionEmbeddingSine(
            num_pos_feats=config.memory_dim,
            normalize=True,
            scale=None,
            temperature=10_000,
            precompute_resolution=None,
        )
        return SimpleMaskEncoder(
            out_dim=config.memory_dim,
            in_dim=config.hidden_dim,
            position_encoding=position_encoding,
            mask_downsampler=mask_downsampler,
            fuser=fuser,
        )

    @property
    def device(self) -> torch.device:
        """Return the device that owns all temporal model parameters."""
        return next(self.parameters()).device

    def downsample_mask_prompt(self, masks: Tensor) -> Tensor:
        """Convert a full-resolution binary mask to a SAM low-resolution prompt."""
        if masks.ndim != 4 or masks.size(1) != 1:
            raise ValueError("mask prompt must have shape [batch, 1, height, width]")
        return cast(Tensor, self.mask_downsample(masks.float()))

    def object_pointer_from_sam_token(
        self,
        sam_output_token: Tensor,
        object_score_logits: Tensor,
    ) -> Tensor:
        """Project one SAM output token and substitute the no-object pointer.

        The static SAM head computes the output token and object-existence logit.
        This method retains the reference's hard no-object choice before that
        pointer enters later-frame memory attention.
        """
        if sam_output_token.ndim != 2 or sam_output_token.size(1) != self.hidden_dim:
            raise ValueError(
                "sam_output_token must have shape [batch, " f"{self.hidden_dim}]"
            )
        scores = self._normalize_object_scores(object_score_logits, sam_output_token.size(0))
        pointer = cast(Tensor, self.obj_ptr_proj(sam_output_token))
        is_present = (scores > 0).to(pointer.dtype)
        return is_present * pointer + (1.0 - is_present) * self.no_obj_ptr

    def memory_confidence(self, object_score_logits: Tensor, iou_scores: Tensor) -> Tensor:
        """Compute the optional SAM3Long frame score used for memory selection."""
        scores = self._normalize_object_scores(object_score_logits, iou_scores.size(0))
        if iou_scores.ndim == 1:
            iou_scores = iou_scores.unsqueeze(1)
        if iou_scores.ndim != 2 or iou_scores.size(0) != scores.size(0):
            raise ValueError("iou_scores must align with object_score_logits by batch")
        normalized = torch.where(
            scores > 0,
            scores.sigmoid() * 2.0 - 1.0,
            torch.zeros_like(scores),
        )
        return (normalized * iou_scores).mean()

    def encode_new_memory(
        self,
        *,
        current_vision_features: Tensor,
        feature_size: tuple[int, int],
        predicted_mask_logits: Tensor,
        object_score_logits: Tensor,
        is_mask_from_points: bool,
    ) -> MemoryEncoding:
        """Encode one predicted mask into spatial temporal memory.

        Args:
            current_vision_features: Final FPN tokens in ``[H*W, B, C]`` form.
            feature_size: The corresponding ``(height, width)`` visual grid.
            predicted_mask_logits: Full-resolution SAM mask logits ``[B, 1, H, W]``.
            object_score_logits: Static-SAM object-presence logits ``[B, 1]``.
            is_mask_from_points: At inference a prompted mask is hard-thresholded
                before memory encoding, matching the native tracker.
        """
        batch_size = self._validate_visual_tokens(current_vision_features, feature_size)
        if predicted_mask_logits.ndim != 4 or predicted_mask_logits.shape[:2] != (batch_size, 1):
            raise ValueError("predicted_mask_logits must have shape [batch, 1, height, width]")
        scores = self._normalize_object_scores(object_score_logits, batch_size)
        height, width = feature_size
        pixel_features = current_vision_features.permute(1, 2, 0).reshape(
            batch_size,
            self.hidden_dim,
            height,
            width,
        )
        if is_mask_from_points and not self.training:
            mask_for_memory = (predicted_mask_logits > 0).float()
        else:
            mask_for_memory = torch.sigmoid(predicted_mask_logits)
        # These fixed values move probability-like masks into the logit scale
        # on which the memory encoder was trained.
        mask_for_memory = (
            mask_for_memory * self.sigmoid_scale_for_mem_enc + self.sigmoid_bias_for_mem_enc
        )
        encoding = self.maskmem_backbone(
            pixel_features,
            mask_for_memory,
            skip_mask_sigmoid=True,
        )
        is_present = (scores > 0).to(encoding.features.dtype).reshape(batch_size, 1, 1, 1)
        no_object = self.no_obj_embed_spatial.reshape(1, self.mem_dim, 1, 1)
        features = encoding.features + (1.0 - is_present) * no_object
        return MemoryEncoding(features=features, position_encodings=encoding.position_encodings)

    def build_frame_output(
        self,
        *,
        frame_index: int,
        current_vision_features: Tensor,
        feature_size: tuple[int, int],
        predicted_mask_logits: Tensor,
        sam_output_token: Tensor,
        object_score_logits: Tensor,
        is_mask_from_points: bool,
        iou_scores: Tensor | None = None,
        run_memory_encoder: bool = True,
    ) -> TrackerFrameOutput:
        """Turn one static-SAM result into the typed state for later frames."""
        pointer = self.object_pointer_from_sam_token(sam_output_token, object_score_logits)
        memory = (
            self.encode_new_memory(
                current_vision_features=current_vision_features,
                feature_size=feature_size,
                predicted_mask_logits=predicted_mask_logits,
                object_score_logits=object_score_logits,
                is_mask_from_points=is_mask_from_points,
            )
            if run_memory_encoder
            else None
        )
        confidence = (
            self.memory_confidence(object_score_logits, iou_scores)
            if self.use_memory_selection and iou_scores is not None
            else None
        )
        return TrackerFrameOutput(
            frame_index=frame_index,
            object_pointer=pointer,
            object_score_logits=self._normalize_object_scores(
                object_score_logits,
                sam_output_token.size(0),
            ),
            mask_memory=memory,
            effective_iou_score=confidence,
        )

    def condition_current_features(
        self,
        *,
        frame_index: int,
        is_initial_conditioning_frame: bool,
        current_vision_features: Tensor,
        current_vision_positions: Tensor,
        feature_size: tuple[int, int],
        memory_bank: TrackerMemoryBank,
        num_frames: int,
        track_in_reverse: bool = False,
        use_previous_memory: bool = True,
    ) -> MemoryConditioningResult:
        """Fuse current visual tokens with selected spatial/pointer memories.

        On an initial conditioning frame, SAM 3 directly adds ``no_mem_embed``
        and bypasses the transformer.  Later frames concatenate selected
        spatial memories plus split object-pointer tokens, then call the native
        four-layer cross-attention encoder.
        """
        if frame_index < 0 or num_frames <= 0:
            raise ValueError("frame_index must be non-negative and num_frames must be positive")
        batch_size = self._validate_visual_tokens(current_vision_features, feature_size)
        if current_vision_positions.shape != current_vision_features.shape:
            raise ValueError("current_vision_positions must match current_vision_features")
        height, width = feature_size
        if is_initial_conditioning_frame or not use_previous_memory:
            no_memory = current_vision_features + self.no_mem_embed
            return MemoryConditioningResult(
                features=no_memory.permute(1, 2, 0).reshape(
                    batch_size,
                    self.hidden_dim,
                    height,
                    width,
                ),
                source_frame_indices=(),
                object_pointer_token_count=0,
            )

        if not memory_bank.conditioning_frames:
            raise ValueError("a non-initial frame requires at least one conditioning frame")
        selected_conditioning, unselected_conditioning = self._select_closest_conditioning_frames(
            frame_index,
            memory_bank.conditioning_frames,
        )
        sign = -1 if track_in_reverse else 1
        spatial_entries: list[tuple[int, TrackerFrameOutput | None, bool, int | None]] = [
            ((frame_index - source_index) * sign, output, True, source_index)
            for source_index, output in selected_conditioning.items()
        ]
        selected_non_conditioning = self._select_non_conditioning_memory_indices(
            frame_index=frame_index,
            memory_bank=memory_bank,
            unselected_conditioning=unselected_conditioning,
            num_frames=num_frames,
            track_in_reverse=track_in_reverse,
        )
        for temporal_position, source_index, output in selected_non_conditioning:
            spatial_entries.append((temporal_position, output, False, source_index))

        memory_tokens: list[Tensor] = []
        memory_positions: list[Tensor] = []
        source_indices: list[int] = []
        for temporal_position, output, is_conditioning, stored_source_index in spatial_entries:
            if output is None or output.mask_memory is None:
                continue
            memory = output.mask_memory
            features = memory.features.to(self.device, non_blocking=True)
            positions = memory.position_encodings[-1].to(self.device, non_blocking=True)
            if features.ndim != 4 or positions.shape != features.shape:
                raise ValueError("stored memory feature and positional-encoding shapes must match")
            if features.size(0) != batch_size or features.size(1) != self.mem_dim:
                raise ValueError(
                    "stored memory batch/channel dimensions do not match current frame"
                )
            memory_tokens.append(features.flatten(2).permute(2, 0, 1))
            temporal_index = 0 if is_conditioning else temporal_position
            memory_positions.append(
                positions.flatten(2).permute(2, 0, 1)
                + self.maskmem_tpos_enc[self.num_maskmem - temporal_index - 1]
            )
            if stored_source_index is not None:
                source_indices.append(stored_source_index)

        pointer_tokens, pointer_positions = self._collect_object_pointer_tokens(
            frame_index=frame_index,
            memory_bank=memory_bank,
            selected_conditioning=selected_conditioning,
            unselected_conditioning=unselected_conditioning,
            num_frames=num_frames,
            track_in_reverse=track_in_reverse,
            batch_size=batch_size,
        )
        if pointer_tokens is not None and pointer_positions is not None:
            memory_tokens.append(pointer_tokens)
            memory_positions.append(pointer_positions)
            pointer_token_count = pointer_tokens.size(0)
        else:
            pointer_token_count = 0
        if not memory_tokens:
            raise RuntimeError(
                "selected tracker history has neither encoded spatial memory nor object pointers"
            )
        prompt = torch.cat(memory_tokens, dim=0)
        prompt_positions = torch.cat(memory_positions, dim=0)
        encoded = self.transformer.encoder(
            src=[current_vision_features],
            src_key_padding_mask=[None],
            src_pos=[current_vision_positions],
            prompt=prompt,
            prompt_pos=prompt_positions,
            prompt_key_padding_mask=None,
            feat_sizes=[feature_size],
            num_obj_ptr_tokens=pointer_token_count,
        )
        encoded_memory = encoded["memory"]
        if not isinstance(encoded_memory, Tensor):
            raise RuntimeError("tracker transformer did not return a memory tensor")
        return MemoryConditioningResult(
            features=encoded_memory.permute(1, 2, 0).reshape(
                batch_size,
                self.hidden_dim,
                height,
                width,
            ),
            source_frame_indices=tuple(source_indices),
            object_pointer_token_count=pointer_token_count,
        )

    def _select_closest_conditioning_frames(
        self,
        frame_index: int,
        conditioning: Mapping[int, TrackerFrameOutput],
    ) -> tuple[dict[int, TrackerFrameOutput], dict[int, TrackerFrameOutput]]:
        """Port the reference's closest-conditioning-frame selection exactly."""
        maximum = self.max_cond_frames_in_attention
        if maximum == -1 or len(conditioning) <= maximum:
            return dict(conditioning), {}
        selected: dict[int, TrackerFrameOutput] = {}
        if self.keep_first_conditioning_frame:
            first = min((index for index in conditioning if index < frame_index), default=None)
            if first is None:
                first = max((index for index in conditioning if index > frame_index), default=None)
            if first is not None:
                selected[first] = conditioning[first]
        before = max((index for index in conditioning if index < frame_index), default=None)
        if before is not None:
            selected[before] = conditioning[before]
        after = min((index for index in conditioning if index >= frame_index), default=None)
        if after is not None:
            selected[after] = conditioning[after]
        remaining = maximum - len(selected)
        for index in sorted(
            (index for index in conditioning if index not in selected),
            key=lambda index: abs(index - frame_index),
        )[:remaining]:
            selected[index] = conditioning[index]
        unselected = {
            index: output for index, output in conditioning.items() if index not in selected
        }
        return selected, unselected

    def _select_non_conditioning_memory_indices(
        self,
        *,
        frame_index: int,
        memory_bank: TrackerMemoryBank,
        unselected_conditioning: Mapping[int, TrackerFrameOutput],
        num_frames: int,
        track_in_reverse: bool,
    ) -> list[tuple[int, int, TrackerFrameOutput | None]]:
        """Choose the last v1 non-conditioning spatial-memory frames."""
        stride = 1 if self.training else self.memory_temporal_stride
        valid_indices = (
            self._filter_memory_frames(
                frame_index=frame_index,
                memory_bank=memory_bank,
                num_frames=num_frames,
                stride=stride,
                track_in_reverse=track_in_reverse,
            )
            if self.use_memory_selection
            else []
        )
        selected: list[tuple[int, int, TrackerFrameOutput | None]] = []
        for temporal_position in range(1, self.num_maskmem):
            relative_frame = self.num_maskmem - temporal_position
            if self.use_memory_selection:
                if relative_frame > len(valid_indices):
                    continue
                source_index = valid_indices[-relative_frame]
            elif relative_frame == 1:
                source_index = (
                    frame_index + relative_frame
                    if track_in_reverse
                    else frame_index - relative_frame
                )
            elif track_in_reverse:
                source_index = -(-(frame_index + 2) // stride) * stride
                source_index += (relative_frame - 2) * stride
            else:
                source_index = ((frame_index - 2) // stride) * stride
                source_index -= (relative_frame - 2) * stride
            output = memory_bank.non_conditioning_frames.get(
                source_index,
                unselected_conditioning.get(source_index),
            )
            selected.append((temporal_position, source_index, output))
        return selected

    def _collect_object_pointer_tokens(
        self,
        *,
        frame_index: int,
        memory_bank: TrackerMemoryBank,
        selected_conditioning: Mapping[int, TrackerFrameOutput],
        unselected_conditioning: Mapping[int, TrackerFrameOutput],
        num_frames: int,
        track_in_reverse: bool,
        batch_size: int,
    ) -> tuple[Tensor | None, Tensor | None]:
        """Flatten selected frame pointers into the memory-width token stream."""
        sign = -1 if track_in_reverse else 1
        if self.training:
            pointer_conditioning = selected_conditioning
        else:
            pointer_conditioning = {
                source_index: output
                for source_index, output in selected_conditioning.items()
                if (
                    source_index >= frame_index
                    if track_in_reverse
                    else source_index <= frame_index
                )
            }
        pointer_entries: list[tuple[int, Tensor]] = [
            ((frame_index - source_index) * sign, output.object_pointer)
            for source_index, output in pointer_conditioning.items()
        ]
        max_pointer_frames = min(num_frames, self.max_object_pointers_in_encoder)
        if self.use_memory_selection:
            valid_indices = self._filter_memory_frames(
                frame_index=frame_index,
                memory_bank=memory_bank,
                num_frames=num_frames,
                stride=1 if self.training else self.memory_temporal_stride,
                track_in_reverse=track_in_reverse,
            )
        else:
            valid_indices = []
        for temporal_difference in range(1, max_pointer_frames):
            if self.use_memory_selection:
                if temporal_difference > len(valid_indices):
                    break
                source_index = valid_indices[-temporal_difference]
            else:
                source_index = (
                    frame_index + temporal_difference
                    if track_in_reverse
                    else frame_index - temporal_difference
                )
                if source_index < 0 or source_index >= num_frames:
                    break
            output = memory_bank.non_conditioning_frames.get(
                source_index,
                unselected_conditioning.get(source_index),
            )
            if output is not None:
                pointer_entries.append((temporal_difference, output.object_pointer))
        if not pointer_entries:
            return None, None
        relative_positions, pointers = zip(*pointer_entries, strict=True)
        pointer_tokens = torch.stack([pointer.to(self.device) for pointer in pointers], dim=0)
        if pointer_tokens.shape != (len(pointer_entries), batch_size, self.hidden_dim):
            raise ValueError(
                "stored object pointers do not match the current tracker batch/dimension"
            )
        positions = self._temporal_pointer_positions(
            relative_positions,
            max_abs_position=max_pointer_frames,
        ).unsqueeze(1).expand(-1, batch_size, -1)
        if self.mem_dim < self.hidden_dim:
            chunks = self.hidden_dim // self.mem_dim
            pointer_tokens = pointer_tokens.reshape(
                -1,
                batch_size,
                chunks,
                self.mem_dim,
            )
            pointer_tokens = pointer_tokens.permute(0, 2, 1, 3).flatten(0, 1)
            positions = positions.repeat_interleave(chunks, dim=0)
        return pointer_tokens, positions

    def _temporal_pointer_positions(
        self,
        relative_positions: tuple[int, ...],
        *,
        max_abs_position: int,
    ) -> Tensor:
        """Encode pointer time offsets with the reference 1-D sine embedding."""
        normalizer = max(1, max_abs_position - 1)
        positions = torch.tensor(relative_positions, device=self.device, dtype=torch.float32)
        positions = positions / normalizer
        half_dimension = self.hidden_dim // 2
        dimensions = torch.arange(half_dimension, dtype=torch.float32, device=self.device)
        dimensions = 10_000 ** (
            2 * torch.div(dimensions, 2, rounding_mode="floor") / half_dimension
        )
        sine_embedding = torch.cat(
            ((positions[:, None] / dimensions).sin(), (positions[:, None] / dimensions).cos()),
            dim=-1,
        )
        return cast(Tensor, self.obj_ptr_tpos_proj(sine_embedding))

    def _filter_memory_frames(
        self,
        *,
        frame_index: int,
        memory_bank: TrackerMemoryBank,
        num_frames: int,
        stride: int,
        track_in_reverse: bool,
    ) -> list[int]:
        """Select confidence-qualified recent non-conditioning frame indices."""
        if (frame_index == 0 and not track_in_reverse) or (
            frame_index == num_frames - 1 and track_in_reverse
        ):
            return []
        maximum = min(num_frames, self.max_object_pointers_in_encoder)
        start = frame_index + 1 if track_in_reverse else frame_index - 1
        stop = num_frames if track_in_reverse else 0
        step = stride if track_in_reverse else -stride
        required_index = frame_index + 1 if track_in_reverse else frame_index - 1
        valid: list[int] = []
        for source_index in range(start, stop, step):
            output = memory_bank.non_conditioning_frames.get(source_index)
            if output is None or output.effective_iou_score is None:
                continue
            score = output.effective_iou_score
            if score.numel() != 1:
                raise ValueError("effective_iou_score must be a scalar tensor")
            if bool(score > self.memory_selection_threshold):
                valid.insert(0, source_index)
            if len(valid) >= maximum - 1:
                break
        if required_index not in valid:
            valid.append(required_index)
        return valid

    def _validate_visual_tokens(
        self,
        tokens: Tensor,
        feature_size: tuple[int, int],
    ) -> int:
        """Validate sequence-first visual tokens and return their batch size."""
        height, width = feature_size
        if height <= 0 or width <= 0:
            raise ValueError("feature_size must contain positive dimensions")
        if (
            tokens.ndim != 3
            or tokens.shape[0] != height * width
            or tokens.shape[2] != self.hidden_dim
        ):
            raise ValueError(
                "current_vision_features must have shape "
                f"[{height * width}, batch, {self.hidden_dim}]"
            )
        if tokens.size(1) == 0:
            raise ValueError("tracker batch must not be empty")
        return tokens.size(1)

    @staticmethod
    def _normalize_object_scores(scores: Tensor, batch_size: int) -> Tensor:
        """Normalize accepted object-score layouts to ``[batch, 1]``."""
        if scores.ndim == 1:
            scores = scores.unsqueeze(1)
        if scores.ndim != 2 or scores.shape != (batch_size, 1):
            raise ValueError("object_score_logits must have shape [batch] or [batch, 1]")
        return scores


def build_tracker_memory_core(
    config: TrackerMemoryConfig = DEFAULT_TRACKER_MEMORY_CONFIG,
) -> TrackerMemoryCore:
    """Build an unloaded native v1 temporal core for a future strict loader."""
    return TrackerMemoryCore(config)
