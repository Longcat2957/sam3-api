# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from facebookresearch/sam3 at commit
# 46957e47805eaa273f4aa7bbbd25a88bca9108ce, sam3/model/memory.py.
# Adapted code remains subject to the SAM License distributed with this service.

"""Checkpoint-compatible spatial-memory encoder primitives for SAM 3 video.

The video tracker turns a frame's mask logits into a compact 64-channel spatial
memory.  This module is deliberately independent from session management and
the interactive SAM head: its public :class:`MemoryEncoding` record is the
small tensor contract passed from one tracked frame to the next.

Only the v1 inference path is retained.  Training-only stochastic depth is an
identity here because the pinned builder constructs these blocks with a zero
drop-path rate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from .core.common import LayerNorm2d
from .core.model_misc import get_clones

__all__ = [
    "CXBlock",
    "MemoryEncoding",
    "SimpleFuser",
    "SimpleMaskDownSampler",
    "SimpleMaskEncoder",
]


@dataclass(frozen=True, slots=True)
class MemoryEncoding:
    """Spatial memory emitted for one video frame.

    ``features`` and every positional encoding use ``[batch, channels, height,
    width]`` layout.  For the pinned SAM 3 v1 profile they are respectively
    ``[B, 64, 72, 72]``.  The tracker flattens them to sequence-first tokens
    only while doing cross-attention on a later frame.
    """

    features: Tensor
    position_encodings: tuple[Tensor, ...]

    def as_upstream_mapping(self) -> dict[str, Tensor | list[Tensor]]:
        """Return the narrow mapping names used by the pinned reference code.

        This adapter is useful only at model-integration boundaries.  Native
        service code should retain the typed record so tensor ownership is
        obvious and accidental session serialization is avoided.
        """
        return {
            "vision_features": self.features,
            "vision_pos_enc": list(self.position_encodings),
        }


class SimpleMaskDownSampler(nn.Module):
    """Progressively reduce a mask to the visual feature grid.

    The default v1 configuration interpolates an input mask to 1152 px and
    applies four stride-2 convolution stages, yielding the 72 x 72 tracker
    grid.  Numeric child names under ``encoder`` intentionally match the
    upstream ``nn.Sequential`` state-dict hierarchy.
    """

    def __init__(
        self,
        *,
        embed_dim: int = 256,
        kernel_size: int = 4,
        stride: int = 4,
        padding: int = 0,
        total_stride: int = 16,
        activation: type[nn.Module] = nn.GELU,
        interpol_size: tuple[int, int] | list[int] | None = None,
        multiplex_count: int = 1,
        starting_out_chan: int = 1,
        input_channel_multiplier: int = 1,
    ) -> None:
        """Build the exact convolution/LayerNorm hierarchy used by v1 memory."""
        super().__init__()
        if (
            embed_dim <= 0
            or kernel_size <= 0
            or stride <= 1
            or total_stride <= 0
            or multiplex_count <= 0
            or starting_out_chan <= 0
            or input_channel_multiplier <= 0
        ):
            raise ValueError("mask-downsampler dimensions and strides must be positive")
        raw_layers = math.log(total_stride, stride)
        num_layers = round(raw_layers)
        if num_layers < 1 or stride**num_layers != total_stride:
            raise ValueError("total_stride must be an exact positive power of stride")
        if interpol_size is not None:
            if len(interpol_size) != 2 or any(dimension <= 0 for dimension in interpol_size):
                raise ValueError("interpol_size must contain two positive dimensions")
            interpolation_height, interpolation_width = interpol_size
            self.interpol_size: tuple[int, int] | None = (
                interpolation_height,
                interpolation_width,
            )
        else:
            self.interpol_size = None

        self.multiplex_count = multiplex_count * input_channel_multiplier
        mask_in_channels = self.multiplex_count
        mask_out_channels = starting_out_chan
        modules: list[nn.Module] = []
        for _ in range(num_layers):
            mask_out_channels *= stride**2
            modules.extend(
                (
                    nn.Conv2d(
                        mask_in_channels,
                        mask_out_channels,
                        kernel_size=kernel_size,
                        stride=stride,
                        padding=padding,
                    ),
                    LayerNorm2d(mask_out_channels),
                    activation(),
                )
            )
            mask_in_channels = mask_out_channels
        modules.append(nn.Conv2d(mask_out_channels, embed_dim, kernel_size=1))
        self.encoder = nn.Sequential(*modules)

    def forward(self, masks: Tensor) -> Tensor:
        """Encode ``[B, channels, H, W]`` masks onto the tracker feature grid."""
        if masks.ndim != 4 or masks.size(1) != self.multiplex_count:
            raise ValueError(
                "mask memory expects [batch, "
                f"{self.multiplex_count}, height, width] input masks"
            )
        if self.interpol_size is not None and tuple(masks.shape[-2:]) != self.interpol_size:
            masks = functional.interpolate(
                masks.float(),
                size=self.interpol_size,
                align_corners=False,
                mode="bilinear",
                antialias=True,
            )
        return cast(Tensor, self.encoder(masks))


class CXBlock(nn.Module):
    """The two ConvNeXt-style residual blocks used by the memory fuser."""

    def __init__(
        self,
        dim: int,
        *,
        kernel_size: int = 7,
        padding: int = 3,
        drop_path: float = 0.0,
        layer_scale_init_value: float = 1e-6,
        use_dwconv: bool = True,
    ) -> None:
        """Create a checkpoint-compatible ConvNeXt-style block."""
        super().__init__()
        if dim <= 0 or kernel_size <= 0 or padding < 0 or drop_path < 0:
            raise ValueError("invalid memory-fuser dimensions")
        if drop_path != 0.0:
            raise ValueError(
                "training-only stochastic depth is not part of the native inference core"
            )
        self.dwconv = nn.Conv2d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=padding,
            groups=dim if use_dwconv else 1,
        )
        self.norm = LayerNorm2d(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma: nn.Parameter | None
        if layer_scale_init_value > 0:
            self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim))
        else:
            self.gamma = None
        # v1 instantiates this with zero drop path.  Identity avoids a timm
        # dependency while preserving state-dict keys (there are none).
        self.drop_path: nn.Module = nn.Identity()

    def forward(self, features: Tensor) -> Tensor:
        """Fuse local spatial context while retaining the input residual."""
        residual = features
        features = self.dwconv(features)
        features = self.norm(features)
        features = features.permute(0, 2, 3, 1)
        features = self.pwconv1(features)
        features = self.act(features)
        features = self.pwconv2(features)
        if self.gamma is not None:
            features = self.gamma * features
        features = features.permute(0, 3, 1, 2)
        return residual + cast(Tensor, self.drop_path(features))


class SimpleFuser(nn.Module):
    """Apply an optional projection followed by cloned spatial fuser blocks."""

    def __init__(
        self,
        layer: nn.Module,
        num_layers: int,
        *,
        dim: int | None = None,
        input_projection: bool = False,
    ) -> None:
        """Create state keys ``proj`` and ``layers.<index>`` like upstream."""
        super().__init__()
        if num_layers < 0:
            raise ValueError("num_layers must not be negative")
        if input_projection:
            if dim is None or dim <= 0:
                raise ValueError("input_projection requires a positive dim")
            self.proj: nn.Module = nn.Conv2d(dim, dim, kernel_size=1)
        else:
            self.proj = nn.Identity()
        self.layers = get_clones(layer, num_layers)

    def forward(self, features: Tensor) -> Tensor:
        """Run the fuser's projection and each residual context block."""
        fused = self.proj(features)
        for layer in self.layers:
            fused = layer(fused)
        return cast(Tensor, fused)


class SimpleMaskEncoder(nn.Module):
    """Fuse visual features with a predicted mask and encode spatial memory."""

    def __init__(
        self,
        *,
        out_dim: int,
        mask_downsampler: nn.Module,
        fuser: nn.Module,
        position_encoding: nn.Module,
        in_dim: int = 256,
    ) -> None:
        """Build the memory-encoder module hierarchy used by tracker checkpoints."""
        super().__init__()
        if out_dim <= 0 or in_dim <= 0:
            raise ValueError("memory encoder channel dimensions must be positive")
        self.mask_downsampler = mask_downsampler
        self.pix_feat_proj = nn.Conv2d(in_dim, in_dim, kernel_size=1)
        self.fuser = fuser
        self.position_encoding = position_encoding
        self.out_proj: nn.Module = nn.Identity()
        if out_dim != in_dim:
            self.out_proj = nn.Conv2d(in_dim, out_dim, kernel_size=1)

    def forward(
        self,
        pixel_features: Tensor,
        masks: Tensor,
        *,
        skip_mask_sigmoid: bool = False,
    ) -> MemoryEncoding:
        """Encode a frame's visual grid and mask logits into spatial memory.

        ``skip_mask_sigmoid`` is used by the tracker after it has already
        applied the v1 mask-temperature/bias transform.  The branch retains
        the original module's standalone behavior for unit-level use.
        """
        if pixel_features.ndim != 4 or masks.ndim != 4:
            raise ValueError("pixel_features and masks must both have four dimensions")
        if pixel_features.size(0) != masks.size(0):
            raise ValueError("pixel_features and masks must share a batch dimension")
        encoded_masks = masks if skip_mask_sigmoid else torch.sigmoid(masks)
        encoded_masks = cast(Tensor, self.mask_downsampler(encoded_masks))
        # The predictor may offload old visual features to CPU.  Match the
        # reference behavior by moving only this frame's feature tensor back
        # to the encoded mask device at the memory-encoder boundary.
        pixel_features = pixel_features.to(encoded_masks.device)
        fused = self.pix_feat_proj(pixel_features) + encoded_masks
        fused = cast(Tensor, self.fuser(fused))
        encoded_features = cast(Tensor, self.out_proj(fused))
        position = cast(Tensor, self.position_encoding(encoded_features)).to(
            encoded_features.dtype
        )
        return MemoryEncoding(
            features=encoded_features,
            position_encodings=(position,),
        )
