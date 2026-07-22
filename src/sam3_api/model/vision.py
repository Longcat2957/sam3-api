# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from facebookresearch/sam3 at commit
# 46957e47805eaa273f4aa7bbbd25a88bca9108ce, sam3/model/vitdet.py.
# Adapted code remains subject to the SAM License distributed with this service.

"""Checkpoint-compatible ViTDet vision backbone for reconstructed SAM 3 inference.

This module preserves the parameter hierarchy used by the native ``sam3.pt``
checkpoint while using only PyTorch primitives.  In particular, it has no
runtime dependency on timm, FlashAttention, Triton, or the upstream package.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from typing import cast

import torch
import torch.nn.functional as functional
from torch import Tensor, nn
from torch.utils import checkpoint

from .core.data import NestedTensor
from .core.model_misc import AttentionType, LayerScale
from .core.ops import addmm_act
from .core.rope import (
    VisionRotaryEmbeddingVE,
    apply_rotary_enc,
    apply_rotary_enc_real,
    compute_axial_cis,
)

type NormFactory = Callable[[int], nn.Module]
type TensorInput = Tensor | NestedTensor


def trunc_normal_(
    tensor: Tensor,
    mean: float = 0.0,
    std: float = 1.0,
    a: float = -2.0,
    b: float = 2.0,
) -> Tensor:
    """Use PyTorch's native truncated normal initializer in timm's place."""
    return nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b)


class DropPath(nn.Module):
    """Per-sample stochastic depth compatible with timm's parameter-free layer."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        """Store the probability of dropping an entire residual path."""
        super().__init__()
        if not 0.0 <= drop_prob < 1.0:
            raise ValueError("drop_prob must be in [0, 1)")
        self.drop_prob = drop_prob

    def forward(self, x: Tensor) -> Tensor:
        """Apply stochastic depth only while the module is in training mode."""
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class Mlp(nn.Module):
    """The ViT feed-forward block, retaining native checkpoint attribute names."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer: Callable[[], nn.Module] = nn.GELU,
        norm_layer: Callable[[int], nn.Module] | None = None,
        bias: bool | tuple[bool, bool] = True,
        drop: float | tuple[float, float] = 0.0,
        use_conv: bool = False,
    ) -> None:
        """Create the SAM 3 MLP projections and dropout/norm layers."""
        super().__init__()
        output_features = in_features if out_features is None else out_features
        hidden = in_features if hidden_features is None else hidden_features
        biases = (bias, bias) if isinstance(bias, bool) else bias
        drop_probs = (drop, drop) if isinstance(drop, (int, float)) else drop
        if use_conv:
            self.fc1: nn.Module = nn.Conv2d(in_features, hidden, kernel_size=1, bias=biases[0])
            self.fc2: nn.Module = nn.Conv2d(hidden, output_features, kernel_size=1, bias=biases[1])
        else:
            self.fc1 = nn.Linear(in_features, hidden, bias=biases[0])
            self.fc2 = nn.Linear(hidden, output_features, bias=biases[1])
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop_probs[0])
        self.norm: nn.Module = nn.Identity() if norm_layer is None else norm_layer(hidden)
        self.drop2 = nn.Dropout(drop_probs[1])

    def forward(self, x: Tensor) -> Tensor:
        """Run the inference-fused first linear layer followed by the second projection."""
        if not isinstance(self.fc1, nn.Linear) or not isinstance(self.fc2, nn.Linear):
            raise TypeError("the SAM 3 ViT inference path supports linear MLP projections only")
        x = addmm_act(type(self.act), self.fc1, x)
        x = cast(Tensor, self.drop1(x))
        x = cast(Tensor, self.norm(x))
        # The upstream path normally runs inside CUDA bfloat16 AMP.  Its fused
        # first projection always returns bfloat16, while this second projection
        # keeps checkpoint-loaded weights in their module dtype.  AMP handles
        # that conversion automatically; doing it explicitly here makes the
        # same inference-only path usable for CPU smoke tests and no-AMP tools.
        if x.dtype != self.fc2.weight.dtype:
            x = x.to(self.fc2.weight.dtype)
        x = cast(Tensor, self.fc2(x))
        return cast(Tensor, self.drop2(x))


def window_partition(x: Tensor, window_size: int) -> tuple[Tensor, tuple[int, int]]:
    """Partition ``(batch, height, width, channels)`` features into padded windows."""
    batch, height, width, channels = x.shape
    pad_height = (window_size - height % window_size) % window_size
    pad_width = (window_size - width % window_size) % window_size
    if pad_height > 0 or pad_width > 0:
        x = functional.pad(x, (0, 0, 0, pad_width, 0, pad_height))
    padded_height, padded_width = height + pad_height, width + pad_width
    x = x.view(
        batch,
        padded_height // window_size,
        window_size,
        padded_width // window_size,
        window_size,
        channels,
    )
    windows = x.permute(0, 1, 3, 2, 4, 5).reshape(-1, window_size, window_size, channels)
    return windows, (padded_height, padded_width)


def window_unpartition(
    windows: Tensor,
    window_size: int,
    pad_hw: tuple[int, int],
    hw: tuple[int, int],
) -> Tensor:
    """Reverse :func:`window_partition` and remove any padding."""
    padded_height, padded_width = pad_hw
    height, width = hw
    batch = windows.shape[0] // (padded_height * padded_width // window_size // window_size)
    x = windows.reshape(
        batch,
        padded_height // window_size,
        padded_width // window_size,
        window_size,
        window_size,
        -1,
    )
    x = x.permute(0, 1, 3, 2, 4, 5).reshape(batch, padded_height, padded_width, -1)
    return x[:, :height, :width, :] if padded_height > height or padded_width > width else x


def get_rel_pos(q_size: int, k_size: int, rel_pos: Tensor) -> Tensor:
    """Interpolate and index one-dimensional relative positional embeddings."""
    max_relative_distance = int(2 * max(q_size, k_size) - 1)
    if rel_pos.shape[0] != max_relative_distance:
        resized = functional.interpolate(
            rel_pos.reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
            size=max_relative_distance,
            mode="linear",
            align_corners=False,
        )
        resized = resized.reshape(-1, max_relative_distance).permute(1, 0)
    else:
        resized = rel_pos
    query_coordinates = torch.arange(q_size, device=rel_pos.device)[:, None] * max(
        k_size / q_size, 1.0
    )
    key_coordinates = torch.arange(k_size, device=rel_pos.device)[None, :] * max(
        q_size / k_size, 1.0
    )
    relative_coordinates = (query_coordinates - key_coordinates) + (k_size - 1) * max(
        q_size / k_size, 1.0
    )
    return resized[relative_coordinates.long()]


def get_abs_pos(
    abs_pos: Tensor,
    has_cls_token: bool,
    hw: tuple[int, int],
    retain_cls_token: bool = False,
    tiling: bool = False,
) -> Tensor:
    """Resize/tile pretrained absolute position embeddings to a feature-map shape."""
    if retain_cls_token and not has_cls_token:
        raise ValueError("retaining a class token requires a pretrained class token")
    height, width = hw
    class_position: Tensor | None = None
    spatial_positions = abs_pos
    if has_cls_token:
        class_position = abs_pos[:, :1]
        spatial_positions = abs_pos[:, 1:]
    pretrain_side = int(math.sqrt(spatial_positions.shape[1]))
    if pretrain_side * pretrain_side != spatial_positions.shape[1]:
        raise ValueError("absolute position embedding must have a square spatial grid")

    if pretrain_side != height or pretrain_side != width:
        resized = spatial_positions.reshape(1, pretrain_side, pretrain_side, -1).permute(0, 3, 1, 2)
        if tiling:
            repeats = [1, 1] + [
                target // source + 1
                for target, source in zip((height, width), resized.shape[2:], strict=True)
            ]
            resized = resized.tile(repeats)[:, :, :height, :width]
        else:
            resized = functional.interpolate(
                resized,
                size=(height, width),
                mode="bicubic",
                align_corners=False,
            )
        flattened = resized.permute(0, 2, 3, 1).reshape(1, height * width, -1)
        if retain_cls_token:
            if class_position is None:
                raise AssertionError("class position is required")
            return torch.cat((class_position, flattened), dim=1)
        return resized.permute(0, 2, 3, 1)

    if retain_cls_token:
        if class_position is None:
            raise AssertionError("class position is required")
        return torch.cat((class_position, spatial_positions), dim=1)
    return spatial_positions.reshape(1, height, width, -1)


def concat_rel_pos(
    q: Tensor,
    k: Tensor,
    q_hw: tuple[int, int],
    k_hw: tuple[int, int],
    rel_pos_h: Tensor,
    rel_pos_w: Tensor,
    rescale: bool = False,
    relative_coords: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Append relative-position channels so dot products include position biases."""
    q_height, q_width = q_hw
    k_height, k_width = k_hw
    if q_height != q_width or k_height != k_width:
        raise ValueError("SAM 3 relative-position attention expects square feature maps")
    if relative_coords is None:
        relative_h = get_rel_pos(q_height, k_height, rel_pos_h)
        relative_w = get_rel_pos(q_width, k_width, rel_pos_w)
    else:
        relative_h = rel_pos_h[relative_coords]
        relative_w = rel_pos_w[relative_coords]

    batch, _, dim = q.shape
    reshaped_q = q.reshape(batch, q_height, q_width, dim)
    old_scale = dim**0.5
    new_scale = (dim + k_height + k_width) ** 0.5 if rescale else old_scale
    scale_ratio = new_scale / old_scale
    relative_height = torch.einsum("bhwc,hkc->bhwk", reshaped_q, relative_h) * new_scale
    relative_width = torch.einsum("bhwc,wkc->bhwk", reshaped_q, relative_w) * new_scale
    eye_height = torch.eye(k_height, dtype=q.dtype, device=q.device)
    eye_width = torch.eye(k_width, dtype=q.dtype, device=q.device)
    eye_height = eye_height.view(1, k_height, 1, k_height).expand(
        batch, k_height, k_width, k_height
    )
    eye_width = eye_width.view(1, 1, k_width, k_width).expand(batch, k_height, k_width, k_width)
    q_out = torch.cat((reshaped_q * scale_ratio, relative_height, relative_width), dim=-1).view(
        batch, q_height * q_width, -1
    )
    k_out = torch.cat((k.view(batch, k_height, k_width, -1), eye_height, eye_width), dim=-1).view(
        batch, k_height * k_width, -1
    )
    return q_out, k_out


class PatchEmbed(nn.Module):
    """Image-to-patch projection retaining the native ``proj`` state-dict name."""

    def __init__(
        self,
        kernel_size: tuple[int, int] = (16, 16),
        stride: tuple[int, int] = (16, 16),
        padding: tuple[int, int] = (0, 0),
        in_chans: int = 3,
        embed_dim: int = 768,
        bias: bool = True,
    ) -> None:
        """Create the patch convolution."""
        super().__init__()
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return channels-last patch features: ``(batch, height, width, channels)``."""
        return cast(Tensor, self.proj(x)).permute(0, 2, 3, 1)


class Attention(nn.Module):
    """ViT multi-head attention with relative and rotary position support."""

    freqs_cis: Tensor | None
    freqs_cis_real: Tensor
    freqs_cis_imag: Tensor
    relative_coords: Tensor
    rope: VisionRotaryEmbeddingVE

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        use_rel_pos: bool = False,
        rel_pos_zero_init: bool = True,
        input_size: tuple[int, int] | None = None,
        attn_type: str = AttentionType.Vanilla,
        cls_token: bool = False,
        use_rope: bool = False,
        rope_theta: float = 10000.0,
        rope_pt_size: tuple[int, int] | None = None,
        rope_interp: bool = False,
        rope_tiled: bool = False,
        use_ve_rope: bool = False,
        use_fa3: bool = False,
        use_rope_real: bool = False,
    ) -> None:
        """Create qkv/projection layers and deterministic rotary frequency buffers."""
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.cls_token = cls_token
        self.attn_type = attn_type
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.use_rel_pos = use_rel_pos
        self.input_size = input_size
        self.use_rope = use_rope
        self.rope_theta = rope_theta
        self.rope_pt_size = rope_pt_size
        self.rope_interp = rope_interp
        self.rope_tiled = rope_tiled
        self.use_ve_rope = use_ve_rope
        self.use_fa3 = use_fa3
        self.use_rope_real = use_rope_real
        self._setup_rel_pos(rel_pos_zero_init)
        self._setup_rope_freqs()

    def _setup_rel_pos(self, rel_pos_zero_init: bool) -> None:
        """Create relative-position parameters and index buffer when requested."""
        if not self.use_rel_pos:
            self.rel_pos_h = None
            self.rel_pos_w = None
            return
        if self.input_size is None or self.cls_token:
            raise ValueError("relative positions require spatial inputs without a class token")
        self.rel_pos_h = nn.Parameter(torch.zeros(2 * self.input_size[0] - 1, self.head_dim))
        self.rel_pos_w = nn.Parameter(torch.zeros(2 * self.input_size[1] - 1, self.head_dim))
        if not rel_pos_zero_init:
            trunc_normal_(self.rel_pos_h, std=0.02)
            trunc_normal_(self.rel_pos_w, std=0.02)
        height, width = self.input_size
        query_coords = torch.arange(height)[:, None]
        key_coords = torch.arange(width)[None, :]
        self.register_buffer("relative_coords", (query_coords - key_coords + height - 1).long())

    def _setup_rope_freqs(self) -> None:
        """Create native 2D RoPE buffers in the state-dict layout expected by SAM 3."""
        if not self.use_rope:
            self.freqs_cis = None
            return
        if self.input_size is None:
            raise ValueError("rotary positions require an input_size")
        if self.rope_pt_size is None:
            self.rope_pt_size = self.input_size
        if self.use_ve_rope:
            if self.rope_tiled:
                raise ValueError("VE RoPE does not support tiled frequencies")
            self.rope = VisionRotaryEmbeddingVE(
                dim=self.head_dim // 2,
                seq_len=self.input_size[0],
                pt_seq_len=self.rope_pt_size[0],
            )
            return

        if self.rope_pt_size != self.input_size and self.rope_tiled:
            if self.rope_interp:
                raise ValueError("tiled and interpolated RoPE cannot both be enabled")
            frequencies = compute_axial_cis(
                dim=self.head_dim,
                end_x=self.rope_pt_size[0],
                end_y=self.rope_pt_size[1],
                theta=self.rope_theta,
            )
            repeats_height = self.input_size[0] // self.rope_pt_size[0]
            repeats_width = self.input_size[1] // self.rope_pt_size[1]
            if (
                repeats_height < 1
                or repeats_width < 1
                or self.input_size[0] % self.rope_pt_size[0] != 0
                or self.input_size[1] % self.rope_pt_size[1] != 0
            ):
                raise ValueError("input_size must be divisible by tiled rope_pt_size")
            frequencies = (
                frequencies.reshape(self.rope_pt_size[0], self.rope_pt_size[1], -1)
                .tile(repeats_height, repeats_width, 1)
                .reshape(-1, frequencies.shape[-1])
            )
        else:
            scale_position = self.rope_pt_size[0] / self.input_size[0] if self.rope_interp else 1.0
            frequencies = compute_axial_cis(
                dim=self.head_dim,
                end_x=self.input_size[0],
                end_y=self.input_size[1],
                theta=self.rope_theta,
                scale_pos=scale_position,
            )
        if self.cls_token:
            zeros = torch.zeros(self.head_dim // 2, dtype=torch.float32, device=frequencies.device)
            class_frequencies = torch.polar(torch.ones_like(zeros), zeros)[None, :]
            frequencies = torch.cat((class_frequencies, frequencies), dim=0)
        self.register_buffer("freqs_cis", frequencies)
        if self.use_rope_real:
            self.register_buffer("freqs_cis_real", frequencies.real)
            self.register_buffer("freqs_cis_imag", frequencies.imag)

    def _apply_rope(self, q: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
        """Apply configured RoPE while retaining the source dtype on output."""
        if not self.use_rope:
            return q, k
        if self.use_ve_rope:
            dtype = q.dtype
            return self.rope(q).to(dtype), self.rope(k).to(dtype)
        frequencies = self.freqs_cis
        if frequencies is None:
            raise AssertionError("rotary frequencies were not initialized")
        if self.use_rope_real:
            return apply_rotary_enc_real(q, k, self.freqs_cis_real, self.freqs_cis_imag)
        return apply_rotary_enc(q, k, frequencies)

    def forward(self, x: Tensor) -> Tensor:
        """Apply self-attention to spatial or class-token-preserving feature tensors."""
        class_count = 1 if self.cls_token else 0
        if x.ndim == 4:
            batch, height, width, _ = x.shape
            if class_count != 0:
                raise ValueError("spatial attention cannot include a separate class token")
            length = height * width
            spatial_input = True
        elif x.ndim == 3:
            batch, length, _ = x.shape
            side = int(math.sqrt(length - class_count))
            height = width = side
            spatial_input = False
        else:
            raise ValueError("attention expects rank-3 or rank-4 feature tensors")

        qkv = cast(Tensor, self.qkv(x)).reshape(batch, length, 3, self.num_heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self._apply_rope(q, k)
        if self.use_rel_pos:
            if self.rel_pos_h is None or self.rel_pos_w is None:
                raise AssertionError("relative position parameters were not initialized")
            q, k = concat_rel_pos(
                q.flatten(0, 1),
                k.flatten(0, 1),
                (height, width),
                (height, width),
                self.rel_pos_h,
                self.rel_pos_w,
                rescale=True,
                relative_coords=self.relative_coords,
            )
            q = q.reshape(batch, self.num_heads, height * width, -1)
            k = k.reshape(batch, self.num_heads, height * width, -1)
        if self.attn_type != AttentionType.Vanilla:
            raise NotImplementedError(f"unsupported attention type: {self.attn_type}")
        # ``use_fa3`` remains a constructor compatibility flag.  Native PyTorch
        # SDPA is intentionally used for every configuration in this service.
        attended = functional.scaled_dot_product_attention(q, k, v)
        if spatial_input:
            output = (
                attended.view(batch, self.num_heads, height, width, -1)
                .permute(0, 2, 3, 1, 4)
                .reshape(batch, height, width, -1)
            )
        else:
            output = (
                attended.view(batch, self.num_heads, length, -1)
                .permute(0, 2, 1, 3)
                .reshape(batch, length, -1)
            )
        return cast(Tensor, self.proj(output))


class Block(nn.Module):
    """Transformer block with optional non-overlapping window attention."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_path: float = 0.0,
        norm_layer: NormFactory = nn.LayerNorm,
        act_layer: Callable[[], nn.Module] = nn.GELU,
        use_rel_pos: bool = False,
        rel_pos_zero_init: bool = True,
        window_size: int = 0,
        input_size: tuple[int, int] | None = None,
        use_rope: bool = False,
        rope_pt_size: tuple[int, int] | None = None,
        rope_tiled: bool = False,
        rope_interp: bool = False,
        use_ve_rope: bool = False,
        cls_token: bool = False,
        dropout: float = 0.0,
        init_values: float | None = None,
        attn_type: str = AttentionType.Vanilla,
        use_fa3: bool = False,
        use_rope_real: bool = False,
    ) -> None:
        """Create attention/MLP residual branches in the native attribute layout."""
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            use_rel_pos=use_rel_pos,
            rel_pos_zero_init=rel_pos_zero_init,
            input_size=input_size if window_size == 0 else (window_size, window_size),
            attn_type=attn_type,
            use_rope=use_rope,
            rope_pt_size=rope_pt_size,
            rope_tiled=rope_tiled,
            rope_interp=rope_interp,
            use_ve_rope=use_ve_rope,
            cls_token=cls_token,
            use_fa3=use_fa3,
            use_rope_real=use_rope_real,
        )
        self.ls1: nn.Module = (
            LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        )
        self.drop_path: nn.Module = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=(dropout, 0.0),
        )
        self.ls2: nn.Module = (
            LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        )
        self.dropout = nn.Dropout(dropout)
        self.window_size = window_size

    def forward(self, x: Tensor) -> Tensor:
        """Apply attention then MLP residual updates."""
        shortcut = x
        normalized = cast(Tensor, self.norm1(x))
        if self.window_size > 0:
            height, width = normalized.shape[1], normalized.shape[2]
            normalized, padded_hw = window_partition(normalized, self.window_size)
        attended = cast(Tensor, self.ls1(self.attn(normalized)))
        if self.window_size > 0:
            attended = window_unpartition(attended, self.window_size, padded_hw, (height, width))
        x = shortcut + cast(Tensor, self.dropout(cast(Tensor, self.drop_path(attended))))
        mlp_output = cast(Tensor, self.mlp(cast(Tensor, self.norm2(x))))
        mlp_output = cast(Tensor, self.ls2(mlp_output))
        return x + cast(Tensor, self.dropout(cast(Tensor, self.drop_path(mlp_output))))


class ViT(nn.Module):
    """ViTDet trunk used by SAM 3's detector and interactive image FPN heads."""

    def __init__(
        self,
        img_size: int = 1024,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_path_rate: float = 0.0,
        norm_layer: NormFactory | str = "LayerNorm",
        act_layer: Callable[[], nn.Module] = nn.GELU,
        use_abs_pos: bool = True,
        tile_abs_pos: bool = True,
        rel_pos_blocks: tuple[int, ...] | bool = (2, 5, 8, 11),
        rel_pos_zero_init: bool = True,
        window_size: int = 14,
        global_att_blocks: tuple[int, ...] = (2, 5, 8, 11),
        use_rope: bool = False,
        use_tiled_rope: bool = False,
        rope_pt_size: int | None = None,
        use_interp_rope: bool = False,
        use_ve_rope: bool = False,
        use_act_checkpoint: bool = True,
        pretrain_img_size: int = 224,
        pretrain_use_cls_token: bool = True,
        retain_cls_token: bool = True,
        dropout: float = 0.0,
        return_interm_layers: bool = False,
        init_values: float | None = None,
        attn_type: str = AttentionType.Vanilla,
        ln_pre: bool = False,
        ln_post: bool = False,
        bias_patch_embed: bool = True,
        compile_mode: str | None = None,
        use_fa3: bool = False,
        use_rope_real: bool = False,
    ) -> None:
        """Construct a ViT with defaults matching the upstream source API."""
        super().__init__()
        self.pretrain_use_cls_token = pretrain_use_cls_token
        window_block_indexes = [index for index in range(depth) if index not in global_att_blocks]
        self.full_attn_ids = list(global_att_blocks)
        self.rel_pos_blocks = [False] * depth
        if isinstance(rel_pos_blocks, bool):
            if rel_pos_blocks:
                self.rel_pos_blocks = [True] * depth
        else:
            for index in rel_pos_blocks:
                self.rel_pos_blocks[index] = True

        self.retain_cls_token = retain_cls_token
        if retain_cls_token:
            if not pretrain_use_cls_token or window_block_indexes or any(self.rel_pos_blocks):
                raise ValueError("class-token ViT does not support windows or relative positions")
            self.class_embedding = nn.Parameter(embed_dim**-0.5 * torch.randn(1, 1, embed_dim))

        norm_factory: NormFactory
        if isinstance(norm_layer, str):
            norm_class = cast(type[nn.Module], getattr(nn, norm_layer))
            norm_factory = partial(norm_class, eps=1e-5)
        else:
            norm_factory = norm_layer
        self.patch_embed = PatchEmbed(
            kernel_size=(patch_size, patch_size),
            stride=(patch_size, patch_size),
            in_chans=in_chans,
            embed_dim=embed_dim,
            bias=bias_patch_embed,
        )
        self.tile_abs_pos = tile_abs_pos
        self.use_abs_pos = use_abs_pos
        if tile_abs_pos and not use_abs_pos:
            raise ValueError("tiled absolute positions require use_abs_pos=True")
        if use_abs_pos:
            num_patches = (pretrain_img_size // patch_size) ** 2
            num_positions = num_patches + 1 if pretrain_use_cls_token else num_patches
            self.pos_embed: nn.Parameter | None = nn.Parameter(
                torch.zeros(1, num_positions, embed_dim)
            )
        else:
            self.pos_embed = None

        depth_rates = [value.item() for value in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList()
        for index in range(depth):
            block = Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop_path=depth_rates[index],
                norm_layer=norm_factory,
                act_layer=act_layer,
                use_rel_pos=self.rel_pos_blocks[index],
                rel_pos_zero_init=rel_pos_zero_init,
                window_size=window_size if index in window_block_indexes else 0,
                input_size=(img_size // patch_size, img_size // patch_size),
                use_rope=use_rope,
                rope_pt_size=(window_size, window_size)
                if rope_pt_size is None
                else (rope_pt_size, rope_pt_size),
                rope_tiled=use_tiled_rope,
                use_ve_rope=use_ve_rope,
                rope_interp=use_interp_rope,
                cls_token=retain_cls_token,
                dropout=dropout,
                init_values=init_values,
                attn_type=attn_type,
                use_fa3=use_fa3,
                use_rope_real=use_rope_real,
            )
            self.blocks.append(block)
        self.use_act_checkpoint = use_act_checkpoint
        self.return_interm_layers = return_interm_layers
        self.channel_list = (
            [embed_dim] * len(self.full_attn_ids) if return_interm_layers else [embed_dim]
        )
        if self.pos_embed is not None:
            trunc_normal_(self.pos_embed, std=0.02)
        self.ln_pre: nn.Module = norm_factory(embed_dim) if ln_pre else nn.Identity()
        self.ln_post: nn.Module = norm_factory(embed_dim) if ln_post else nn.Identity()
        self.apply(self._init_weights)
        self._compiled_forward: Callable[[TensorInput], list[Tensor | NestedTensor]] | None = None
        if compile_mode is not None:
            self._compiled_forward = cast(
                Callable[[TensorInput], list[Tensor | NestedTensor]],
                torch.compile(self._forward_impl, mode=compile_mode, fullgraph=True),
            )

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Match upstream construction initialization before checkpoint loading."""
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)

    def forward(self, tensor_list: TensorInput) -> list[Tensor | NestedTensor]:
        """Extract final or configured intermediate ViT feature maps."""
        if self._compiled_forward is not None:
            return self._compiled_forward(tensor_list)
        return self._forward_impl(tensor_list)

    def _forward_impl(self, tensor_list: TensorInput) -> list[Tensor | NestedTensor]:
        """Implement the uncompiled feature extraction path used by :meth:`forward`."""
        if isinstance(tensor_list, NestedTensor):
            x = tensor_list.tensors
            mask = tensor_list.mask
        else:
            x = tensor_list
            mask = None
        x = self.patch_embed(x)
        height, width = x.shape[1], x.shape[2]
        class_count = 0
        if self.retain_cls_token:
            x = torch.cat((self.class_embedding, x.flatten(1, 2)), dim=1)
            class_count = 1
        if self.pos_embed is not None:
            x = x + get_abs_pos(
                self.pos_embed,
                self.pretrain_use_cls_token,
                (height, width),
                self.retain_cls_token,
                tiling=self.tile_abs_pos,
            )
        x = cast(Tensor, self.ln_pre(x))

        outputs: list[Tensor | NestedTensor] = []
        resized_mask: Tensor | None = None
        for index, block in enumerate(self.blocks):
            if self.use_act_checkpoint and self.training:
                x = cast(Tensor, checkpoint.checkpoint(block, x, use_reentrant=False))
            else:
                x = block(x)
            should_emit = index == self.full_attn_ids[-1] or (
                self.return_interm_layers and index in self.full_attn_ids
            )
            if not should_emit:
                continue
            if index == self.full_attn_ids[-1]:
                x = cast(Tensor, self.ln_post(x))
            features = x[:, class_count:]
            if features.ndim == 4:
                features = features.permute(0, 3, 1, 2)
            else:
                side = int(math.sqrt(features.shape[1]))
                features = features.reshape(
                    features.shape[0], side, side, features.shape[-1]
                ).permute(0, 3, 1, 2)
            if isinstance(tensor_list, NestedTensor):
                if mask is not None and bool(mask.any()) and resized_mask is None:
                    resized_mask = functional.interpolate(
                        mask[None].float(), size=features.shape[-2:]
                    ).bool()[0]
                outputs.append(NestedTensor(features, resized_mask))
            else:
                outputs.append(features)
        return outputs

    def get_layer_id(self, layer_name: str) -> int:
        """Return the conventional optimizer layer ID used by the upstream model."""
        num_layers = self.get_num_layers()
        if "rel_pos" in layer_name:
            return num_layers + 1
        if "ln_pre" in layer_name or "pos_embed" in layer_name or "cls_token" in layer_name:
            return 0
        if "patch_embed" in layer_name:
            return 0
        if "blocks" in layer_name:
            return int(layer_name.split("blocks")[1].split(".")[1]) + 1
        return num_layers + 1

    def get_num_layers(self) -> int:
        """Return the number of transformer blocks."""
        return len(self.blocks)
