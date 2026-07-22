# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from the SAM 3 reference implementation pinned in
# `models.lock.json`.  xFormers and FlashAttention-3 branches are intentionally
# removed; the native PyTorch SDPA path is the supported inference path.

"""Checkpoint-compatible attention and small model utilities for SAM 3."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from enum import Enum, auto
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as functional
from torch import Tensor, nn
from torch.overrides import handle_torch_function, has_torch_function


def inverse_sigmoid(x: Tensor, eps: float = 1e-3) -> Tensor:
    """Return a numerically bounded inverse sigmoid, matching upstream behavior."""
    clamped = x.clamp(min=0, max=1)
    numerator = clamped.clamp(min=eps)
    denominator = (1 - clamped).clamp(min=eps)
    return torch.log(numerator / denominator)


class AttentionType:
    """Attention implementations recognized by checkpoint-compatible constructors."""

    Vanilla = "Vanilla"
    Xformer = "Xformer"
    Sparse = "Sparse"
    Deformable = "Deformable"


type AttentionKind = str


def _validate_attention_mask(
    attn_mask: Tensor | None,
    *,
    batch_size: int,
    num_heads: int,
    target_length: int,
    source_length: int,
) -> Tensor | None:
    """Validate and normalize upstream 2D/3D attention-mask layouts."""
    if attn_mask is None:
        return None
    if attn_mask.dtype == torch.uint8:
        attn_mask = attn_mask.to(torch.bool)
    if not (attn_mask.is_floating_point() or attn_mask.dtype == torch.bool):
        raise AssertionError("attention masks must be floating point or boolean")
    if attn_mask.ndim == 2:
        if attn_mask.shape != (target_length, source_length):
            raise RuntimeError(
                f"2D attention mask shape {tuple(attn_mask.shape)} does not match "
                f"{(target_length, source_length)}"
            )
        return attn_mask.unsqueeze(0)
    if attn_mask.ndim == 3:
        expected = (batch_size * num_heads, target_length, source_length)
        if attn_mask.shape != expected:
            raise RuntimeError(
                f"3D attention mask shape {tuple(attn_mask.shape)} does not match {expected}"
            )
        return attn_mask
    raise RuntimeError(f"unsupported attention mask rank: {attn_mask.ndim}")


def multi_head_attention_forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    embed_dim_to_check: int,
    num_heads: int,
    in_proj_weight: Tensor | None,
    in_proj_bias: Tensor | None,
    bias_k: Tensor | None,
    bias_v: Tensor | None,
    add_zero_attn: bool,
    dropout_p: float,
    out_proj_weight: Tensor,
    out_proj_bias: Tensor | None,
    training: bool = True,
    key_padding_mask: Tensor | None = None,
    need_weights: bool = True,
    attn_mask: Tensor | None = None,
    use_separate_proj_weight: bool = False,
    q_proj_weight: Tensor | None = None,
    k_proj_weight: Tensor | None = None,
    v_proj_weight: Tensor | None = None,
    static_k: Tensor | None = None,
    static_v: Tensor | None = None,
    average_attn_weights: bool = True,
    is_causal: bool = False,
    attn_type: AttentionKind = AttentionType.Vanilla,
    attn_sparsity: float = 0.0,
    attn_bias: Tensor | None = None,
    use_fa3: bool = False,
) -> tuple[Tensor, Tensor | None]:
    """Run SAM 3's sequence-first multi-head attention using PyTorch SDPA.

    Parameter shapes and mask semantics intentionally mirror the upstream custom
    module so native checkpoint keys load without a conversion layer.  The
    non-native xFormers/sparse/FA3 acceleration choices are not supported.
    """
    del attn_sparsity, use_fa3
    tensor_operands = (
        query,
        key,
        value,
        in_proj_weight,
        in_proj_bias,
        bias_k,
        bias_v,
        out_proj_weight,
        out_proj_bias,
    )
    if has_torch_function(tensor_operands):
        return cast(
            tuple[Tensor, Tensor | None],
            handle_torch_function(
                multi_head_attention_forward,
                tensor_operands,
                query,
                key,
                value,
                embed_dim_to_check,
                num_heads,
                in_proj_weight,
                in_proj_bias,
                bias_k,
                bias_v,
                add_zero_attn,
                dropout_p,
                out_proj_weight,
                out_proj_bias,
                training=training,
                key_padding_mask=key_padding_mask,
                need_weights=need_weights,
                attn_mask=attn_mask,
                use_separate_proj_weight=use_separate_proj_weight,
                q_proj_weight=q_proj_weight,
                k_proj_weight=k_proj_weight,
                v_proj_weight=v_proj_weight,
                static_k=static_k,
                static_v=static_v,
                average_attn_weights=average_attn_weights,
                is_causal=is_causal,
                attn_type=attn_type,
                attn_bias=attn_bias,
            ),
        )
    if is_causal:
        raise NotImplementedError("causal attention is not used by the SAM 3 inference graph")
    if attn_type != AttentionType.Vanilla:
        raise ValueError(f"unsupported attention type in minimal runtime: {attn_type}")

    target_length, batch_size, embed_dim = query.shape
    source_length = key.shape[0]
    if embed_dim != embed_dim_to_check:
        raise AssertionError(
            f"expected embedding dimension {embed_dim_to_check}, received {embed_dim}"
        )
    head_dim = embed_dim // num_heads
    if head_dim * num_heads != embed_dim:
        raise AssertionError("embedding dimension must divide evenly into attention heads")
    if use_separate_proj_weight:
        if key.shape[:2] != value.shape[:2]:
            raise AssertionError("key and value sequence/batch dimensions must match")
        if q_proj_weight is None or k_proj_weight is None or v_proj_weight is None:
            raise AssertionError("separate projection weights are required")
        bias_q, bias_k_proj, bias_v_proj = (
            in_proj_bias.chunk(3) if in_proj_bias is not None else (None, None, None)
        )
        in_projection = cast(
            Callable[..., tuple[Tensor, Tensor, Tensor]],
            functional._in_projection,  # type: ignore[attr-defined]
        )
        query, key, value = in_projection(
            query,
            key,
            value,
            q_proj_weight,
            k_proj_weight,
            v_proj_weight,
            bias_q,
            bias_k_proj,
            bias_v_proj,
        )
    else:
        if in_proj_weight is None:
            raise AssertionError("packed projection weight is required")
        if key.shape != value.shape:
            raise AssertionError("key and value shapes must match for packed projections")
        in_projection_packed = cast(
            Callable[..., tuple[Tensor, Tensor, Tensor]],
            functional._in_projection_packed,  # type: ignore[attr-defined]
        )
        query, key, value = in_projection_packed(query, key, value, in_proj_weight, in_proj_bias)

    attn_mask = _validate_attention_mask(
        attn_mask,
        batch_size=batch_size,
        num_heads=num_heads,
        target_length=target_length,
        source_length=source_length,
    )
    if bias_k is not None and bias_v is not None:
        if static_k is not None or static_v is not None:
            raise AssertionError("bias key/value cannot be combined with static key/value")
        key = torch.cat((key, bias_k.repeat(1, batch_size, 1)))
        value = torch.cat((value, bias_v.repeat(1, batch_size, 1)))
        if attn_mask is not None:
            attn_mask = functional.pad(attn_mask, (0, 1))
        if key_padding_mask is not None:
            key_padding_mask = functional.pad(key_padding_mask, (0, 1))
    elif bias_k is not None or bias_v is not None:
        raise AssertionError("bias_k and bias_v must be specified together")

    query = query.contiguous().view(target_length, batch_size * num_heads, head_dim).transpose(0, 1)
    if static_k is None:
        key = key.contiguous().view(key.shape[0], batch_size * num_heads, head_dim).transpose(0, 1)
    else:
        if static_k.shape[0] != batch_size * num_heads or static_k.shape[2] != head_dim:
            raise AssertionError("static key has incompatible shape")
        key = static_k
    if static_v is None:
        value = (
            value.contiguous()
            .view(value.shape[0], batch_size * num_heads, head_dim)
            .transpose(0, 1)
        )
    else:
        if static_v.shape[0] != batch_size * num_heads or static_v.shape[2] != head_dim:
            raise AssertionError("static value has incompatible shape")
        value = static_v

    if add_zero_attn:
        zero_shape = (batch_size * num_heads, 1, head_dim)
        key = torch.cat((key, torch.zeros(zero_shape, dtype=key.dtype, device=key.device)), dim=1)
        value = torch.cat(
            (value, torch.zeros(zero_shape, dtype=value.dtype, device=value.device)), dim=1
        )
        if attn_mask is not None:
            attn_mask = functional.pad(attn_mask, (0, 1))
        if key_padding_mask is not None:
            key_padding_mask = functional.pad(key_padding_mask, (0, 1))

    source_length = key.size(1)
    if key_padding_mask is not None:
        if key_padding_mask.dtype != torch.bool and not torch.is_floating_point(key_padding_mask):
            raise AssertionError("key padding mask must be boolean or floating point")
        if key_padding_mask.shape != (batch_size, source_length):
            raise AssertionError(
                f"key padding mask shape {tuple(key_padding_mask.shape)} does not match "
                f"{(batch_size, source_length)}"
            )
        padding_mask = (
            key_padding_mask.view(batch_size, 1, 1, source_length)
            .expand(-1, num_heads, -1, -1)
            .reshape(batch_size * num_heads, 1, source_length)
        )
        if attn_mask is None:
            attn_mask = padding_mask
        elif attn_mask.dtype == torch.bool:
            attn_mask = attn_mask.logical_or(padding_mask)
        else:
            attn_mask = attn_mask.masked_fill(padding_mask.bool(), float("-inf"))

    if attn_mask is not None and attn_mask.dtype == torch.bool:
        float_mask = torch.zeros_like(attn_mask, dtype=query.dtype)
        attn_mask = float_mask.masked_fill(attn_mask, float("-inf"))
    if not training:
        dropout_p = 0.0

    if attn_mask is not None:
        if attn_mask.size(0) == 1:
            attn_mask = attn_mask.unsqueeze(0)
        else:
            attn_mask = attn_mask.view(batch_size, num_heads, -1, source_length)
    if attn_bias is not None:
        expected_bias_shape = (batch_size, num_heads, target_length, source_length)
        if attn_bias.shape != expected_bias_shape:
            raise AssertionError(
                f"attention bias shape {tuple(attn_bias.shape)} does not match "
                f"{expected_bias_shape}"
            )
        attn_mask = attn_bias if attn_mask is None else attn_mask + attn_bias

    query_heads = query.view(batch_size, num_heads, target_length, head_dim)
    key_heads = key.view(batch_size, num_heads, source_length, head_dim)
    value_heads = value.view(batch_size, num_heads, source_length, head_dim)
    attention = functional.scaled_dot_product_attention(
        query_heads, key_heads, value_heads, attn_mask, dropout_p, False
    )
    attention = (
        attention.permute(2, 0, 1, 3).contiguous().view(batch_size * target_length, embed_dim)
    )
    output = functional.linear(attention, out_proj_weight, out_proj_bias).view(
        target_length, batch_size, embed_dim
    )

    if not need_weights:
        return output, None
    weights = (query_heads * head_dim**-0.5) @ key_heads.transpose(-2, -1)
    weights = weights.softmax(dim=-1)
    if average_attn_weights:
        weights = weights.sum(dim=1) / num_heads
    return output, weights


class MultiheadAttention(nn.Module):
    """SAM 3's checkpoint-compatible multi-head attention module."""

    __constants__ = ["batch_first"]

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        add_bias_kv: bool = False,
        add_zero_attn: bool = False,
        kdim: int | None = None,
        vdim: int | None = None,
        batch_first: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        attn_type: AttentionKind = AttentionType.Vanilla,
        sparsity: float = 0.0,
        use_act_checkpoint: bool = False,
        use_fa3: bool = False,
    ) -> None:
        """Create projections in the same layout used by the upstream checkpoint."""
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        self.embed_dim = embed_dim
        self.kdim = embed_dim if kdim is None else kdim
        self.vdim = embed_dim if vdim is None else vdim
        self._qkv_same_embed_dim = self.kdim == embed_dim and self.vdim == embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.batch_first = batch_first
        self.head_dim = embed_dim // num_heads
        self.use_act_checkpoint = use_act_checkpoint
        if self.head_dim * num_heads != embed_dim:
            raise AssertionError("embed_dim must be divisible by num_heads")
        if attn_type != AttentionType.Sparse and sparsity != 0.0:
            raise AssertionError("sparsity is only valid for sparse attention")

        if self._qkv_same_embed_dim:
            self.in_proj_weight = nn.Parameter(
                torch.empty((3 * embed_dim, embed_dim), **factory_kwargs)
            )
            self.register_parameter("q_proj_weight", None)
            self.register_parameter("k_proj_weight", None)
            self.register_parameter("v_proj_weight", None)
        else:
            self.q_proj_weight = nn.Parameter(torch.empty((embed_dim, embed_dim), **factory_kwargs))
            self.k_proj_weight = nn.Parameter(torch.empty((embed_dim, self.kdim), **factory_kwargs))
            self.v_proj_weight = nn.Parameter(torch.empty((embed_dim, self.vdim), **factory_kwargs))
            self.register_parameter("in_proj_weight", None)
        self.in_proj_bias = (
            nn.Parameter(torch.empty(3 * embed_dim, **factory_kwargs)) if bias else None
        )
        self.out_proj = nn.modules.linear.NonDynamicallyQuantizableLinear(
            embed_dim, embed_dim, bias=bias, **factory_kwargs
        )
        self.bias_k = (
            nn.Parameter(torch.empty((1, 1, embed_dim), **factory_kwargs)) if add_bias_kv else None
        )
        self.bias_v = (
            nn.Parameter(torch.empty((1, 1, embed_dim), **factory_kwargs)) if add_bias_kv else None
        )
        self.add_zero_attn = add_zero_attn
        self.attn_type = attn_type
        self.sparsity = sparsity
        self.use_fa3 = use_fa3
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Match PyTorch/upstream projection initialization for unloaded modules."""
        if self._qkv_same_embed_dim:
            nn.init.xavier_uniform_(self.in_proj_weight)
        else:
            nn.init.xavier_uniform_(self.q_proj_weight)
            nn.init.xavier_uniform_(self.k_proj_weight)
            nn.init.xavier_uniform_(self.v_proj_weight)
        if self.in_proj_bias is not None:
            nn.init.constant_(self.in_proj_bias, 0.0)
            if self.out_proj.bias is not None:
                nn.init.constant_(self.out_proj.bias, 0.0)
        if self.bias_k is not None:
            nn.init.xavier_normal_(self.bias_k)
        if self.bias_v is not None:
            nn.init.xavier_normal_(self.bias_v)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        key_padding_mask: Tensor | None = None,
        need_weights: bool = False,
        attn_mask: Tensor | None = None,
        average_attn_weights: bool = True,
        attn_bias: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Apply attention, accepting batch-first tensors when configured."""
        is_batched = query.dim() == 3
        if self.batch_first and is_batched:
            if key is value:
                if query is key:
                    query = key = value = query.transpose(1, 0)
                else:
                    query, key = (tensor.transpose(1, 0) for tensor in (query, key))
                    value = key
            else:
                query, key, value = (tensor.transpose(1, 0) for tensor in (query, key, value))

        kwargs: dict[str, Any] = {
            "training": self.training,
            "key_padding_mask": key_padding_mask,
            "need_weights": need_weights,
            "attn_mask": attn_mask,
            "average_attn_weights": average_attn_weights,
            "attn_type": self.attn_type,
            "attn_sparsity": self.sparsity,
            "attn_bias": attn_bias,
            "use_fa3": self.use_fa3,
        }
        if self._qkv_same_embed_dim:
            output, weights = multi_head_attention_forward(
                query,
                key,
                value,
                self.embed_dim,
                self.num_heads,
                self.in_proj_weight,
                self.in_proj_bias,
                self.bias_k,
                self.bias_v,
                self.add_zero_attn,
                self.dropout,
                self.out_proj.weight,
                self.out_proj.bias,
                **kwargs,
            )
        else:
            output, weights = multi_head_attention_forward(
                query,
                key,
                value,
                self.embed_dim,
                self.num_heads,
                self.in_proj_weight,
                self.in_proj_bias,
                self.bias_k,
                self.bias_v,
                self.add_zero_attn,
                self.dropout,
                self.out_proj.weight,
                self.out_proj.bias,
                use_separate_proj_weight=True,
                q_proj_weight=self.q_proj_weight,
                k_proj_weight=self.k_proj_weight,
                v_proj_weight=self.v_proj_weight,
                **kwargs,
            )
        if self.batch_first and is_batched:
            return output.transpose(1, 0), weights
        return output, weights


MultiheadAttentionWrapper = MultiheadAttention


class DotProductScoring(nn.Module):
    """Score object queries against mean-pooled text/geometry prompt embeddings."""

    def __init__(
        self,
        d_model: int,
        d_proj: int,
        prompt_mlp: nn.Module | None = None,
        clamp_logits: bool = True,
        clamp_max_val: float = 12.0,
    ) -> None:
        """Create trainable projections with upstream checkpoint names."""
        super().__init__()
        self.d_proj = d_proj
        self.prompt_mlp = prompt_mlp
        self.prompt_proj = nn.Linear(d_model, d_proj)
        self.hs_proj = nn.Linear(d_model, d_proj)
        self.scale = float(1.0 / np.sqrt(d_proj))
        self.clamp_logits = clamp_logits
        if clamp_logits:
            self.clamp_max_val = clamp_max_val

    def mean_pool_text(self, prompt: Tensor, prompt_mask: Tensor) -> Tensor:
        """Mean-pool valid sequence-first prompt tokens for every batch element."""
        valid = (~prompt_mask).float().permute(1, 0)[..., None]
        count = torch.clamp(valid.sum(dim=0), min=1.0)
        return (prompt * valid).sum(dim=0) / count

    def forward(self, hs: Tensor, prompt: Tensor, prompt_mask: Tensor) -> Tensor:
        """Return layer/batch/query logits for the supplied prompt embedding."""
        if hs.ndim != 4 or prompt.ndim != 3 or prompt_mask.ndim != 2:
            raise ValueError("expected hs=(layers,batch,queries,dim), prompt=(seq,batch,dim)")
        projected_prompt = (
            cast(Tensor, self.prompt_mlp(prompt)) if self.prompt_mlp is not None else prompt
        )
        pooled_prompt = self.prompt_proj(self.mean_pool_text(projected_prompt, prompt_mask))
        scores = torch.matmul(self.hs_proj(hs), pooled_prompt.unsqueeze(-1)) * self.scale
        if self.clamp_logits:
            scores.clamp_(min=-self.clamp_max_val, max=self.clamp_max_val)
        return scores


class LayerScale(nn.Module):
    """Learnable residual scale with the upstream ``gamma`` checkpoint key."""

    def __init__(self, dim: int, init_values: float | Tensor = 1e-5, inplace: bool = False) -> None:
        """Initialize a per-channel scale."""
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        """Scale the final feature dimension."""
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class LayerNorm2d(nn.Module):
    """Compatibility alias implementation for detector memory components."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        """Create per-channel scale and bias parameters."""
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        """Normalize across channels at each spatial location."""
        mean = x.mean(dim=1, keepdim=True)
        variance = (x - mean).pow(2).mean(dim=1, keepdim=True)
        normalized = (x - mean) / torch.sqrt(variance + self.eps)
        return self.weight[:, None, None] * normalized + self.bias[:, None, None]


class TransformerWrapper(nn.Module):
    """Container that gives detector/tracker transformers a stable checkpoint layout."""

    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module | None,
        d_model: int,
        two_stage_type: str = "none",
        pos_enc_at_input_dec: bool = True,
    ) -> None:
        """Store encoder/decoder and apply upstream Xavier initialization policy."""
        super().__init__()
        if two_stage_type != "none":
            raise ValueError(f"unknown two_stage_type: {two_stage_type}")
        self.encoder = encoder
        self.decoder = decoder
        self.num_queries = getattr(decoder, "num_queries", None) if decoder is not None else None
        self.pos_enc_at_input_dec = pos_enc_at_input_dec
        self.two_stage_type = two_stage_type
        self._reset_parameters()
        self.d_model = d_model

    def _reset_parameters(self) -> None:
        """Apply the same initializers that construction uses before checkpoint loading."""
        for name, parameter in self.named_parameters():
            if parameter.dim() > 1 and not any(
                protected in name for protected in ("box_embed", "query_embed", "reference_points")
            ):
                nn.init.xavier_uniform_(parameter)


class MLP(nn.Module):
    """SAM 3 feed-forward network with optional residual and output normalization."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        dropout: float = 0.0,
        residual: bool = False,
        out_norm: nn.Module | None = None,
    ) -> None:
        """Build linears named ``layers.0`` … for checkpoint compatibility."""
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        if residual and input_dim != output_dim:
            raise ValueError("residual MLP requires input_dim == output_dim")
        hidden = [hidden_dim] * (num_layers - 1)
        self.num_layers = num_layers
        self.layers = nn.ModuleList(
            nn.Linear(source, target)
            for source, target in zip([input_dim, *hidden], [*hidden, output_dim], strict=True)
        )
        self.drop: nn.Module = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.residual = residual
        self.out_norm: nn.Module = nn.Identity() if out_norm is None else out_norm

    def forward(self, x: Tensor) -> Tensor:
        """Apply ReLU between all but the final linear layers."""
        original = x
        for index, layer in enumerate(self.layers):
            x = self.drop(functional.relu(layer(x))) if index < self.num_layers - 1 else layer(x)
        if self.residual:
            x = x + original
        return cast(Tensor, self.out_norm(x))


def get_clones(module: nn.Module, count: int) -> nn.ModuleList:
    """Deep-copy a module ``count`` times, as done for transformer layers."""
    return nn.ModuleList([copy.deepcopy(module) for _ in range(count)])


def get_clones_seq(module: nn.Module, count: int) -> nn.Sequential:
    """Deep-copy a module into a sequential container."""
    return nn.Sequential(*[copy.deepcopy(module) for _ in range(count)])


def get_activation_fn(activation: str) -> Callable[[Tensor], Tensor]:
    """Resolve an upstream activation identifier to its functional implementation."""
    if activation == "relu":
        return functional.relu
    if activation == "gelu":
        return functional.gelu
    if activation == "glu":
        return functional.glu
    raise RuntimeError(f"activation should be relu/gelu/glu, not {activation}")


def get_activation_module(activation: str) -> type[nn.Module]:
    """Resolve an upstream activation identifier to its module class."""
    if activation == "relu":
        return nn.ReLU
    if activation == "gelu":
        return nn.GELU
    if activation == "glu":
        return nn.GLU
    raise RuntimeError(f"activation should be relu/gelu/glu, not {activation}")


def get_valid_ratio(mask: Tensor) -> Tensor:
    """Compute valid width/height fractions from a ``(batch,height,width)`` mask."""
    _, height, width = mask.shape
    valid_height = torch.sum(~mask[:, :, 0], dim=1)
    valid_width = torch.sum(~mask[:, 0, :], dim=1)
    return torch.stack((valid_width.float() / width, valid_height.float() / height), dim=-1)


def gen_sineembed_for_position(position: Tensor, num_feats: int = 256) -> Tensor:
    """Generate sine embeddings for sequence-first 2D or 4D normalized positions."""
    if num_feats % 2 != 0:
        raise ValueError("num_feats must be even")
    half_feats = num_feats // 2
    dimensions = torch.arange(half_feats, dtype=torch.float32, device=position.device)
    dimensions = 10000 ** (2 * torch.div(dimensions, 2, rounding_mode="floor") / half_feats)

    def encode(component: Tensor) -> Tensor:
        angles = component[:, :, None] * (2 * math.pi) / dimensions
        return torch.stack((angles[:, :, 0::2].sin(), angles[:, :, 1::2].cos()), dim=3).flatten(2)

    encoded_x = encode(position[:, :, 0])
    encoded_y = encode(position[:, :, 1])
    if position.size(-1) == 2:
        return torch.cat((encoded_y, encoded_x), dim=2)
    if position.size(-1) == 4:
        return torch.cat(
            (encoded_y, encoded_x, encode(position[:, :, 2]), encode(position[:, :, 3])),
            dim=2,
        )
    raise ValueError(f"unknown final position dimension: {position.size(-1)}")


type OutputRecord = dict[str, Any]


class SAM3Output:
    """Stage/interactivity output container kept for compatible detector methods."""

    class IterMode(Enum):
        """Supported views over nested stage outputs."""

        ALL_STEPS_PER_STAGE = auto()
        LAST_STEP_PER_STAGE = auto()
        FLATTENED = auto()

    def __init__(
        self,
        output: list[list[OutputRecord]] | None = None,
        iter_mode: IterMode = IterMode.ALL_STEPS_PER_STAGE,
        loss_stages: list[int] | None = None,
    ) -> None:
        """Create an output container with an explicit iteration view."""
        if output is not None and (not output or not isinstance(output[0], list)):
            raise ValueError("output must be a non-empty list of stage lists")
        if not isinstance(iter_mode, SAM3Output.IterMode):
            raise TypeError("iter_mode must be a SAM3Output.IterMode")
        self.output = [] if output is None else output
        self.iter_mode = iter_mode
        self.loss_stages = loss_stages

    def __iter__(self) -> Iterator[Any]:
        """Iterate according to the selected output view."""
        if self.iter_mode is self.IterMode.ALL_STEPS_PER_STAGE:
            return iter(self.output)
        if self.iter_mode is self.IterMode.LAST_STEP_PER_STAGE:
            return (stage[-1] for stage in self.output)
        return (item for stage in self.output for item in stage)

    def __getitem__(self, index: int) -> Any:
        """Read an item according to the selected output view."""
        if self.iter_mode is self.IterMode.ALL_STEPS_PER_STAGE:
            return self.output[index]
        if self.iter_mode is self.IterMode.LAST_STEP_PER_STAGE:
            return self.output[index][-1]
        flattened = [item for stage in self.output for item in stage]
        return flattened[index]

    class _IterationMode(AbstractContextManager[Any]):
        """Temporarily switch the parent output's iteration view."""

        def __init__(self, model_output: SAM3Output, iter_mode: SAM3Output.IterMode) -> None:
            self._model_output = model_output
            self._original_mode = model_output.iter_mode
            self._new_mode = iter_mode

        def __enter__(self) -> SAM3Output:
            self._model_output.iter_mode = self._new_mode
            return self._model_output

        def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> bool | None:
            self._model_output.iter_mode = self._original_mode
            return None

    @staticmethod
    def iteration_mode(model_output: SAM3Output, iter_mode: IterMode) -> _IterationMode:
        """Return a context manager that temporarily changes iteration behavior."""
        return SAM3Output._IterationMode(model_output, iter_mode)

    def append(self, item: list[OutputRecord]) -> None:
        """Append one stage of interactive output records."""
        if not isinstance(item, list):
            raise TypeError("SAM3Output accepts only list stage items")
        self.output.append(item)

    def __repr__(self) -> str:
        """Represent the nested stage list."""
        return repr(self.output)

    def __len__(self) -> int:
        """Return visible output count under the active iteration view."""
        if self.iter_mode in (self.IterMode.ALL_STEPS_PER_STAGE, self.IterMode.LAST_STEP_PER_STAGE):
            return len(self.output)
        return sum(len(stage) for stage in self.output)
