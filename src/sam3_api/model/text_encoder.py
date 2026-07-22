# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from facebookresearch/sam3 at commit
# 46957e47805eaa273f4aa7bbbd25a88bca9108ce, sam3/model/text_encoder_ve.py.
# Adapted code remains subject to the SAM License distributed with this service.

"""Checkpoint-compatible VE/CLIP text encoder used by SAM 3 grounding."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import cast

import torch
from torch import Tensor, nn
from torch.utils import checkpoint

from .core.model_misc import LayerScale

type Tokenizer = Callable[..., Tensor]
type EncodedText = tuple[Tensor, Tensor, dict[str, Tensor]]
type TextInput = Sequence[str] | EncodedText


class ResidualAttentionBlock(nn.Module):
    """One pre-normalized CLIP-style text-transformer residual block."""

    def __init__(
        self,
        d_model: int,
        n_head: int,
        mlp_ratio: float = 4.0,
        ls_init_value: float | None = None,
        act_layer: Callable[[], nn.Module] = nn.GELU,
        norm_layer: Callable[[int], nn.Module] = nn.LayerNorm,
    ) -> None:
        """Create attention, normalization, LayerScale, and MLP submodules."""
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=True)
        self.ln_1 = norm_layer(d_model)
        self.ln_2 = norm_layer(d_model)
        self.ls_1: nn.Module = (
            LayerScale(d_model, ls_init_value) if ls_init_value is not None else nn.Identity()
        )
        self.ls_2: nn.Module = (
            LayerScale(d_model, ls_init_value) if ls_init_value is not None else nn.Identity()
        )
        # Some OpenCLIP variants add this module for cross-attention.  SAM 3
        # does not, but keeping the optional attribute retains source behavior
        # without introducing any checkpoint weights.
        self.ln_1_kv: nn.Module | None = None
        mlp_width = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            OrderedDict(
                (
                    ("c_fc", nn.Linear(d_model, mlp_width)),
                    ("gelu", act_layer()),
                    ("c_proj", nn.Linear(mlp_width, d_model)),
                )
            )
        )

    def attention(
        self,
        q_x: Tensor,
        k_x: Tensor | None = None,
        v_x: Tensor | None = None,
        attn_mask: Tensor | None = None,
    ) -> Tensor:
        """Run multi-head attention with the source mask dtype convention."""
        key = q_x if k_x is None else k_x
        value = q_x if v_x is None else v_x
        mask = (
            attn_mask
            if attn_mask is None or attn_mask.dtype == torch.bool
            else attn_mask.to(q_x.dtype)
        )
        attended, _ = self.attn(q_x, key, value, need_weights=False, attn_mask=mask)
        return cast(Tensor, attended)

    def forward(
        self,
        q_x: Tensor,
        k_x: Tensor | None = None,
        v_x: Tensor | None = None,
        attn_mask: Tensor | None = None,
    ) -> Tensor:
        """Apply attention and MLP residual updates."""
        normalized_key = (
            cast(Tensor, self.ln_1_kv(k_x))
            if self.ln_1_kv is not None and k_x is not None
            else None
        )
        normalized_value = (
            cast(Tensor, self.ln_1_kv(v_x))
            if self.ln_1_kv is not None and v_x is not None
            else None
        )
        x = q_x + cast(
            Tensor,
            self.ls_1(
                self.attention(
                    q_x=cast(Tensor, self.ln_1(q_x)),
                    k_x=normalized_key,
                    v_x=normalized_value,
                    attn_mask=attn_mask,
                )
            ),
        )
        return x + cast(Tensor, self.ls_2(cast(Tensor, self.mlp(cast(Tensor, self.ln_2(x))))))


class Transformer(nn.Module):
    """Stack of VE residual-attention blocks with optional activation checkpointing."""

    def __init__(
        self,
        width: int,
        layers: int,
        heads: int,
        mlp_ratio: float = 4.0,
        ls_init_value: float | None = None,
        act_layer: Callable[[], nn.Module] = nn.GELU,
        norm_layer: Callable[[int], nn.Module] = nn.LayerNorm,
        compile_mode: str | None = None,
        use_act_checkpoint: bool = False,
    ) -> None:
        """Create ``resblocks`` in the parameter order used by the native checkpoint."""
        super().__init__()
        self.width = width
        self.layers = layers
        self.grad_checkpointing = use_act_checkpoint
        self.resblocks = nn.ModuleList(
            ResidualAttentionBlock(
                width,
                heads,
                mlp_ratio,
                ls_init_value=ls_init_value,
                act_layer=act_layer,
                norm_layer=norm_layer,
            )
            for _ in range(layers)
        )
        self._compiled_forward: Callable[[Tensor, Tensor | None], Tensor] | None = None
        if compile_mode is not None:
            self._compiled_forward = cast(
                Callable[[Tensor, Tensor | None], Tensor],
                torch.compile(self._forward_impl, mode=compile_mode, fullgraph=True),
            )

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        """Run all text transformer blocks in sequence."""
        if self._compiled_forward is not None:
            return self._compiled_forward(x, attn_mask)
        return self._forward_impl(x, attn_mask)

    def _forward_impl(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        """Implement the uncompiled block loop used by :meth:`forward`."""
        for block in self.resblocks:
            if self.grad_checkpointing and not torch.jit.is_scripting() and self.training:  # type: ignore[attr-defined]
                x = cast(
                    Tensor,
                    checkpoint.checkpoint(block, x, None, None, attn_mask, use_reentrant=False),
                )
            else:
                x = block(x, attn_mask=attn_mask)
        return x


def text_global_pool(
    x: Tensor,
    text: Tensor | None = None,
    pool_type: str = "argmax",
) -> tuple[Tensor, Tensor]:
    """Pool text features using the same CLIP options as the upstream encoder."""
    if pool_type == "first":
        return x[:, 0], x[:, 1:]
    if pool_type == "last":
        return x[:, -1], x[:, :-1]
    if pool_type == "argmax":
        if text is None:
            raise ValueError("argmax text pooling requires token IDs")
        return x[torch.arange(x.shape[0], device=x.device), text.argmax(dim=-1)], x
    if pool_type == "none":
        return x, x
    raise ValueError(f"unsupported pool_type: {pool_type}")


class TextTransformer(nn.Module):
    """CLIP text transformer retaining SAM 3's state-dict attribute hierarchy."""

    def __init__(
        self,
        context_length: int = 77,
        vocab_size: int = 49408,
        width: int = 512,
        heads: int = 8,
        layers: int = 12,
        mlp_ratio: float = 4.0,
        ls_init_value: float | None = None,
        output_dim: int = 512,
        no_causal_mask: bool = False,
        pool_type: str = "none",
        proj_bias: bool = False,
        act_layer: Callable[[], nn.Module] = nn.GELU,
        norm_layer: Callable[[int], nn.Module] = nn.LayerNorm,
        output_tokens: bool = False,
        use_ln_post: bool = True,
        compile_mode: str | None = None,
        use_act_checkpoint: bool = False,
    ) -> None:
        """Initialize token/position embedding and the VE text-transformer stack."""
        super().__init__()
        if pool_type not in ("first", "last", "argmax", "none"):
            raise ValueError(f"unsupported pool_type: {pool_type}")
        self.output_tokens = output_tokens
        self.num_pos = self.context_length = context_length
        self.vocab_size = vocab_size
        self.width = width
        self.output_dim = output_dim
        self.heads = heads
        self.pool_type = pool_type
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.positional_embedding = nn.Parameter(torch.empty(self.num_pos, width))
        self.transformer = Transformer(
            width=width,
            layers=layers,
            heads=heads,
            mlp_ratio=mlp_ratio,
            ls_init_value=ls_init_value,
            act_layer=act_layer,
            norm_layer=norm_layer,
            compile_mode=compile_mode,
            use_act_checkpoint=use_act_checkpoint,
        )
        self.ln_final: nn.Module = norm_layer(width) if use_ln_post else nn.Identity()
        if no_causal_mask:
            self.attn_mask: Tensor | None = None
        else:
            self.register_buffer("attn_mask", self.build_causal_mask(), persistent=False)
        if proj_bias:
            self.text_projection: nn.Linear | nn.Parameter = nn.Linear(width, output_dim)
        else:
            self.text_projection = nn.Parameter(torch.empty(width, output_dim))

    def build_causal_mask(self) -> Tensor:
        """Build CLIP's additive upper-triangular causal attention mask."""
        mask = torch.empty(self.num_pos, self.num_pos)
        mask.fill_(float("-inf"))
        return mask.triu_(1)

    def forward(self, text: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        """Encode token IDs and optionally return all token features."""
        sequence_length = text.shape[1]
        x = self.token_embedding(text)
        attention_mask = self.attn_mask
        if attention_mask is not None:
            attention_mask = attention_mask[:sequence_length, :sequence_length]
        x = x + self.positional_embedding[:sequence_length]
        x = self.transformer(x, attn_mask=attention_mask)
        x = cast(Tensor, self.ln_final(x))
        pooled, tokens = text_global_pool(x, text, pool_type=self.pool_type)
        if isinstance(self.text_projection, nn.Linear):
            pooled = self.text_projection(pooled)
        else:
            pooled = pooled @ self.text_projection
        return (pooled, tokens) if self.output_tokens else pooled


class VETextEncoder(nn.Module):
    """SAM 3 wrapper that tokenizes prompts and resizes VE token embeddings to 256D."""

    def __init__(
        self,
        d_model: int,
        tokenizer: Tokenizer,
        width: int = 1024,
        heads: int = 16,
        layers: int = 24,
        context_length: int = 32,
        vocab_size: int = 49408,
        use_ln_post: bool = True,
        compile_mode: str | None = None,
        use_act_checkpoint: bool = True,
    ) -> None:
        """Create the native VE encoder and its detector-dimensional resizer."""
        super().__init__()
        self.context_length = context_length
        self.use_ln_post = use_ln_post
        self.tokenizer = tokenizer
        self.encoder = TextTransformer(
            context_length=context_length,
            vocab_size=vocab_size,
            width=width,
            heads=heads,
            layers=layers,
            output_tokens=True,
            use_ln_post=use_ln_post,
            compile_mode=compile_mode,
            use_act_checkpoint=use_act_checkpoint,
        )
        self.resizer = nn.Linear(self.encoder.width, d_model)

    def forward(
        self,
        text: TextInput,
        input_boxes: Sequence[object] | None = None,
        device: torch.device | str | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return inverted padding mask, sequence-first 256D tokens, and token embeddings."""
        if not text:
            raise ValueError("at least one text prompt or encoded text batch is required")
        first_item = text[0]
        if isinstance(first_item, str):
            prompts = cast(Sequence[str], text)
            if input_boxes:
                raise AssertionError("text box replacement is not supported by the native encoder")
            tokenized = self.tokenizer(prompts, context_length=self.context_length).to(device)
            attention_mask = (tokenized != 0).bool()
            input_embeddings = self.encoder.token_embedding(tokenized)
            encoded = self.encoder(tokenized)
            if not isinstance(encoded, tuple):
                raise AssertionError("VE text encoder must return token features")
            _, text_memory = encoded
            if text_memory.shape[1] != input_embeddings.shape[1]:
                raise AssertionError(
                    "token embeddings and text memory have different sequence lengths"
                )
            inverted_mask = attention_mask.ne(1)
            resized_memory = self.resizer(text_memory.transpose(0, 1))
            return inverted_mask, resized_memory, input_embeddings.transpose(0, 1)

        attention_mask, resized_memory, encoded_inputs = cast(EncodedText, text)
        if input_boxes:
            raise AssertionError("cannot replace boxes in already encoded text")
        try:
            input_embeddings = encoded_inputs["inputs_embeds"]
        except KeyError as error:
            raise ValueError("encoded text is missing inputs_embeds") from error
        return attention_mask, resized_memory, input_embeddings.transpose(0, 1)
