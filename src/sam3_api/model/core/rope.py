# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from the SAM 3 reference implementation pinned in
# `models.lock.json`.  The original einops operations are expressed with native
# PyTorch reshapes to keep the runtime dependency surface small.

"""Rotary-position-embedding helpers for the visual and SAM transformers."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

type DeviceLike = torch.device | str | None


def init_t_xy(
    end_x: int,
    end_y: int,
    scale: float = 1.0,
    offset: int = 0,
    device: DeviceLike = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return flattened x/y coordinates for an ``end_y × end_x`` grid."""
    positions = torch.arange(end_x * end_y, dtype=torch.float32, device=device)
    x = (positions % end_x).float()
    y = torch.div(positions, end_x, rounding_mode="floor").float()
    return x * scale + offset, y * scale + offset


def compute_axial_cis(
    dim: int,
    end_x: int,
    end_y: int,
    theta: float = 10000.0,
    scale_pos: float = 1.0,
    offset: int = 0,
    device: DeviceLike = None,
) -> torch.Tensor:
    """Build complex-valued axial rotary frequencies in upstream layout."""
    frequencies = 1.0 / (
        theta ** (torch.arange(0, dim, 4, device=device)[: dim // 4].float() / dim)
    )
    x, y = init_t_xy(end_x, end_y, scale_pos, offset, device=device)
    x_frequencies = torch.outer(x, frequencies)
    y_frequencies = torch.outer(y, frequencies)
    x_cis = torch.polar(torch.ones_like(x_frequencies), x_frequencies)
    y_cis = torch.polar(torch.ones_like(y_frequencies), y_frequencies)
    return torch.cat((x_cis, y_cis), dim=-1)


def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Reshape sequence/head rotary frequencies for broadcasting over ``x``."""
    ndim = x.ndim
    if ndim < 2:
        raise ValueError("rotary input must have at least two dimensions")
    if freqs_cis.shape != (x.shape[-2], x.shape[-1]):
        raise ValueError(
            "rotary frequency shape must equal the input's sequence and feature dimensions"
        )
    shape = [dimension if index >= ndim - 2 else 1 for index, dimension in enumerate(x.shape)]
    return freqs_cis.view(*shape)


def apply_rotary_enc(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
    repeat_freqs_k: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply complex rotary embeddings to query and key tensors."""
    query_complex = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    key_complex = (
        torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
        if xk.shape[-2] != 0
        else None
    )
    frequencies = reshape_for_broadcast(freqs_cis, query_complex)
    query_out = torch.view_as_real(query_complex * frequencies).flatten(3)
    if key_complex is None:
        return query_out.type_as(xq).to(xq.device), xk

    if repeat_freqs_k:
        repeats = key_complex.shape[-2] // query_complex.shape[-2]
        frequencies = frequencies.repeat(*([1] * (frequencies.ndim - 2)), repeats, 1)
    key_out = torch.view_as_real(key_complex * frequencies).flatten(3)
    return query_out.type_as(xq).to(xq.device), key_out.type_as(xk).to(xk.device)


def complex_mult(
    query_real: torch.Tensor,
    query_imag: torch.Tensor,
    frequencies_real: torch.Tensor,
    frequencies_imag: torch.Tensor,
) -> torch.Tensor:
    """Multiply complex tensors represented by real and imaginary components."""
    real_part = query_real * frequencies_real - query_imag * frequencies_imag
    imaginary_part = query_real * frequencies_imag + query_imag * frequencies_real
    return torch.stack((real_part, imaginary_part), dim=-1)


def apply_rotary_enc_real(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis_real: torch.Tensor,
    freqs_cis_imag: torch.Tensor,
    repeat_freqs_k: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary embeddings using real-valued frequency tensors.

    This equivalent formulation avoids CUDA complex-number operations in the
    visual backbone while retaining upstream tensor layout and dtype behavior.
    """
    if xk.shape[-2] == 0:
        raise ValueError("real rotary embedding requires at least one key token")

    query_pairs = xq.float().reshape(*xq.shape[:-1], -1, 2)
    key_pairs = xk.float().reshape(*xk.shape[:-1], -1, 2)
    query_real, query_imag = query_pairs[..., 0], query_pairs[..., 1]
    key_real, key_imag = key_pairs[..., 0], key_pairs[..., 1]
    frequencies_real = reshape_for_broadcast(freqs_cis_real, query_real)
    frequencies_imag = reshape_for_broadcast(freqs_cis_imag, query_imag)
    query_out = complex_mult(query_real, query_imag, frequencies_real, frequencies_imag).flatten(3)

    if repeat_freqs_k:
        repeats = key_real.shape[-2] // query_real.shape[-2]
        frequencies_real = frequencies_real.repeat(*([1] * (frequencies_real.ndim - 2)), repeats, 1)
        frequencies_imag = frequencies_imag.repeat(*([1] * (frequencies_imag.ndim - 2)), repeats, 1)
    key_out = complex_mult(key_real, key_imag, frequencies_real, frequencies_imag).flatten(3)
    return query_out.type_as(xq).to(xq.device), key_out.type_as(xk).to(xk.device)


def broadcat(tensors: tuple[torch.Tensor, ...], dim: int = -1) -> torch.Tensor:
    """Broadcast tensors together before concatenating them along ``dim``."""
    broadcasted = cast(
        tuple[torch.Tensor, ...],
        torch.broadcast_tensors(*tensors),  # type: ignore[no-untyped-call]
    )
    return torch.cat(broadcasted, dim=dim)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate every adjacent feature pair by 90 degrees."""
    if x.shape[-1] % 2 != 0:
        raise ValueError("rotary embedding width must be even")
    pairs = x.reshape(*x.shape[:-1], -1, 2)
    first, second = pairs.unbind(dim=-1)
    return torch.stack((-second, first), dim=-1).flatten(-2)


class VisionRotaryEmbeddingVE(nn.Module):
    """Vision Encoder rotary embedding with SAM 3's offset convention."""

    def __init__(
        self,
        dim: int,
        seq_len: int,
        pt_seq_len: int | None = None,
        theta: float = 10000.0,
        offset: int = 1,
    ) -> None:
        """Precompute two-dimensional sine and cosine frequency tables."""
        super().__init__()
        frequencies = 1.0 / (theta ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
        scale = 1.0 if pt_seq_len is None else pt_seq_len / seq_len
        positions = torch.arange(seq_len) * scale + offset
        frequencies = torch.einsum("...,f->...f", positions, frequencies)
        frequencies = frequencies.repeat_interleave(2, dim=-1)
        axial = broadcat((frequencies[None, :, :], frequencies[:, None, :]), dim=-1)
        self.register_buffer("freqs_cos", axial.cos().reshape(-1, axial.shape[-1]))
        self.register_buffer("freqs_sin", axial.sin().reshape(-1, axial.shape[-1]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Inject precomputed two-dimensional rotary position information."""
        freqs_cos = cast(torch.Tensor, self.freqs_cos)
        freqs_sin = cast(torch.Tensor, self.freqs_sin)
        return x * freqs_cos + rotate_half(x) * freqs_sin
