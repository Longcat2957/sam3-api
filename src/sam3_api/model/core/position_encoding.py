# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from the SAM 3 reference implementation pinned in
# `models.lock.json`.

"""Sine/cosine position encodings used by SAM 3 detector components."""

from __future__ import annotations

import math

import torch
from torch import nn


class PositionEmbeddingSine(nn.Module):
    """Two-dimensional sine position encoding with a device-aware shape cache."""

    def __init__(
        self,
        num_pos_feats: int,
        temperature: int = 10000,
        normalize: bool = True,
        scale: float | None = None,
        precompute_resolution: int | None = None,
    ) -> None:
        """Initialize encoding constants and optionally prime common SAM 3 sizes."""
        super().__init__()
        if num_pos_feats % 2 != 0:
            raise ValueError("num_pos_feats must be even")
        if scale is not None and not normalize:
            raise ValueError("normalize must be True when scale is provided")
        self.num_pos_feats = num_pos_feats // 2
        self.temperature = temperature
        self.normalize = normalize
        self.scale = 2 * math.pi if scale is None else scale
        self.cache: dict[tuple[int, int, str, int | None], torch.Tensor] = {}

        if precompute_resolution is not None:
            self._precompute(precompute_resolution)

    def _precompute(self, resolution: int) -> None:
        """Prime the cache for FPN resolutions used by the 1008px SAM 3 model."""
        sizes = (
            (int(resolution // 3.5), int(resolution // 3.5)),
            (resolution // 4, resolution // 4),
            (int(resolution // 7), int(resolution // 7)),
            (resolution // 8, resolution // 8),
            (int(resolution // 14), int(resolution // 14)),
            (resolution // 16, resolution // 16),
            (int(resolution // 28), int(resolution // 28)),
            (resolution // 32, resolution // 32),
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for height, width in sizes:
            encoded = self.forward(torch.zeros((1, 1, height, width), device=device))
            cache_key = self._cache_key(height, width, encoded.device)
            self.cache[cache_key] = encoded[0].clone().detach()

    @staticmethod
    def _cache_key(
        height: int, width: int, device: torch.device
    ) -> tuple[int, int, str, int | None]:
        """Return a cache key that never serves a CPU table to a CUDA tensor."""
        return height, width, device.type, device.index

    def _encode_xy(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode normalized x/y coordinate vectors using upstream frequency layout."""
        if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
            raise ValueError("x and y must be equally-sized one-dimensional tensors")
        x_embed = x * self.scale
        y_embed = y * self.scale
        dimensions = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dimensions = self.temperature ** (2 * (dimensions // 2) / self.num_pos_feats)
        position_x = x_embed[:, None] / dimensions
        position_y = y_embed[:, None] / dimensions
        position_x = torch.stack(
            (position_x[:, 0::2].sin(), position_x[:, 1::2].cos()), dim=2
        ).flatten(1)
        position_y = torch.stack(
            (position_y[:, 0::2].sin(), position_y[:, 1::2].cos()), dim=2
        ).flatten(1)
        return position_x, position_y

    @torch.no_grad()
    def encode_boxes(
        self, x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, h: torch.Tensor
    ) -> torch.Tensor:
        """Encode normalized box centers plus width/height values."""
        position_x, position_y = self._encode_xy(x, y)
        return torch.cat((position_y, position_x, h[:, None], w[:, None]), dim=1)

    encode = encode_boxes

    @torch.no_grad()
    def encode_points(self, x: torch.Tensor, y: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Encode batched normalized points and their positive/negative labels."""
        batch_x, points_x = x.shape
        batch_y, points_y = y.shape
        batch_labels, points_labels = labels.shape
        if (batch_x, points_x) != (batch_y, points_y) or (batch_x, points_x) != (
            batch_labels,
            points_labels,
        ):
            raise ValueError("point coordinates and labels must have matching shapes")
        position_x, position_y = self._encode_xy(x.flatten(), y.flatten())
        position_x = position_x.reshape(batch_x, points_x, -1)
        position_y = position_y.reshape(batch_y, points_y, -1)
        return torch.cat((position_y, position_x, labels[:, :, None]), dim=2)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return a ``(batch, channels, height, width)`` spatial encoding."""
        height, width = x.shape[-2:]
        cache_key = self._cache_key(height, width, x.device)
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached[None].repeat(x.shape[0], 1, 1, 1)

        y_embed = (
            torch.arange(1, height + 1, dtype=torch.float32, device=x.device)
            .view(1, -1, 1)
            .repeat(x.shape[0], 1, width)
        )
        x_embed = (
            torch.arange(1, width + 1, dtype=torch.float32, device=x.device)
            .view(1, 1, -1)
            .repeat(x.shape[0], height, 1)
        )
        if self.normalize:
            epsilon = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + epsilon) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + epsilon) * self.scale

        dimensions = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dimensions = self.temperature ** (2 * (dimensions // 2) / self.num_pos_feats)
        position_x = x_embed[:, :, :, None] / dimensions
        position_y = y_embed[:, :, :, None] / dimensions
        position_x = torch.stack(
            (position_x[:, :, :, 0::2].sin(), position_x[:, :, :, 1::2].cos()), dim=4
        ).flatten(3)
        position_y = torch.stack(
            (position_y[:, :, :, 0::2].sin(), position_y[:, :, :, 1::2].cos()), dim=4
        ).flatten(3)
        position = torch.cat((position_y, position_x), dim=3).permute(0, 3, 1, 2)
        self.cache[cache_key] = position[0]
        return position
