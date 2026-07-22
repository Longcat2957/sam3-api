# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from the SAM 3 reference implementation pinned in
# `models.lock.json`.  Kept local so production inference has no runtime
# dependency on the upstream repository.

"""Small neural-network layers shared by the interactive SAM mask head."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn


class MLPBlock(nn.Module):
    """Two-layer feed-forward block used by SAM's two-way transformer."""

    def __init__(
        self,
        embedding_dim: int,
        mlp_dim: int,
        act: type[nn.Module] = nn.GELU,
    ) -> None:
        """Initialize the projection layers without changing checkpoint key names."""
        super().__init__()
        self.lin1 = nn.Linear(embedding_dim, mlp_dim)
        self.lin2 = nn.Linear(mlp_dim, embedding_dim)
        self.act = act()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply linear → activation → linear."""
        hidden = cast(torch.Tensor, self.act(self.lin1(x)))
        return cast(torch.Tensor, self.lin2(hidden))


class LayerNorm2d(nn.Module):
    """Per-pixel channel normalization with SAM-compatible parameter names."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        """Create learnable channel scale and bias."""
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize a ``(batch, channels, height, width)`` tensor over channels."""
        mean = x.mean(dim=1, keepdim=True)
        variance = (x - mean).pow(2).mean(dim=1, keepdim=True)
        normalized = (x - mean) / torch.sqrt(variance + self.eps)
        return self.weight[:, None, None] * normalized + self.bias[:, None, None]
