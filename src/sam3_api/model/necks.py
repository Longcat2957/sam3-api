# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from facebookresearch/sam3 at commit
# 46957e47805eaa273f4aa7bbbd25a88bca9108ce, sam3/model/necks.py.
# Adapted code remains subject to the SAM License distributed with this service.

"""Simple FPN necks that adapt SAM 3 ViT features for detector heads."""

from __future__ import annotations

from copy import deepcopy
from typing import Protocol, cast

import torch
from torch import nn

from .core.data import NestedTensor


class _FeatureTrunk(Protocol):
    """Minimum protocol implemented by the ViT trunk used by these necks."""

    channel_list: list[int]

    def __call__(
        self, tensor_list: torch.Tensor | NestedTensor
    ) -> list[torch.Tensor | NestedTensor]:
        """Return feature levels in lowest-to-highest semantic order."""


def _make_fpn_branch(
    input_dim: int,
    output_dim: int,
    scale: float,
    *,
    use_bias: bool,
) -> nn.Sequential:
    """Build one named FPN branch in the native checkpoint layout."""
    branch = nn.Sequential()
    if scale == 4.0:
        branch.add_module(
            "dconv_2x2_0",
            nn.ConvTranspose2d(input_dim, input_dim // 2, kernel_size=2, stride=2),
        )
        branch.add_module("gelu", nn.GELU())
        branch.add_module(
            "dconv_2x2_1",
            nn.ConvTranspose2d(input_dim // 2, input_dim // 4, kernel_size=2, stride=2),
        )
        branch_input_dim = input_dim // 4
    elif scale == 2.0:
        branch.add_module(
            "dconv_2x2",
            nn.ConvTranspose2d(input_dim, input_dim // 2, kernel_size=2, stride=2),
        )
        branch_input_dim = input_dim // 2
    elif scale == 1.0:
        branch_input_dim = input_dim
    elif scale == 0.5:
        branch.add_module("maxpool_2x2", nn.MaxPool2d(kernel_size=2, stride=2))
        branch_input_dim = input_dim
    else:
        raise NotImplementedError(f"scale_factor={scale} is not supported")
    branch.add_module(
        "conv_1x1",
        nn.Conv2d(branch_input_dim, output_dim, kernel_size=1, bias=use_bias),
    )
    branch.add_module(
        "conv_3x3",
        nn.Conv2d(output_dim, output_dim, kernel_size=3, padding=1, bias=use_bias),
    )
    return branch


class Sam3DualViTDetNeck(nn.Module):
    """Dual FPN that supplies independent SAM 3 and interactive-SAM image features."""

    def __init__(
        self,
        trunk: nn.Module,
        position_encoding: nn.Module,
        d_model: int,
        scale_factors: tuple[float, ...] = (4.0, 2.0, 1.0, 0.5),
        add_sam2_neck: bool = False,
    ) -> None:
        """Create named FPN branches, preserving native state-dict hierarchy."""
        super().__init__()
        if not hasattr(trunk, "channel_list"):
            raise TypeError("trunk must expose channel_list")
        self.trunk = trunk
        self.position_encoding = position_encoding
        self.convs = nn.ModuleList()
        self.scale_factors = scale_factors
        channel_list = cast(list[int], trunk.channel_list)
        dimension = channel_list[-1]
        for scale in scale_factors:
            self.convs.append(_make_fpn_branch(dimension, d_model, scale, use_bias=True))
        self.sam2_convs: nn.ModuleList | None = deepcopy(self.convs) if add_sam2_neck else None

    def forward(
        self, tensor_list: torch.Tensor | NestedTensor
    ) -> tuple[
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor] | None,
        list[torch.Tensor] | None,
    ]:
        """Return detector and optional interactive FPN features plus position encodings."""
        trunk = cast(_FeatureTrunk, self.trunk)
        feature_levels = trunk(tensor_list)
        last_level = feature_levels[-1]
        if isinstance(last_level, NestedTensor):
            raise TypeError("dual neck expects a plain tensor-output ViT trunk")
        sam3_features: list[torch.Tensor] = []
        sam3_positions: list[torch.Tensor] = []
        sam2_features: list[torch.Tensor] | None = [] if self.sam2_convs is not None else None
        sam2_positions: list[torch.Tensor] | None = [] if self.sam2_convs is not None else None
        for index, branch in enumerate(self.convs):
            sam3_feature = branch(last_level)
            sam3_features.append(sam3_feature)
            sam3_positions.append(
                cast(torch.Tensor, self.position_encoding(sam3_feature)).to(sam3_feature.dtype)
            )
            if (
                self.sam2_convs is not None
                and sam2_features is not None
                and sam2_positions is not None
            ):
                sam2_feature = self.sam2_convs[index](last_level)
                sam2_features.append(sam2_feature)
                sam2_positions.append(
                    cast(torch.Tensor, self.position_encoding(sam2_feature)).to(sam2_feature.dtype)
                )
        return sam3_features, sam3_positions, sam2_features, sam2_positions


class Sam3TriViTDetNeck(nn.Module):
    """Three-head FPN for detector, interactive, and propagation feature consumers."""

    def __init__(
        self,
        trunk: nn.Module,
        position_encoding: nn.Module,
        d_model: int,
        neck_norm: nn.Module | None = None,
        scale_factors: tuple[float, ...] = (4.0, 2.0, 1.0),
    ) -> None:
        """Create independently weighted detector/interactive/propagation FPNs."""
        super().__init__()
        if not hasattr(trunk, "channel_list"):
            raise TypeError("trunk must expose channel_list")
        self.trunk = trunk
        self.position_encoding = position_encoding
        self.convs = nn.ModuleList()
        self.scale_factors = scale_factors
        dimension = cast(list[int], trunk.channel_list)[-1]
        for scale in scale_factors:
            self.convs.append(
                _make_fpn_branch(dimension, d_model, scale, use_bias=neck_norm is None)
            )
        self.interactive_convs = deepcopy(self.convs)
        self.propagation_convs = deepcopy(self.convs)

    def forward(
        self,
        tensor_list: torch.Tensor | NestedTensor,
        *,
        need_sam3_out: bool = True,
        need_interactive_out: bool = True,
        need_propagation_out: bool = True,
    ) -> tuple[
        list[NestedTensor],
        list[torch.Tensor],
        list[NestedTensor],
        list[torch.Tensor],
        list[NestedTensor],
        list[torch.Tensor],
    ]:
        """Return only requested FPN outputs while preserving source return order."""
        trunk = cast(_FeatureTrunk, self.trunk)
        feature_levels = trunk(tensor_list)
        last_level = feature_levels[-1]
        if isinstance(last_level, NestedTensor):
            feature_tensor = last_level.tensors
            feature_mask = last_level.mask
        else:
            feature_tensor = last_level
            feature_mask = None
        sam3_features: list[NestedTensor] = []
        interactive_features: list[NestedTensor] = []
        propagation_features: list[NestedTensor] = []
        sam3_positions: list[torch.Tensor] = []
        interactive_positions: list[torch.Tensor] = []
        propagation_positions: list[torch.Tensor] = []
        for detector_branch, interactive_branch, propagation_branch in zip(
            self.convs,
            self.interactive_convs,
            self.propagation_convs,
            strict=True,
        ):
            if need_sam3_out:
                output = detector_branch(feature_tensor)
                sam3_features.append(NestedTensor(output, feature_mask))
                sam3_positions.append(
                    cast(torch.Tensor, self.position_encoding(output)).to(output.dtype)
                )
            if need_interactive_out:
                output = interactive_branch(feature_tensor)
                interactive_features.append(NestedTensor(output, feature_mask))
                interactive_positions.append(
                    cast(torch.Tensor, self.position_encoding(output)).to(output.dtype)
                )
            if need_propagation_out:
                output = propagation_branch(feature_tensor)
                propagation_features.append(NestedTensor(output, feature_mask))
                propagation_positions.append(
                    cast(torch.Tensor, self.position_encoding(output)).to(output.dtype)
                )
        return (
            sam3_features,
            sam3_positions,
            interactive_features,
            interactive_positions,
            propagation_features,
            propagation_positions,
        )
