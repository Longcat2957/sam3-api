# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from the SAM 3 reference implementation pinned in
# `models.lock.json`.  The original optional performance library is replaced by
# a PyTorch-only implementation.

"""PyTorch-only fused-operation fallbacks used by the visual backbone."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
import torch.nn.functional as functional
from torch import nn


def addmm_act(
    activation: type[nn.Module] | Callable[[torch.Tensor], torch.Tensor],
    linear: nn.Linear,
    mat1: torch.Tensor,
) -> torch.Tensor:
    """Run SAM 3's inference-only bfloat16 linear-plus-activation operation.

    PyTorch's private aten implementation is used when available, matching the
    upstream fast path.  A pure-PyTorch fallback preserves tensor layout and
    activation semantics without Triton or a custom extension.
    """
    if torch.is_grad_enabled():
        raise ValueError("addmm_act is an inference-only operation")
    if linear.bias is None:
        raise ValueError("SAM 3 fused MLP expects a biased linear layer")
    bias = linear.bias.detach().to(torch.bfloat16)
    input_bf16 = mat1.to(torch.bfloat16)
    weight = linear.weight.detach().to(torch.bfloat16)
    flattened = input_bf16.reshape(-1, input_bf16.shape[-1])
    is_relu = activation in (functional.relu, nn.ReLU)
    is_gelu = activation in (functional.gelu, nn.GELU)
    if not (is_relu or is_gelu):
        raise ValueError(f"unexpected fused activation: {activation}")

    try:
        operation = torch.ops.aten._addmm_activation
        output = operation(bias, flattened, weight.t(), beta=1, alpha=1, use_gelu=is_gelu)
    except (AttributeError, RuntimeError):
        output = functional.linear(flattened, weight, bias)
        output = functional.gelu(output) if is_gelu else functional.relu(output)
    return cast(torch.Tensor, output).reshape(*mat1.shape[:-1], output.shape[-1])
