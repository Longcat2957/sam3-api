# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from the SAM 3 reference implementation pinned in
# `models.lock.json`.

"""Optional activation-checkpoint wrappers retained for model compatibility."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from functools import wraps
from typing import Any, cast

import torch
from torch import nn
from torch.utils import checkpoint
from torch.utils._pytree import tree_map_only


def activation_ckpt_wrapper[ReturnT](
    module: nn.Module | Callable[..., ReturnT],
) -> Callable[..., ReturnT]:
    """Wrap a module/function with an ``act_ckpt_enable`` keyword switch.

    Inference calls use the direct branch.  The checkpoint branch mirrors the
    upstream positional-argument conversion for compatible training-style calls.
    """

    @wraps(module)
    def wrapped(
        *args: Any,
        act_ckpt_enable: bool = True,
        use_reentrant: bool = False,
        **kwargs: Any,
    ) -> ReturnT:
        if not act_ckpt_enable:
            return cast(Callable[..., ReturnT], module)(*args, **kwargs)
        if args:
            raise ValueError("activation checkpointing requires keyword arguments")

        callable_fn = module.forward if isinstance(module, nn.Module) else module
        signature = inspect.signature(callable_fn)
        positional: list[Any] = []
        remaining = dict(kwargs)
        for parameter in signature.parameters.values():
            if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                continue
            if parameter.name in remaining:
                positional.append(remaining.pop(parameter.name))
            elif parameter.default is not inspect.Parameter.empty:
                positional.append(parameter.default)
            elif parameter.kind is not inspect.Parameter.VAR_POSITIONAL:
                raise ValueError(f"missing positional argument: {parameter.name}")

        for name, value in tuple(remaining.items()):
            if isinstance(value, torch.Tensor):
                remaining[name] = "_REMOVED_BY_ACT_CKPT_WRAPPER_"
        output = checkpoint.checkpoint(
            cast(Callable[..., Any], module),
            *positional,
            use_reentrant=use_reentrant,
            **remaining,
        )
        return cast(ReturnT, output)

    return wrapped


def clone_output_wrapper[ReturnT](function: Callable[..., ReturnT]) -> Callable[..., ReturnT]:
    """Clone CUDA tensor leaves in a function result to protect compiled paths."""

    @wraps(function)
    def wrapped(*args: Any, **kwargs: Any) -> ReturnT:
        output = function(*args, **kwargs)
        cloned = tree_map_only(
            torch.Tensor,
            lambda value: value.clone() if value.is_cuda else value,
            output,
        )
        return cast(ReturnT, cloned)

    return wrapped
