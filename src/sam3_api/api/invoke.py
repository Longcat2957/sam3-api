"""Run injected blocking and async service operations on the correct executor."""

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from typing import cast


async def _resolve[Resolved](value: Resolved | Awaitable[Resolved]) -> Resolved:
    """Await a value that was obtained without blocking the ASGI event loop."""
    if inspect.isawaitable(value):
        return await cast(Awaitable[Resolved], value)
    return value


async def invoke[Resolved](
    operation: Callable[..., Resolved | Awaitable[Resolved]],
    *arguments: object,
) -> Resolved:
    """Call sync GPU services off-loop while preserving async fake/service support.

    A FastAPI async route must not execute a multi-second CUDA forward directly
    on its event loop: doing so would prevent concurrent requests from reaching
    the application's bounded GPU queue. Synchronous operations therefore run
    in the default thread pool; the service itself serializes GPU work.
    """
    if inspect.iscoroutinefunction(operation):
        return await _resolve(operation(*arguments))
    return await _resolve(await asyncio.to_thread(operation, *arguments))
