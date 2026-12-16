"""Run injected blocking and async service operations on the correct executor."""

import asyncio
import inspect
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from typing import cast

from fastapi import Request

from sam3_api.runtime.scheduler import Work, current_work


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
    work = current_work.get()
    if work is not None and not work.background:
        work.check()
    if inspect.iscoroutinefunction(operation):
        result: Resolved = await _resolve(operation(*arguments))
    else:
        result = await _resolve(await asyncio.to_thread(operation, *arguments))
    if work is not None and not work.background and work.video_stop is None:
        work.check()
    return result


async def sync_request(request: Request) -> AsyncIterator[None]:
    """Bind the whole synchronous REST call to one cooperative time budget."""
    work = Work(time.monotonic() + request.app.state.runtime_config.sync_timeout_seconds)
    token = current_work.set(work)

    async def monitor() -> None:
        while True:
            await asyncio.sleep(0.1)
            # StreamingResponse handles disconnects itself once the stream starts.
            if work.video_stop is not None:
                return
            if await request.is_disconnected():
                work.cancelled.set()
                return

    task = asyncio.create_task(monitor())
    try:
        yield
    finally:
        task.cancel()
        work.cancelled.set()
        work.stop_video()
        current_work.reset(token)
        with suppress(asyncio.CancelledError):
            await task
