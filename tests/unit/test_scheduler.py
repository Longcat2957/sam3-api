"""Concurrency checks for the GPU scheduler without initializing CUDA."""

import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from sam3_api.errors import ErrorCode, Sam3ApiError
from sam3_api.runtime.config import RuntimeConfig
from sam3_api.runtime.metrics import MetricsRegistry
from sam3_api.runtime.scheduler import SerializedGpuExecutor, Work, current_work


def _wait_for(metrics, lane, count):
    expected = f'sam3_api_gpu_waiting{{lane="{lane}"}} {count}\n'
    deadline = time.monotonic() + 3
    while expected not in metrics.render_prometheus().decode():
        assert time.monotonic() < deadline, expected
        time.sleep(0.005)


def _run(executor, work, operation):
    token = current_work.set(work)
    try:
        return executor.run(operation)
    finally:
        current_work.reset(token)


def test_fifo_lanes_bound_sync_and_prevent_background_starvation():
    """A reserved background ticket survives a full sync lane and runs after three calls."""
    metrics = MetricsRegistry()
    executor = SerializedGpuExecutor(RuntimeConfig(max_queue_depth=5), metrics)
    entered, release = threading.Event(), threading.Event()
    order = []

    def block():
        entered.set()
        assert release.wait(5)

    with ThreadPoolExecutor(max_workers=7) as pool:
        active = pool.submit(executor.run, block)
        try:
            assert entered.wait(2)
            waiting = []
            for i in range(5):
                waiting.append(pool.submit(executor.run, lambda i=i: order.append(i)))
                _wait_for(metrics, "sync", i + 1)
            with pytest.raises(Sam3ApiError) as rejected:
                executor.run(lambda: pytest.fail("sync queue limit bypassed"))
            assert rejected.value.code == ErrorCode.REQUEST_REJECTED
            job = Work(time.monotonic() + 5, background=True)
            waiting.append(pool.submit(_run, executor, job, lambda: order.append("job")))
            _wait_for(metrics, "async", 1)
            assert order == []
        finally:
            release.set()
        active.result(2)
        for future in waiting:
            future.result(2)

    assert order == [0, 1, 2, "job", 3, 4]
    assert b"sam3_api_gpu_queue_depth 0\n" in metrics.render_prometheus()


def test_wait_timeout_and_cancellation_never_start_abandoned_work():
    """A cancelled or expired ticket releases capacity without acquiring the GPU."""
    metrics = MetricsRegistry()
    executor = SerializedGpuExecutor(RuntimeConfig(sync_wait_seconds=0.1), metrics)
    entered, release = threading.Event(), threading.Event()

    def block():
        entered.set()
        assert release.wait(4)

    def never():
        pytest.fail("abandoned work executed")

    with ThreadPoolExecutor(max_workers=2) as pool:
        active = pool.submit(executor.run, block)
        try:
            assert entered.wait(2)
            with pytest.raises(Sam3ApiError) as wait:
                executor.run(never)
            assert wait.value.code == ErrorCode.QUEUE_TIMEOUT
            assert wait.value.retry_after_seconds == 1
            job = Work(time.monotonic() + 10, background=True)
            abandoned = pool.submit(_run, executor, job, never)
            _wait_for(metrics, "async", 1)
            job.cancelled.set()
            with pytest.raises(Sam3ApiError) as cancelled:
                abandoned.result(2)
            assert cancelled.value.code == ErrorCode.CANCELLED
            _wait_for(metrics, "async", 0)
            with pytest.raises(Sam3ApiError) as expired:
                _run(executor, Work(time.monotonic() - 1), never)
            assert expired.value.code == ErrorCode.EXECUTION_TIMEOUT
        finally:
            release.set()
        active.result(2)
    assert executor.run(lambda: "ok") == "ok"


def test_watchdog_exits_only_the_stalled_worker():
    """Exercise the real fatal exit path in a disposable child process."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from sam3_api.runtime.config import RuntimeConfig
from sam3_api.runtime.scheduler import SerializedGpuExecutor
import time
scheduler = SerializedGpuExecutor(RuntimeConfig(gpu_watchdog_seconds=1))
scheduler.run(lambda: None)
time.sleep(1.1)
print("idle", flush=True)
scheduler.run(lambda: time.sleep(10))
""",
        ],
        timeout=7,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.stdout.strip() == "idle"
    assert result.returncode == 70
    assert "GPU call exceeded" in result.stderr
