"""Exercise asynchronous inference with deterministic services and real ASGI lifespans."""

import asyncio
import json
import threading
from contextlib import asynccontextmanager

import httpx2
import pytest

from sam3_api.api.contracts import ImageSegmentationResult
from sam3_api.errors import ErrorCode, Sam3ApiError
from sam3_api.main import create_app
from sam3_api.runtime.config import RuntimeConfig
from sam3_api.runtime.state import RuntimeState

IMAGE = "/v1/async/images/segmentations"
BATCH = "/v1/async/image-batches/segmentations"
VIDEO = "/v1/async/videos/sessions/12/propagations"


class _Images:
    max_upload_bytes = 10

    def __init__(self):
        self.calls = []

    def segment(self, image, prompt):
        self.calls.append((image, prompt.text))
        if image == b"busy":
            raise Sam3ApiError(ErrorCode.REQUEST_REJECTED, "GPU busy", retryable=True)
        if image == b"error":
            raise RuntimeError("private driver detail")
        return ImageSegmentationResult(original_width=len(image), original_height=1)


@asynccontextmanager
async def _client(*, images=None, videos=None, ready=True, **options):
    state = RuntimeState()
    if ready:
        state.mark_ready()
    app = create_app(
        config=RuntimeConfig(**options),
        runtime_state=state,
        image_service=images,
        video_service=videos,
    )
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(
            base_url="http://test", transport=httpx2.ASGITransport(app=app)
        ) as client,
    ):
        yield client


async def _image(client, payload=b"image", prompt='{"text":"car"}'):
    return await client.post(
        IMAGE, files={"image": ("a.png", payload)}, data={"request_json": prompt}
    )


async def _batch(client, *payloads):
    return await client.post(
        BATCH,
        files=[("images", ("a.png", p)) for p in payloads],
        data={"requests_json": json.dumps([{"text": f"item{i}"} for i in range(len(payloads))])},
    )


async def _wait(client, path, status="succeeded"):
    async with asyncio.timeout(3):
        while True:
            result = await client.get(path)
            assert result.status_code == 200
            info = result.json()
            if info["status"] == status:
                return info
            assert info["status"] in ("queued", "running", "cancelling"), info
            await asyncio.sleep(0.005)


def test_nonblocking_submission_and_ordered_batch_result():
    """An unfinished GPU call cannot block job acceptance, polling or health checks."""
    started, release = threading.Event(), threading.Event()

    class Blocking(_Images):
        def segment(self, image, prompt):
            if image == b"second":
                started.set()
                assert release.wait(timeout=3)
            return super().segment(image, prompt)

    async def run():
        service = Blocking()
        async with _client(images=service) as client:
            try:
                response = await _batch(client, b"1", b"second")
                assert response.status_code == 202
                path = response.headers["location"]
                assert path == "/v1/jobs/" + response.json()["job_id"]
                assert response.json()["status"] == "queued"
                assert await asyncio.to_thread(started.wait, 1)
                pending = await client.get(path + "/result")
                assert pending.status_code == 202 and pending.headers["retry-after"] == "1"
                assert pending.json()["completed"] == 1
                assert (await client.get(path)).json()["status"] == "running"
                assert (await client.get("/health/live")).status_code == 200
                assert (await client.delete(path)).status_code == 409
            finally:
                release.set()
            info = await _wait(client, path)
            assert info["total"] == info["completed"] == 2
            assert info["expires_at"] and not info["error"]
            result = await client.get(path + "/result")
            assert result.status_code == 200
            assert [item["original_width"] for item in result.json()["items"]] == [1, 6]
            assert (await client.get(path + "/result")).json() == result.json()
            assert service.calls == [(b"1", "item0"), (b"second", "item1")]
            assert (await client.delete(path)).status_code == 204
            assert (await client.get(path)).status_code == 404
            assert (await client.get(path + "/result")).status_code == 404

    asyncio.run(run())


def test_job_validation_limits_and_failure_isolation():
    """Reuse multipart limits, prevent partial output and keep later jobs usable."""

    async def run():
        images = _Images()
        async with _client(images=images, ready=False) as client:
            assert (await _image(client)).status_code == 503
        async with _client(
            images=images, max_image_batch_items=2, max_image_batch_upload_bytes=8
        ) as client:
            assert (await _image(client, b"a" * 11)).status_code == 413
            assert (await _image(client, prompt="bad")).status_code == 422
            assert (await _batch(client, b"1", b"2", b"3")).status_code == 413
            assert (await _batch(client, b"abcd", b"12345")).status_code == 413
            assert not images.calls
            failed = (await _batch(client, b"ok", b"busy")).headers["location"]
            error = (await _image(client, b"error")).headers["location"]
            good = (await _image(client)).headers["location"]
            info = await _wait(client, failed, "failed")
            assert info["completed"] == 1
            assert info["error"] == {
                "code": "request_rejected",
                "message": "GPU busy",
                "retryable": True,
            }
            assert (await client.get(failed + "/result")).status_code == 409
            info = await _wait(client, error, "failed")
            assert info["error"]["code"] == "internal_error" and "private" not in str(info)
            await _wait(client, good)
            assert (await client.get(good + "/result")).json()["items"][0]["original_width"] == 5
        async with _client(images=images, max_job_result_bytes=32) as client:
            path = (await _image(client)).headers["location"]
            info = await _wait(client, path, "failed")
            assert info["error"]["code"] == "result_too_large"
            assert (await client.get(path + "/result")).status_code == 409

    asyncio.run(run())


def test_queued_and_running_cancellation_and_capacity():
    """Cancellation never starts a queued job or the next item of an active batch."""

    async def run():
        started, release = asyncio.Event(), asyncio.Event()

        class Pausing(_Images):
            async def segment(self, image, prompt):
                if image == b"pause":
                    started.set()
                    await release.wait()
                return super().segment(image, prompt)

        images = Pausing()
        async with _client(images=images, max_jobs=2) as client:
            try:
                running = (await _batch(client, b"pause", b"never")).headers["location"]
                await asyncio.wait_for(started.wait(), timeout=1)
                queued = (await _image(client, b"skip")).headers["location"]
                assert (await client.get(queued)).json()["status"] == "queued"
                full = await _image(client)
                assert full.status_code == 429 and full.headers["retry-after"] == "1"
                for _ in range(2):
                    assert (await client.post(queued + "/cancel")).json()["status"] == "cancelled"
                assert (await _image(client)).status_code == 429
                await client.delete(queued)
                last = (await _image(client, b"last")).headers["location"]
                assert (await client.post(running + "/cancel")).json()["status"] == "cancelling"
            finally:
                release.set()
            await _wait(client, running, "cancelled")
            assert (await client.get(running + "/result")).status_code == 409
            await _wait(client, last)
            assert images.calls == [(b"pause", "item0"), (b"last", "car")]

    asyncio.run(run())


def test_automatic_expiry_releases_capacity():
    """The TTL starts at completion and frees retained output without a manual delete."""

    async def run():
        async with _client(images=_Images(), max_jobs=1, job_ttl_seconds=1) as client:
            path = (await _image(client)).headers["location"]
            await _wait(client, path)
            assert (await _image(client)).status_code == 429
            async with asyncio.timeout(2):
                while (await client.get(path)).status_code != 404:
                    await asyncio.sleep(0.02)
            assert (await _image(client)).status_code == 202

    asyncio.run(run())


class _Videos:
    def __init__(self):
        self.stopped = []
        self.closed = []
        self.entered = asyncio.Event()
        self.cancelled = asyncio.Event()

    def propagate(self, session_id, request):
        from sam3_api.api.contracts import VideoPropagationFrameEvent

        assert session_id == 12
        frame = VideoPropagationFrameEvent(frame_index=1, objects=())

        def stream():
            try:
                yield frame
                yield VideoPropagationFrameEvent(frame_index=2, objects=())
            finally:
                self.closed.append("sync")

        async def paused():
            try:
                yield frame
                self.entered.set()
                await self.cancelled.wait()
            finally:
                self.closed.append("async")

        return paused() if request.direction == "both" else stream()

    def cancel_propagation(self, session_id):
        self.stopped.append(session_id)
        self.cancelled.set()


def test_video_job_ndjson_and_limits():
    """Retain complete NDJSON only and release the iterator when a result is too large."""

    async def run():
        service = _Videos()
        async with _client(videos=service) as client:
            assert (await _image(client)).status_code == 404
            assert (await client.post(VIDEO, json={})).status_code == 422
            path = (await client.post(VIDEO, json={"direction": "forward"})).headers["location"]
            info = await _wait(client, path)
            assert info["total"] is None and info["completed"] == 2
            result = await client.get(path + "/result")
            assert result.headers["content-type"] == "application/x-ndjson"
            assert [json.loads(line)["frame_index"] for line in result.text.splitlines()] == [1, 2]
            assert not service.stopped and service.closed == ["sync"]
        async with _client(videos=service, max_job_result_bytes=1) as client:
            path = (await client.post(VIDEO, json={"direction": "forward"})).headers["location"]
            assert (await _wait(client, path, "failed"))["error"]["code"] == "result_too_large"
            assert service.stopped == [12] and service.closed == ["sync", "sync"]

    asyncio.run(run())


@pytest.mark.parametrize("shutdown", [True, False])
def test_active_video_cancellation_and_shutdown(shutdown):
    """Shutdown interrupts the owned stream and never launches the pending operation."""

    async def run():
        service = _Videos()
        images = _Images()
        async with _client(videos=service, images=images) as client:
            response = await client.post(VIDEO, json={"direction": "both"})
            path = response.headers["location"]
            await asyncio.wait_for(service.entered.wait(), timeout=1)
            assert (await client.get(path)).json()["completed"] == 1
            queued = (await _image(client)).headers["location"]
            if not shutdown:
                await client.post(path + "/cancel")
                await _wait(client, path, "cancelled")
                await _wait(client, queued)
        assert service.stopped == [12] and service.closed == ["async"]
        assert len(images.calls) == (0 if shutdown else 1)

    asyncio.run(asyncio.wait_for(run(), timeout=3))


def test_idempotency_compares_content_and_replays_at_capacity():
    """Concurrent replays share one execution, and deletion releases the key."""

    async def run():
        images = _Images()
        async with _client(images=images, max_jobs=1) as client:

            async def submit(payload=b"img", prompt='{"text":"car"}', key="unit-key"):
                return await client.post(
                    IMAGE,
                    files={"image": ("a.png", payload)},
                    data={"request_json": prompt},
                    headers={"Idempotency-Key": key},
                )

            results = await asyncio.gather(*(submit() for _ in range(6)))
            assert {r.status_code for r in results} == {202}
            path = results[0].headers["location"]
            assert {r.headers["location"] for r in results} == {path}
            await _wait(client, path)
            assert (await submit(prompt='{ "text": "car" }')).headers["location"] == path
            assert (await submit(b"other")).status_code == 409
            assert (await submit(prompt='{"text":"dog"}')).status_code == 409
            assert (await submit(key="second")).status_code == 429
            assert (await submit(key="x" * 129)).status_code == 422
            assert len(images.calls) == 1
            await client.delete(path)
            new = await submit()
            assert new.headers["location"] != path
            await _wait(client, new.headers["location"])
            assert len(images.calls) == 2

    asyncio.run(run())


def test_transient_retries_are_bounded_and_never_repeat_completed_items():
    """Retry only pre-execution admission, exposing counts and retaining no partial output."""
    from sam3_api.errors import TransientAdmissionError

    class Intermittent(_Images):
        def segment(self, image, prompt):
            if image == b"always" or (image == b"once" and len(self.calls) == 1):
                self.calls.append((image, prompt.text))
                raise TransientAdmissionError(ErrorCode.REQUEST_REJECTED, "busy", retryable=True)
            return super().segment(image, prompt)

    async def run():
        service = Intermittent()
        async with _client(images=service, job_max_retries=1) as client:
            job = (await _batch(client, b"start", b"once")).headers["location"]
            info = await _wait(client, job)
            assert info["retries"] == 1 and info["completed"] == 2
            assert [call[0] for call in service.calls] == [b"start", b"once", b"once"]
            fail = (await _image(client, b"always")).headers["location"]
            assert (await _wait(client, fail, "failed"))["retries"] == 1
            assert len(service.calls) == 5
            metrics = (await client.get("/metrics")).text
            assert "sam3_api_job_retries_total 2" in metrics
            assert 'sam3_api_jobs{status="failed"} 1' in metrics
            assert 'sam3_api_job_failures_total{code="request_rejected"} 1' in metrics
            assert fail.split("/")[-1] not in metrics

    asyncio.run(run())


def test_expires_waiting_job_and_discards_overdue_result():
    """Pending work times out even while a previous operation is still blocked."""

    async def run():
        release = asyncio.Event()
        started = asyncio.Event()

        class Hanging(_Images):
            async def segment(self, image, prompt):
                started.set()
                await release.wait()
                return super().segment(image, prompt)

        images = Hanging()
        async with _client(images=images, async_wait_seconds=0.1, job_timeout_seconds=0.05) as c:
            running = (await _image(c)).headers["location"]
            await asyncio.wait_for(started.wait(), 1)
            try:
                waiting = (await _image(c)).headers["location"]
                queued = await _wait(c, waiting, "failed")
                assert queued["error"]["code"] == "queue_timeout"
            finally:
                release.set()
            failed = await _wait(c, running, "failed")
            assert failed["error"]["code"] == "execution_timeout"
            assert (await c.get(running + "/result")).status_code == 409
            assert len(images.calls) == 1

    asyncio.run(run())


def test_background_submission_survives_a_full_synchronous_gpu_queue():
    """Carry the background context across ASGI and the native worker thread boundary."""
    from sam3_api.runtime.metrics import MetricsRegistry
    from sam3_api.runtime.scheduler import SerializedGpuExecutor

    async def run():
        metrics = MetricsRegistry()
        executor = SerializedGpuExecutor(RuntimeConfig(), metrics)
        entered, release = threading.Event(), threading.Event()

        class Shared(_Images):
            def segment(self, image, prompt):
                def operation():
                    if image == b"block":
                        entered.set()
                        assert release.wait(4)
                    return _Images.segment(self, image, prompt)

                return executor.run(operation)

        async def wait_lane(lane):
            async with asyncio.timeout(2):
                while f'sam3_api_gpu_waiting{{lane="{lane}"}} 1' not in (
                    metrics.render_prometheus().decode()
                ):
                    await asyncio.sleep(0.005)

        service = Shared()
        async with _client(images=service) as client:

            async def sync(payload):
                return await client.post(
                    "/v1/images/segmentations",
                    files={"image": ("a.png", payload)},
                    data={"request_json": '{"text":"car"}'},
                )

            first = asyncio.create_task(sync(b"block"))
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                second = asyncio.create_task(sync(b"second"))
                await wait_lane("sync")
                assert (await sync(b"reject")).status_code == 429
                response = await _image(client, b"job")
                assert response.status_code == 202
                job = response.headers["location"]
                await wait_lane("async")
                assert (await client.get(job + "/result")).status_code == 202
                assert (await client.get("/health/ready")).status_code == 200
            finally:
                release.set()
            assert (await first).status_code == (await second).status_code == 200
            assert (await _wait(client, job))["retries"] == 0
            assert [x[0] for x in service.calls] == [b"block", b"second", b"job"]

    asyncio.run(run())


def test_sync_batch_stops_on_timeout_or_disconnect(monkeypatch):
    """Only the native call in flight runs to completion after abandonment."""
    from fastapi import Request

    class Slow(_Images):
        async def segment(self, image, prompt):
            await asyncio.sleep(0.16)
            return super().segment(image, prompt)

    async def run():
        async def request(client):
            return await client.post(
                "/v1/image-batches/segmentations",
                files=[("images", ("a.png", p)) for p in [b"first", b"next"]],
                data={"requests_json": '[{"text":"car"},{"text":"car"}]'},
            )

        async def disconnected(_request):
            return True

        images = Slow()
        async with _client(images=images, sync_timeout_seconds=0.05) as client:
            response = await request(client)
            assert response.status_code == 504
            assert response.json()["error"]["code"] == "execution_timeout"
        monkeypatch.setattr(Request, "is_disconnected", disconnected)
        async with _client(images=images) as client:
            assert (await request(client)).json()["error"]["code"] == "cancelled"
            job = (await _image(client)).headers["location"]
            await _wait(client, job)
        assert [x[0] for x in images.calls] == [b"first", b"first", b"image"]

    asyncio.run(run())


def test_idempotency_covers_ordered_batches_video_sessions_and_cross_route_reuse():
    """Bind a key to the full ordered batch or the exact prompted video request."""

    async def run():
        service = _Videos()
        async with _client(images=_Images(), videos=service) as c:

            async def batch(*payloads):
                return await c.post(
                    BATCH,
                    headers={"Idempotency-Key": "batch"},
                    files=[("images", ("a.png", item)) for item in payloads],
                    data={"requests_json": '[{"text":"dog"},{"text":"dog"}]'},
                )

            first = await batch(b"one", b"two")
            assert first.status_code == 202
            assert (await batch(b"one", b"two")).headers["location"] == first.headers["location"]
            assert (await batch(b"two", b"one")).status_code == 409

            async def video(path=VIDEO, key="video", direction="forward"):
                return await c.post(
                    path, headers={"Idempotency-Key": key}, json={"direction": direction}
                )

            assert (await video(key="batch")).status_code == 409
            job = (await video()).headers["location"]
            await _wait(c, job)
            assert (await video()).headers["location"] == job
            assert (await video(VIDEO.replace("/12/", "/13/"))).status_code == 409
            assert (await video(direction="backward")).status_code == 409
            assert service.closed == ["sync"]

    asyncio.run(run())


def test_cancel_during_retry_backoff_and_disable_retries():
    """Retry delays yield to cancellation, even if the advice is to wait much longer."""
    from sam3_api.errors import TransientAdmissionError

    async def run():
        attempted = asyncio.Event()

        class Rejected(_Images):
            async def segment(self, image, prompt):
                self.calls.append(image)
                attempted.set()
                raise TransientAdmissionError(
                    ErrorCode.GPU_RECOVERING, "busy", retryable=True, retry_after_seconds=10
                )

        images = Rejected()
        async with _client(images=images) as c:
            path = (await _image(c)).headers["location"]
            await asyncio.wait_for(attempted.wait(), 1)
            await c.post(path + "/cancel")
            assert (await _wait(c, path, "cancelled"))["retries"] == 0
        async with _client(images=images, job_max_retries=0) as c:
            path = (await _image(c)).headers["location"]
            assert (await _wait(c, path, "failed"))["retries"] == 0
        assert len(images.calls) == 2

    asyncio.run(asyncio.wait_for(run(), 3))
