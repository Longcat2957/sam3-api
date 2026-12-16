"""CPU-only lifecycle tests for the model-independent video application service."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import numpy as np
import pytest

from sam3_api.api.contracts import VideoPromptRequest, VideoPropagationRequest
from sam3_api.application.video_service import (
    VideoApiAdapter,
    VideoApplicationService,
    VideoPromptInput,
    VideoPropagationInput,
    VideoTrackedObject,
    VideoTrackerPrompt,
)
from sam3_api.errors import ErrorCode, Sam3ApiError
from sam3_api.media.video import VideoDecodeCancelled, VideoFrame, VideoProbe
from sam3_api.runtime.config import RuntimeConfig
from sam3_api.runtime.gpu import GpuRecoveryController
from sam3_api.runtime.metrics import MetricsRegistry
from sam3_api.runtime.state import RuntimeState
from sam3_api.serialization.rle import decode_binary_mask


class _FakeCuda:
    """CPU test double that makes recovery admission and probe calls succeed."""

    def mem_get_info(self, device: object = None) -> tuple[int, int]:
        """Return ample fake driver memory."""
        del device
        return 10_000_000_000, 12_000_000_000

    def memory_allocated(self, device: object = None) -> int:
        """Return a small deterministic allocator count."""
        del device
        return 1

    def memory_reserved(self, device: object = None) -> int:
        """Return a small deterministic reserved-byte count."""
        del device
        return 1

    def empty_cache(self) -> None:
        """Model a successful cache release during OOM recovery."""

    def synchronize(self, device: object = None) -> None:
        """Model a successful tiny CUDA recovery probe."""
        del device


@dataclass(slots=True)
class _FakePreparedVideo:
    """Reusable in-memory sequential frame source implementing the prepared-video shape."""

    probe: VideoProbe
    frames: tuple[VideoFrame, ...]
    closed: bool = False
    iterating: bool = False
    iterator_count: int = 0

    def iter_frames(
        self,
        *,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> Iterator[VideoFrame]:
        """Yield frames in source order and enforce one live iterator at a time."""
        if self.closed:
            raise RuntimeError("prepared video is already closed")
        if self.iterating:
            raise RuntimeError("only one frame iterator may be active")
        self.iterating = True
        self.iterator_count += 1
        try:
            for frame in self.frames:
                if is_cancelled is not None and is_cancelled():
                    raise VideoDecodeCancelled("fake decode cancelled")
                yield frame
        finally:
            self.iterating = False

    def close(self) -> None:
        """Mark the fake staging resource closed."""
        self.closed = True


class _FakeDecoder:
    """Create fresh in-memory staged videos without FFmpeg or filesystem input."""

    def __init__(self, frames: tuple[VideoFrame, ...]) -> None:
        """Retain deterministic source frames for every open operation."""
        self._frames = frames
        self.opened: list[_FakePreparedVideo] = []
        self.filenames: list[str] = []

    def open_bytes(
        self,
        payload: bytes,
        filename: str,
        *,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> _FakePreparedVideo:
        """Return a newly owned fake source after recording request metadata."""
        assert payload == b"video"
        assert is_cancelled is None
        self.filenames.append(filename)
        first = self._frames[0]
        height, width, _ = first.pixels.shape
        prepared = _FakePreparedVideo(
            probe=VideoProbe(
                duration_seconds=float(len(self._frames)) / 2.0,
                frame_count=len(self._frames),
                width=width,
                height=height,
                frames_per_second=2.0,
                frame_count_is_estimate=False,
            ),
            frames=self._frames,
        )
        self.opened.append(prepared)
        return prepared


@dataclass(slots=True)
class _FakeTrackerState:
    """Opaque state token whose fields make cleanup observations easy in tests."""

    identifier: int
    objects: set[int] = field(default_factory=set)
    closed: bool = False


class _FakeTracker:
    """CPU tracker double that preserves prompt text and emits deterministic binary masks."""

    def __init__(self) -> None:
        """Initialize observations and toggles for recovery-path tests."""
        self.created: list[_FakeTrackerState] = []
        self.prompts: list[tuple[int, VideoTrackerPrompt]] = []
        self.advances: list[tuple[int, int, str]] = []
        self.batches: list[tuple[int, ...]] = []
        self.removed: list[int] = []
        self.reset_count = 0
        self.close_count = 0
        self.raise_oom_on_prompt = False

    def create_session(self, probe: VideoProbe) -> _FakeTrackerState:
        """Allocate a small state token after checking source metadata is available."""
        assert probe.frame_count > 0
        state = _FakeTrackerState(identifier=len(self.created) + 1)
        self.created.append(state)
        return state

    def prompt_frame(
        self,
        state: _FakeTrackerState,
        frame: VideoFrame,
        prompt: VideoTrackerPrompt,
    ) -> VideoTrackedObject:
        """Record the native boundary and produce a one-pixel foreground mask."""
        if self.raise_oom_on_prompt:
            raise RuntimeError("CUDA out of memory")
        state.objects.add(prompt.object_id)
        self.prompts.append((frame.index, prompt))
        return _tracked_object(prompt.object_id, frame)

    def advance_objects(
        self,
        state: _FakeTrackerState,
        frame: VideoFrame,
        object_ids: tuple[int, ...],
        *,
        direction: str,
    ) -> tuple[VideoTrackedObject, ...]:
        """Record one directional step and emit deterministic masks in slot order."""
        self.batches.append(object_ids)
        for object_id in object_ids:
            assert object_id in state.objects
            self.advances.append((frame.index, object_id, direction))
        return tuple(_tracked_object(object_id, frame) for object_id in object_ids)

    def remove_object(self, state: _FakeTrackerState, object_id: int) -> None:
        """Drop one fake tracker object."""
        state.objects.remove(object_id)
        self.removed.append(object_id)

    def reset(self, state: _FakeTrackerState) -> None:
        """Clear all fake object state."""
        self.reset_count += 1
        state.objects.clear()

    def close(self, state: _FakeTrackerState) -> None:
        """Mark the opaque state closed exactly once."""
        if not state.closed:
            state.closed = True
            self.close_count += 1


class _GateExecutor:
    """Hold one GPU job so a second request visibly waits in the queue.

    The test that uses this double verifies the service invariant that a
    waiting request never owns its session lock. That invariant is what keeps
    OOM cleanup (executor -> close all session locks) from deadlocking with a
    queued operation in another session.
    """

    def __init__(self) -> None:
        """Create one manually releasable serialized execution gate."""
        self._execution_lock = threading.Lock()
        self._call_lock = threading.Lock()
        self._call_count = 0
        self.first_running = threading.Event()
        self.second_waiting = threading.Event()
        self.release_first = threading.Event()

    def run(self, operation: Callable[[], object]) -> object:
        """Block the first job while the second waits on the same executor lock."""
        with self._call_lock:
            self._call_count += 1
            call_number = self._call_count
        if call_number == 2:
            self.second_waiting.set()
        with self._execution_lock:
            if call_number == 1:
                self.first_running.set()
                if not self.release_first.wait(timeout=2):
                    raise RuntimeError("test executor was not released")
            return operation()


@dataclass(slots=True)
class _Clock:
    """Mutable monotonic clock for deterministic TTL cleanup tests."""

    value: float = 0.0

    def __call__(self) -> float:
        """Return the current test-controlled monotonic timestamp."""
        return self.value


def _frames(count: int = 4) -> tuple[VideoFrame, ...]:
    """Create a compact RGB sequence whose source index is visible in its pixels."""
    return tuple(
        VideoFrame(
            index=index,
            timestamp_seconds=float(index) / 2.0,
            pixels=np.full((3, 4, 3), index, dtype=np.uint8),
        )
        for index in range(count)
    )


def _tracked_object(object_id: int, frame: VideoFrame) -> VideoTrackedObject:
    """Build a source-size binary result that is valid for COCO RLE serialization."""
    height, width, _ = frame.pixels.shape
    mask = np.zeros((height, width), dtype=np.bool_)
    mask[frame.index % height, object_id % width] = True
    return VideoTrackedObject(
        object_id=object_id,
        score=0.9,
        box_xyxy=(0.0, 0.0, float(width), float(height)),
        mask=mask,
    )


def _service(
    *,
    frame_count: int = 4,
    max_video_objects_per_session: int = 16,
    metrics: MetricsRegistry | None = None,
    recovery_cleanup: Callable[[], None] | None = None,
    clock: Callable[[], float] | None = None,
    warm_up_operation: Callable[[], None] | None = None,
) -> tuple[VideoApplicationService, _FakeTracker, _FakeDecoder]:
    """Build a ready CPU-only service with a real recovery policy and fake model boundary."""
    tracker = _FakeTracker()
    decoder = _FakeDecoder(_frames(frame_count))
    state = RuntimeState()
    state.mark_ready()
    controller = GpuRecoveryController(state, cuda=_FakeCuda(), probe=lambda: None)
    service = VideoApplicationService(
        tracker,
        decoder,
        RuntimeConfig(
            max_queue_depth=1,
            session_ttl_seconds=5,
            max_video_sessions=2,
            max_video_objects_per_session=max_video_objects_per_session,
            max_upload_bytes=1_000,
            max_video_frames=8,
        ),
        controller,
        metrics=metrics,
        recovery_cleanup=recovery_cleanup,
        session_clock=(clock if clock is not None else _Clock()),
        warm_up_operation=warm_up_operation,
    )
    return service, tracker, decoder


def _new_object_prompt(frame_index: int, *, text: str = "target") -> VideoPromptInput:
    """Build one valid text-plus-geometry-free prompt for a fresh numeric object."""
    return VideoPromptInput(frame_index=frame_index, text=text)


def test_prompt_uses_sequential_frame_lookup_and_numeric_object_ids() -> None:
    """Prompting preserves text/geometry, serializes RLE, and allocates simple positive IDs."""
    service, tracker, decoder = _service()
    session = service.create_session(b"video", "input.mp4")

    result = service.add_prompt(
        session.session_id,
        VideoPromptInput(
            frame_index=2,
            text="red cup",
            positive_boxes_xyxy=((0.0, 0.0, 4.0, 3.0),),
            points_xy_label=((1.0, 1.0, 1),),
        ),
    )

    assert session.session_id > 0
    assert result.object.object_id == 1
    assert result.frame_index == 2
    assert decode_binary_mask(result.object.mask).shape == (3, 4)
    assert decoder.opened[0].iterator_count == 1
    prompted_frame, prompt = tracker.prompts[-1]
    assert prompted_frame == 2
    assert prompt.text == "red cup"
    assert prompt.positive_boxes_xyxy == ((0.0, 0.0, 4.0, 3.0),)
    assert prompt.points_xy_label == ((1.0, 1.0, 1),)

    refined = service.add_prompt(
        session.session_id,
        VideoPromptInput(frame_index=2, object_id=1, text="red cup"),
    )
    assert refined.object.object_id == 1
    assert service.get_session(session.session_id).has_active_propagation is False


def test_bidirectional_propagation_uses_disk_backed_reverse_order_and_releases_slot() -> None:
    """Both direction emits anchor once, then reverse prefix and forward suffix in order."""
    service, tracker, _ = _service()
    session = service.create_session(b"video", "input.mp4")
    service.add_prompt(session.session_id, _new_object_prompt(1))

    stream = service.propagate(
        session.session_id,
        request=VideoPropagationInput(direction="both"),
    )
    assert service.get_session(session.session_id).has_active_propagation is True
    events = list(stream)

    assert [event.frame_index for event in events] == [1, 0, 2, 3]
    assert tracker.advances == [
        (1, 1, "backward"),
        (0, 1, "backward"),
        (2, 1, "forward"),
        (3, 1, "forward"),
    ]
    assert service.get_session(session.session_id).has_active_propagation is False


def test_multi_object_batch_preserves_selected_order_per_frame() -> None:
    """The service must pass all IDs to the tracker together, including reverse playback."""
    service, tracker, _ = _service()
    session = service.create_session(b"video", "input.mp4")
    for _ in range(3):
        service.add_prompt(session.session_id, _new_object_prompt(1))
    events = list(
        service.propagate(
            session.session_id, VideoPropagationInput(direction="both", object_ids=(3, 1))
        )
    )
    assert tracker.batches == [(3, 1)] * 4
    assert all([obj.object_id for obj in event.objects] == [3, 1] for event in events)


def test_propagation_rejects_divergent_or_non_anchor_start_frames() -> None:
    """The service refuses temporal jumps that native tracker memory cannot safely infer."""
    service, _, _ = _service()
    session = service.create_session(b"video", "input.mp4")
    first = service.add_prompt(session.session_id, _new_object_prompt(0))
    second = service.add_prompt(session.session_id, _new_object_prompt(1))

    with pytest.raises(Sam3ApiError) as divergent:
        service.propagate(
            session.session_id,
            VideoPropagationInput(
                direction="forward",
                object_ids=(first.object.object_id, second.object.object_id),
            ),
        )
    assert divergent.value.code is ErrorCode.INVALID_REQUEST

    with pytest.raises(Sam3ApiError) as jumped:
        service.propagate(
            session.session_id,
            VideoPropagationInput(
                direction="forward",
                object_ids=(first.object.object_id,),
                start_frame_index=2,
            ),
        )
    assert jumped.value.code is ErrorCode.INVALID_REQUEST


def test_video_session_rejects_new_objects_above_its_persistent_tracker_quota() -> None:
    """Per-session object allocation is bounded before the native tracker receives a prompt."""
    service, tracker, _ = _service(max_video_objects_per_session=1)
    session = service.create_session(b"video", "input.mp4")
    first = service.add_prompt(session.session_id, _new_object_prompt(0))

    with pytest.raises(Sam3ApiError) as rejected:
        service.add_prompt(session.session_id, _new_object_prompt(0, text="second"))

    assert rejected.value.code is ErrorCode.REQUEST_REJECTED
    assert len(tracker.prompts) == 1
    # Refining an already allocated object remains valid and does not consume
    # the quota a second time.
    refined = service.add_prompt(
        session.session_id,
        VideoPromptInput(frame_index=0, object_id=first.object.object_id, text="target"),
    )
    assert refined.object.object_id == first.object.object_id


def test_cancellation_stops_active_stream_and_allows_later_reset() -> None:
    """Cancellation signals sequential decoding and releases the single propagation reservation."""
    service, tracker, _ = _service()
    session = service.create_session(b"video", "input.mp4")
    service.add_prompt(session.session_id, _new_object_prompt(0))
    stream = service.propagate(session.session_id, VideoPropagationInput(direction="forward"))

    assert next(stream).frame_index == 0
    with pytest.raises(Sam3ApiError) as conflict:
        service.reset_session(session.session_id)
    assert conflict.value.code is ErrorCode.SESSION_CONFLICT
    service.cancel_propagation(session.session_id)
    assert list(stream) == []
    service.reset_session(session.session_id)
    assert tracker.reset_count == 1


def test_ttl_delete_and_close_release_prepared_video_and_tracker_state() -> None:
    """Explicit delete and TTL cleanup dispose both tracker state and staged source resources."""
    clock = _Clock()
    service, tracker, decoder = _service(clock=clock)
    first = service.create_session(b"video", "input.mp4")
    service.delete_session(first.session_id)
    assert decoder.opened[0].closed is True
    assert tracker.created[0].closed is True

    service.create_session(b"video", "input.mp4")
    clock.value = 6.0
    assert service.reap_expired() == 1
    assert decoder.opened[1].closed is True
    assert tracker.created[1].closed is True
    assert service.active_session_count == 0


def test_recoverable_oom_closes_all_video_state_and_sibling_cleanup() -> None:
    """A tracker OOM releases all staged/session state before the recovery probe completes."""
    metrics = MetricsRegistry()
    sibling_cleanup: list[str] = []
    service, tracker, decoder = _service(
        metrics=metrics,
        recovery_cleanup=lambda: sibling_cleanup.append("image"),
    )
    session = service.create_session(b"video", "input.mp4")
    tracker.raise_oom_on_prompt = True

    with pytest.raises(Sam3ApiError) as recovered:
        service.add_prompt(session.session_id, _new_object_prompt(0))

    assert recovered.value.code is ErrorCode.GPU_RECOVERING
    assert service.active_session_count == 0
    assert decoder.opened[0].closed is True
    assert tracker.created[0].closed is True
    assert sibling_cleanup == ["image"]
    rendered = metrics.render_prometheus().decode()
    assert 'sam3_api_sessions_active{domain="video"} 0' in rendered
    assert "sam3_api_cuda_ooms_total 1" in rendered


def test_queued_prompt_releases_its_session_lock_before_waiting_for_gpu() -> None:
    """A queued session cannot block OOM cleanup's executor-to-session teardown order."""
    service, _, _ = _service()
    first = service.create_session(b"video", "first.mp4")
    second = service.create_session(b"video", "second.mp4")
    executor = _GateExecutor()
    service._executor = executor
    holder_errors: list[BaseException] = []
    prompt_errors: list[BaseException] = []

    def hold_gpu() -> None:
        """Occupy the executor until the second request reaches its queue wait."""
        try:
            service._run_gpu(lambda: None)
        except BaseException as error:  # pragma: no cover - assertion below checks this path.
            holder_errors.append(error)

    def queue_second_prompt() -> None:
        """Queue a prompt for another session behind the artificial GPU holder."""
        try:
            service.add_prompt(second.session_id, _new_object_prompt(0))
        except BaseException as error:  # pragma: no cover - assertion below checks this path.
            prompt_errors.append(error)

    holder = threading.Thread(target=hold_gpu, daemon=True)
    queued = threading.Thread(target=queue_second_prompt, daemon=True)
    holder.start()
    assert executor.first_running.wait(timeout=1)
    queued.start()
    assert executor.second_waiting.wait(timeout=1)

    second_record = service._sessions.get(second.session_id)
    acquired = second_record.value.lock.acquire(blocking=False)
    if acquired:
        second_record.value.lock.release()
    try:
        # This is the regression assertion. Pre-fix, ``add_prompt`` held this
        # lock while its `_run_gpu` call waited on the executor above.
        assert acquired is True
    finally:
        executor.release_first.set()
        holder.join(timeout=1)
        queued.join(timeout=1)

    assert holder.is_alive() is False
    assert queued.is_alive() is False
    assert holder_errors == []
    assert prompt_errors == []
    assert first.session_id != second.session_id


def test_propagation_preflights_recovery_state_before_committing_ndjson_stream() -> None:
    """A known draining worker returns the ordinary retryable error before stream creation."""
    service, _, _ = _service()
    session = service.create_session(b"video", "input.mp4")
    service.add_prompt(session.session_id, _new_object_prompt(0))
    service._gpu_recovery._runtime_state.begin_draining("test recovery")

    with pytest.raises(Sam3ApiError) as rejected:
        service.propagate(session.session_id, VideoPropagationInput(direction="forward"))

    assert rejected.value.code is ErrorCode.GPU_RECOVERING
    assert service.get_session(session.session_id).has_active_propagation is False


def test_adapter_returns_existing_video_api_contract_models_and_warmup_is_optional() -> None:
    """The thin adapter maps neutral results to current route models without FastAPI work."""
    warmed: list[bool] = []
    service, _, _ = _service(warm_up_operation=lambda: warmed.append(True))
    service.warm_up()
    adapter = VideoApiAdapter(service)
    session = adapter.create_session(b"video", "input.mp4")
    prompt = adapter.add_prompt(
        session.session_id,
        VideoPromptRequest(frame_index=0, text="person"),
    )
    events = list(
        adapter.propagate(
            session.session_id,
            VideoPropagationRequest(direction="forward"),
        )
    )

    assert warmed == [True]
    assert prompt.object.object_id == 1
    assert events[0].objects[0].mask.size == (3, 4)


@pytest.mark.parametrize("delete_session", [False, True])
def test_interrupted_background_video_never_publishes_partial_success(delete_session):
    """Stop via the ordinary session API after the first encoded frame is retained."""
    import asyncio

    import httpx2

    from sam3_api.main import create_app

    async def run():
        service, _, _ = _service()
        sid = service.create_session(b"video", "input.mp4").session_id
        service.add_prompt(sid, _new_object_prompt(0))
        entered, release = threading.Event(), threading.Event()

        class PausedAdapter(VideoApiAdapter):
            def propagate(self, session_id, request):
                events = super().propagate(session_id, request)

                def paused():
                    yield next(events)
                    entered.set()
                    assert release.wait(3)
                    yield from events

                return paused()

        state = RuntimeState()
        state.mark_ready()
        app = create_app(runtime_state=state, video_service=PausedAdapter(service))
        async with (
            app.router.lifespan_context(app),
            httpx2.AsyncClient(
                base_url="http://test", transport=httpx2.ASGITransport(app=app)
            ) as client,
        ):
            session = f"/v1/videos/sessions/{sid}"
            submission = await client.post(
                f"/v1/async/videos/sessions/{sid}/propagations", json={"direction": "forward"}
            )
            job = submission.headers["location"]
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                assert (await client.get(job)).json()["completed"] == 1
                target = session if delete_session else session + "/propagations"
                assert (await client.delete(target)).status_code == 204
            finally:
                release.set()
            async with asyncio.timeout(2):
                while (await client.get(job)).json()["status"] == "running":
                    await asyncio.sleep(0.005)
            assert (await client.get(job)).json()["status"] == "cancelled"
            assert (await client.get(job + "/result")).status_code == 409

    asyncio.run(run())
