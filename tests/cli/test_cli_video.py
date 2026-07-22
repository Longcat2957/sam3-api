"""GPU-free tests for local video CLI session ownership and NDJSON output."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from sam3_api import cli
from sam3_api.api.contracts import (
    CocoCompressedRleResponse,
    VideoObjectSegmentationResponse,
    VideoPromptRequest,
    VideoPromptResponse,
    VideoPropagationFrameEvent,
    VideoPropagationRequest,
    VideoSessionResponse,
)
from sam3_api.cli import EXIT_INFERENCE, EXIT_OK, EXIT_USAGE, main
from sam3_api.errors import ErrorCode, Sam3ApiError
from sam3_api.runtime.config import RuntimeConfig, ServiceMode


class FakeVideoAdapter:
    """Capture the direct video adapter calls without loading a decoder or tracker."""

    def __init__(self, *, prompt_error: Exception | None = None) -> None:
        """Create deterministic video contract values and optionally fail prompt submission."""
        self.prompt_error = prompt_error
        self.create_calls: list[tuple[bytes, str | None]] = []
        self.prompt_calls: list[tuple[int, VideoPromptRequest]] = []
        self.propagation_calls: list[tuple[int, VideoPropagationRequest]] = []
        self.deleted_sessions: list[int] = []
        self.stream_closed = False

    def create_session(self, video_bytes: bytes, filename: str | None) -> VideoSessionResponse:
        """Record local source bytes and return one numeric fake session."""
        self.create_calls.append((video_bytes, filename))
        return VideoSessionResponse(
            session_id=901,
            original_width=8,
            original_height=6,
            frame_count=5,
            frames_per_second=24.0,
            duration_seconds=5 / 24,
            created_at=datetime(2026, 7, 22, tzinfo=UTC),
            expires_at=datetime(2026, 7, 22, 0, 15, tzinfo=UTC),
        )

    def add_prompt(self, session_id: int, request: VideoPromptRequest) -> VideoPromptResponse:
        """Record the public prompt, optionally raise, or return a first-frame object."""
        self.prompt_calls.append((session_id, request))
        if self.prompt_error is not None:
            raise self.prompt_error
        return VideoPromptResponse(frame_index=request.frame_index, object=_object_result(1))

    def propagate(
        self,
        session_id: int,
        request: VideoPropagationRequest,
    ) -> Iterator[VideoPropagationFrameEvent]:
        """Return an observable generator so CLI stream teardown can be asserted."""
        self.propagation_calls.append((session_id, request))
        return self._events()

    def _events(self) -> Iterator[VideoPropagationFrameEvent]:
        """Yield two deterministic frame events and observe generator finalization."""
        try:
            yield VideoPropagationFrameEvent(frame_index=3, objects=(_object_result(1),))
            yield VideoPropagationFrameEvent(frame_index=4, objects=(_object_result(1),))
        finally:
            self.stream_closed = True

    def delete_session(self, session_id: int) -> None:
        """Record eager session cleanup after stream completion or prompt failure."""
        self.deleted_sessions.append(session_id)


class FakeVideoLifecycle:
    """Minimal lifecycle fake that proves the CLI starts and closes one local worker."""

    def __init__(self, adapter: FakeVideoAdapter) -> None:
        """Expose exactly the adapter field used by the local video command."""
        self.video_api_adapter = adapter
        self.started = False
        self.closed = False

    def start(self) -> None:
        """Record model startup without touching CUDA."""
        self.started = True

    def close(self) -> None:
        """Record owned worker teardown."""
        self.closed = True


def _object_result(object_id: int) -> VideoObjectSegmentationResponse:
    """Build one compact, valid object result used in NDJSON assertions."""
    return VideoObjectSegmentationResponse(
        object_id=object_id,
        score=0.75,
        box_xyxy=(1, 2, 5, 6),
        mask=CocoCompressedRleResponse(size=(2, 2), counts="4"),
    )


def _install_fake_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    adapter: FakeVideoAdapter,
) -> tuple[FakeVideoLifecycle, list[RuntimeConfig]]:
    """Patch only startup/CUDA boundaries while executing real argument and stream logic."""
    lifecycle = FakeVideoLifecycle(adapter)
    configurations: list[RuntimeConfig] = []

    def create(config: RuntimeConfig) -> FakeVideoLifecycle:
        """Capture the forced video config supplied to the native lifecycle factory."""
        configurations.append(config)
        return lifecycle

    monkeypatch.setattr(cli, "_cuda_diagnostics", lambda: {"available": True})
    monkeypatch.setattr(cli, "_create_native_lifecycle", create)
    return lifecycle, configurations


def test_video_track_uses_video_lifecycle_and_streams_only_ndjson_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One local command creates, prompts, propagates, deletes, and closes in order."""
    source = tmp_path / "drive.mp4"
    source.write_bytes(b"fake-local-video")
    adapter = FakeVideoAdapter()
    lifecycle, configurations = _install_fake_lifecycle(monkeypatch, adapter)

    exit_code = main(
        [
            "video",
            "track",
            str(source),
            "--frame",
            "3",
            "--text",
            "car",
            "--positive-box",
            "1,2,7,5",
            "--negative-box",
            "0,0,1,1",
            "--foreground-point",
            "3,2",
            "--background-point",
            "0,0",
            "--direction",
            "both",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == EXIT_OK
    assert captured.err == ""
    assert [json.loads(line)["frame_index"] for line in captured.out.splitlines()] == [3, 4]
    assert configurations[0].service_mode is ServiceMode.VIDEO
    assert lifecycle.started is True
    assert lifecycle.closed is True
    assert adapter.create_calls == [(b"fake-local-video", "drive.mp4")]
    assert adapter.deleted_sessions == [901]
    assert adapter.stream_closed is True
    assert len(adapter.prompt_calls) == 1
    session_id, prompt = adapter.prompt_calls[0]
    assert session_id == 901
    assert prompt.frame_index == 3
    assert prompt.text == "car"
    assert prompt.positive_boxes[0].xyxy == (1.0, 2.0, 7.0, 5.0)
    assert prompt.negative_boxes[0].xyxy == (0.0, 0.0, 1.0, 1.0)
    assert tuple((point.x, point.y, point.label) for point in prompt.points) == (
        (3.0, 2.0, 1),
        (0.0, 0.0, 0),
    )
    assert adapter.propagation_calls == [(901, VideoPropagationRequest(direction="both"))]


def test_video_track_deletes_created_session_when_prompt_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A failed prompt still releases the numeric session before lifecycle shutdown."""
    source = tmp_path / "drive.mp4"
    source.write_bytes(b"fake-local-video")
    adapter = FakeVideoAdapter(
        prompt_error=Sam3ApiError(
            code=ErrorCode.INVALID_REQUEST,
            message="frame does not exist",
        )
    )
    lifecycle, _ = _install_fake_lifecycle(monkeypatch, adapter)

    exit_code = main(
        [
            "video",
            "track",
            str(source),
            "--frame",
            "3",
            "--text",
            "car",
            "--direction",
            "forward",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == EXIT_INFERENCE
    assert captured.out == ""
    assert "invalid_request: frame does not exist" in captured.err
    assert adapter.deleted_sessions == [901]
    assert lifecycle.started is True
    assert lifecycle.closed is True


def test_video_track_rejects_empty_prompt_without_starting_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Prompt validation remains local and never allocates a decoder/tracker session."""
    source = tmp_path / "drive.mp4"
    source.write_bytes(b"fake-local-video")
    adapter = FakeVideoAdapter()
    lifecycle, configurations = _install_fake_lifecycle(monkeypatch, adapter)

    exit_code = main(
        [
            "video",
            "track",
            str(source),
            "--frame",
            "3",
            "--direction",
            "forward",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == EXIT_USAGE
    assert captured.out == ""
    assert "invalid video request" in captured.err
    assert configurations == []
    assert lifecycle.started is False
    assert lifecycle.closed is False
