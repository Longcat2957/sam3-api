"""Unit tests for bounded FFmpeg/FFprobe video media decoding."""

from __future__ import annotations

import io
import json
import stat
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

import sam3_api.media.video as video_module
from sam3_api.media.video import (
    VideoDecodeCancelled,
    VideoDecodeError,
    VideoDecoder,
    VideoLimits,
    VideoResourceLimitError,
    VideoToolUnavailableError,
)


@dataclass(slots=True)
class _CompletedProcess:
    """Minimal ``subprocess.run`` result used by deterministic FFprobe tests."""

    returncode: int
    stdout: str
    stderr: str = ""


class _FakeProcess:
    """Small binary-pipe process double used by raw RGB24 iterator tests."""

    def __init__(self, payload: bytes, *, returncode: int = 0) -> None:
        """Expose a finite frame pipe and configurable terminal FFmpeg status."""
        self.stdout = io.BytesIO(payload)
        self._configured_returncode = returncode
        self._returncode: int | None = None
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        """Return a terminal status only after waiting/termination occurs."""
        return self._returncode

    def wait(self, timeout: float | None = None) -> int:
        """Complete immediately like a finished short FFmpeg decode process."""
        del timeout
        if self._returncode is None:
            self._returncode = self._configured_returncode
        return self._returncode

    def terminate(self) -> None:
        """Record graceful cancellation of a still-running process."""
        self.terminated = True
        self._returncode = -15

    def kill(self) -> None:
        """Record forced cancellation fallback."""
        self.killed = True
        self._returncode = -9


def _probe_document(
    *,
    width: int = 2,
    height: int = 1,
    frames_per_second: str = "2/1",
    duration: str = "1.0",
    frame_count: str = "2",
    include_read_count: bool = True,
) -> dict[str, object]:
    """Build a narrow representative FFprobe JSON response."""
    stream: dict[str, object] = {
        "codec_type": "video",
        "width": width,
        "height": height,
        "avg_frame_rate": frames_per_second,
        "r_frame_rate": frames_per_second,
        "duration": duration,
        "nb_frames": frame_count,
    }
    if include_read_count:
        stream["nb_read_frames"] = frame_count
    return {"streams": [stream], "format": {"duration": duration}}


def _install_probe(monkeypatch: pytest.MonkeyPatch, document: dict[str, object]) -> list[list[str]]:
    """Patch FFprobe subprocess execution and return captured command arguments."""
    commands: list[list[str]] = []

    def fake_run(command: list[str], **_: object) -> _CompletedProcess:
        """Return a successful JSON response without invoking a system binary."""
        commands.append(command)
        return _CompletedProcess(returncode=0, stdout=json.dumps(document))

    monkeypatch.setattr(video_module.subprocess, "run", fake_run)
    return commands


def _small_limits(**overrides: object) -> VideoLimits:
    """Return compact limits suitable for frame-iterator and limit tests."""
    values: dict[str, object] = {
        "max_upload_bytes": 1_024,
        "max_duration_seconds": 10.0,
        "max_frame_count": 8,
        "max_width": 16,
        "max_height": 16,
        "max_pixels_per_frame": 256,
        "max_fps": 30.0,
        "max_decoded_bytes": 1_024,
        "allowed_extensions": frozenset({".mp4", ".webm"}),
    }
    values.update(overrides)
    return VideoLimits(**values)  # type: ignore[arg-type]


def test_open_bytes_probes_staged_file_and_removes_private_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Untrusted filename text never becomes a path inside private upload staging."""
    commands = _install_probe(monkeypatch, _probe_document())
    decoder = VideoDecoder(limits=_small_limits(), temporary_root=tmp_path)

    prepared = decoder.open_bytes(b"not decoded by fake ffprobe", "../../untrusted.MP4")
    staging_directory = prepared.source_path.parent

    assert prepared.probe.duration_seconds == 1.0
    assert prepared.probe.frame_count == 2
    assert prepared.probe.width == 2
    assert prepared.probe.height == 1
    assert prepared.probe.frames_per_second == 2.0
    assert prepared.source_path.name == "source.mp4"
    assert stat.S_IMODE(prepared.source_path.stat().st_mode) == 0o600
    assert commands[0][0] == "ffprobe"
    assert "-count_frames" in commands[0]
    assert commands[0][-1] == str(prepared.source_path)

    prepared.close()

    assert not staging_directory.exists()


def test_open_file_copies_source_into_private_staging(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Path-based callers cannot race a mutable upload file after admission starts."""
    _install_probe(monkeypatch, _probe_document())
    source_path = tmp_path / "incoming.mp4"
    source_payload = b"local source bytes"
    source_path.write_bytes(source_payload)
    decoder = VideoDecoder(limits=_small_limits(), temporary_root=tmp_path)

    with decoder.open_file(source_path) as prepared:
        staged_path = prepared.source_path
        assert staged_path != source_path
        assert staged_path.read_bytes() == source_payload
        assert source_path.read_bytes() == source_payload
        assert stat.S_IMODE(staged_path.stat().st_mode) == 0o600

    assert source_path.exists()
    assert not staged_path.exists()


def test_extension_and_upload_size_fail_before_ffprobe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cheap filename/byte checks prevent tool execution for invalid uploads."""
    commands = _install_probe(monkeypatch, _probe_document())
    decoder = VideoDecoder(limits=_small_limits(max_upload_bytes=3))

    with pytest.raises(VideoDecodeError, match="unsupported video extension"):
        decoder.open_bytes(b"ok", "clip.exe")
    with pytest.raises(VideoResourceLimitError, match="upload has 4 bytes"):
        decoder.open_bytes(b"four", "clip.mp4")

    assert commands == []


def test_probe_estimates_count_only_when_container_has_no_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Duration × FPS is an explicitly marked fallback when FFprobe counts are absent."""
    document = _probe_document(
        frames_per_second="30000/1001",
        duration="0.1",
        frame_count="N/A",
        include_read_count=False,
    )
    _install_probe(monkeypatch, document)
    decoder = VideoDecoder(limits=_small_limits(max_frame_count=10))

    with decoder.open_bytes(b"video", "clip.webm") as prepared:
        assert prepared.probe.frame_count_is_estimate
        assert prepared.probe.frame_count == 3
        assert prepared.probe.frames_per_second == pytest.approx(29.97002997)


def test_probe_resource_limits_reject_before_ffmpeg_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Duration/frame limits close private staging after FFprobe admission rejection."""
    _install_probe(monkeypatch, _probe_document(duration="11.0", frame_count="22"))
    decoder = VideoDecoder(limits=_small_limits(max_duration_seconds=10.0))

    with pytest.raises(VideoResourceLimitError, match="duration exceeds limit"):
        decoder.open_bytes(b"video", "clip.mp4")


def test_iter_frames_yields_ordered_rgb24_arrays_from_ffmpeg_pipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Frame iteration decodes one independently-owned RGB array at a time."""
    _install_probe(monkeypatch, _probe_document())
    raw_frames = bytes(range(6)) + bytes(range(6, 12))
    process = _FakeProcess(raw_frames)
    commands: list[list[str]] = []

    def fake_popen(command: list[str], **_: object) -> _FakeProcess:
        """Return deterministic two-frame RGB24 output without a real FFmpeg process."""
        commands.append(command)
        return process

    monkeypatch.setattr(video_module.subprocess, "Popen", fake_popen)
    decoder = VideoDecoder(limits=_small_limits())

    with decoder.open_bytes(b"video", "clip.mp4") as prepared:
        frames = list(prepared.iter_frames())

    assert [frame.index for frame in frames] == [0, 1]
    assert [frame.timestamp_seconds for frame in frames] == [0.0, 0.5]
    assert [frame.pixels.shape for frame in frames] == [(1, 2, 3), (1, 2, 3)]
    np.testing.assert_array_equal(frames[0].pixels, np.array([[[0, 1, 2], [3, 4, 5]]]))
    np.testing.assert_array_equal(frames[1].pixels, np.array([[[6, 7, 8], [9, 10, 11]]]))
    assert commands[0][0] == "ffmpeg"
    assert commands[0][commands[0].index("-fps_mode") + 1] == "passthrough"
    assert commands[0][commands[0].index("-pix_fmt") :][0:2] == ["-pix_fmt", "rgb24"]
    assert commands[0][commands[0].index("-f") :][0:2] == ["-f", "rawvideo"]
    assert process.poll() == 0


def test_iterator_rejects_actual_count_beyond_probe_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The raw stream is rechecked when a container's declared count is wrong."""
    _install_probe(monkeypatch, _probe_document(frame_count="2"))
    process = _FakeProcess(bytes(range(18)))
    monkeypatch.setattr(video_module.subprocess, "Popen", lambda *_args, **_kwargs: process)
    decoder = VideoDecoder(limits=_small_limits(max_frame_count=2))

    with (
        decoder.open_bytes(b"video", "clip.mp4") as prepared,
        pytest.raises(VideoResourceLimitError, match="decoded frame count exceeds"),
    ):
        list(prepared.iter_frames())

    assert process.terminated


def test_cancellation_stops_before_ffprobe_or_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cancelled request does not invoke external media tools unnecessarily."""
    commands = _install_probe(monkeypatch, _probe_document())
    decoder = VideoDecoder(limits=_small_limits())

    with pytest.raises(VideoDecodeCancelled):
        decoder.open_bytes(b"video", "clip.mp4", is_cancelled=lambda: True)

    assert commands == []


def test_iterator_cancellation_terminates_active_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    """An iterator cancellation cleans up its child process and staging resources."""
    _install_probe(monkeypatch, _probe_document())
    process = _FakeProcess(bytes(range(6)))
    monkeypatch.setattr(video_module.subprocess, "Popen", lambda *_args, **_kwargs: process)
    decoder = VideoDecoder(limits=_small_limits())
    callback_calls = 0

    def cancel_after_first_frame() -> bool:
        """Allow initial setup/frame read, then cancel before the next frame read."""
        nonlocal callback_calls
        callback_calls += 1
        return callback_calls >= 3

    with decoder.open_bytes(b"video", "clip.mp4") as prepared, pytest.raises(VideoDecodeCancelled):
        list(prepared.iter_frames(is_cancelled=cancel_after_first_frame))

    assert process.terminated


def test_missing_ffmpeg_or_ffprobe_has_an_actionable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Docker image missing either CLI fails safely before inference can begin."""
    decoder = VideoDecoder(limits=_small_limits())

    def missing_probe(*_args: object, **_kwargs: object) -> None:
        """Simulate a runtime without FFprobe."""
        raise FileNotFoundError

    monkeypatch.setattr(video_module.subprocess, "run", missing_probe)
    with pytest.raises(VideoToolUnavailableError, match="ffprobe"):
        decoder.open_bytes(b"video", "clip.mp4")

    _install_probe(monkeypatch, _probe_document())

    def missing_ffmpeg(*_args: object, **_kwargs: object) -> None:
        """Simulate a runtime without FFmpeg."""
        raise FileNotFoundError

    monkeypatch.setattr(video_module.subprocess, "Popen", missing_ffmpeg)
    with (
        decoder.open_bytes(b"video", "clip.mp4") as prepared,
        pytest.raises(VideoToolUnavailableError, match="ffmpeg"),
    ):
        list(prepared.iter_frames())


def test_invalid_limit_configuration_is_rejected() -> None:
    """Nonsensical policies fail at construction rather than at user request time."""
    with pytest.raises(ValueError, match="max_frame_count"):
        VideoLimits(max_frame_count=0)
    with pytest.raises(ValueError, match="allowed_extensions"):
        VideoLimits(allowed_extensions=frozenset({"mp4"}))
