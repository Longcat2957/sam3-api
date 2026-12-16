"""Bounded, local video decoding through the ``ffprobe`` and ``ffmpeg`` CLIs.

This module deliberately has no OpenCV, PyAV, or model dependency.  Uploads
are copied into a private temporary directory, inspected with ``ffprobe``, and
decoded as a sequential RGB24 stream from ``ffmpeg``.  That keeps untrusted
container formats out of Python extension modules and avoids materializing all
decoded frames in memory or on disk at once.
"""

from __future__ import annotations

import io
import json
import math
import os
import select
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO, Self, cast

import numpy as np

CancelCallback = Callable[[], bool]
"""Callback queried during staging, probing, and sequential frame decoding."""

_RGB_CHANNEL_COUNT = 3
_COPY_CHUNK_BYTES = 1024 * 1024
_READ_CHUNK_BYTES = 256 * 1024


def _require_positive_int(value: int, name: str) -> None:
    """Validate an integer policy field without allowing ``bool`` as an integer."""
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _require_positive_float(value: float, name: str) -> None:
    """Validate a finite positive timeout/duration policy field."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite positive number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite positive number") from error
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{name} must be a finite positive number")


def _is_extension(value: str) -> bool:
    """Return whether an allowlist element is a lowercase-normalizable suffix."""
    return (
        isinstance(value, str)
        and value.startswith(".")
        and len(value) > 1
        and "/" not in value
        and "\\" not in value
        and "\x00" not in value
    )


class VideoDecodeError(ValueError):
    """Raised when an uploaded video cannot safely form a bounded frame stream."""


class VideoResourceLimitError(VideoDecodeError):
    """Raised when a probed or decoded video exceeds configured resource limits."""


class VideoDecodeCancelled(VideoDecodeError):
    """Raised when the caller asks the decoder to stop before completion."""


class VideoToolUnavailableError(VideoDecodeError):
    """Raised when the runtime image does not provide the required FFmpeg CLI."""


@dataclass(frozen=True, slots=True)
class VideoLimits:
    """Explicit admission limits enforced before and during frame decoding.

    The decoded-byte limit is a conservative estimate of the uncompressed
    RGB24 stream.  The iterator itself only holds one frame at a time, but the
    estimate bounds CPU time and downstream session-storage pressure before
    FFmpeg is started.
    """

    max_upload_bytes: int = 2 * 1024 * 1024 * 1024
    max_duration_seconds: float = 15 * 60
    max_frame_count: int = 18_000
    max_width: int = 4_096
    max_height: int = 4_096
    max_pixels_per_frame: int = 16_777_216
    max_fps: float = 120.0
    max_decoded_bytes: int = 2 * 1024 * 1024 * 1024
    allowed_extensions: frozenset[str] = frozenset(
        {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}
    )

    def __post_init__(self) -> None:
        """Reject unsafe or ambiguous limits before they govern an upload."""
        _require_positive_int(self.max_upload_bytes, "max_upload_bytes")
        _require_positive_float(self.max_duration_seconds, "max_duration_seconds")
        _require_positive_int(self.max_frame_count, "max_frame_count")
        _require_positive_int(self.max_width, "max_width")
        _require_positive_int(self.max_height, "max_height")
        _require_positive_int(self.max_pixels_per_frame, "max_pixels_per_frame")
        _require_positive_float(self.max_fps, "max_fps")
        _require_positive_int(self.max_decoded_bytes, "max_decoded_bytes")

        normalized_extensions = frozenset(
            extension.lower() for extension in self.allowed_extensions if _is_extension(extension)
        )
        if not normalized_extensions or len(normalized_extensions) != len(self.allowed_extensions):
            raise ValueError("allowed_extensions must contain non-empty dotted file extensions")
        object.__setattr__(self, "allowed_extensions", normalized_extensions)


DEFAULT_VIDEO_LIMITS = VideoLimits()
"""Conservative default admission policy for a single GPU-worker process."""


@dataclass(frozen=True, slots=True)
class VideoProbe:
    """FFprobe metadata needed to bound and decode one selected video stream.

    Attributes:
        duration_seconds: Positive stream duration in seconds.
        frame_count: Exact count when FFprobe reports one, otherwise an FPS-based
            upper estimate that is re-checked while decoding.
        width: Decoded RGB frame width in pixels.
        height: Decoded RGB frame height in pixels.
        frames_per_second: Nominal stream rate from FFprobe's average/fallback
            frame-rate fields.
        frame_count_is_estimate: Whether ``frame_count`` was derived from
            duration × FPS instead of container/read-frame metadata.
    """

    duration_seconds: float
    frame_count: int
    width: int
    height: int
    frames_per_second: float
    frame_count_is_estimate: bool

    @property
    def pixel_count(self) -> int:
        """Return the pixel count in one uncompressed RGB frame."""
        return self.width * self.height

    @property
    def rgb24_frame_bytes(self) -> int:
        """Return exact byte count expected from one FFmpeg RGB24 frame."""
        return self.pixel_count * _RGB_CHANNEL_COUNT


@dataclass(frozen=True, slots=True)
class VideoFrame:
    """One sequentially decoded RGB frame independent of model preprocessing."""

    index: int
    timestamp_seconds: float
    pixels: np.ndarray


@dataclass(slots=True)
class PreparedVideo:
    """Private staged input plus a reusable sequential RGB frame iterator.

    A prepared video owns its temporary directory.  Use it as a context manager
    so the copied upload disappears on every normal, failure, or cancellation
    path.  The source path is exposed only for diagnostics and FFmpeg commands;
    callers should consume :meth:`iter_frames` rather than read it directly.
    """

    probe: VideoProbe
    source_path: Path
    _decoder: VideoDecoder
    _temporary_directory: tempfile.TemporaryDirectory[str]
    _closed: bool = False
    _iterating: bool = False
    _active_process: subprocess.Popen[bytes] | None = field(default=None, repr=False)

    def __enter__(self) -> Self:
        """Return this still-open prepared video for a ``with`` block."""
        self._ensure_open()
        return self

    def __exit__(self, *_: object) -> None:
        """Terminate active decoding and remove the private staging directory."""
        self.close()

    def close(self) -> None:
        """Idempotently stop FFmpeg and remove staged input bytes from disk."""
        if self._closed:
            return
        self._closed = True
        if self._active_process is not None:
            self._decoder._terminate_process(self._active_process)
            self._active_process = None
        self._temporary_directory.cleanup()

    def iter_frames(self, *, is_cancelled: CancelCallback | None = None) -> Iterator[VideoFrame]:
        """Yield RGB24 frames in source order while enforcing cancellation/limits.

        Only one iterator may be active for a prepared video.  Breaking out of
        the iterator or closing the context terminates the FFmpeg subprocess.
        """
        self._ensure_open()
        if self._iterating:
            raise RuntimeError("only one frame iterator may be active per prepared video")
        self._iterating = True
        try:
            yield from self._decoder._iter_frames(self, is_cancelled=is_cancelled)
        finally:
            self._iterating = False

    def _ensure_open(self) -> None:
        """Prevent use-after-close from silently recreating temporary resources."""
        if self._closed:
            raise RuntimeError("prepared video is already closed")


class VideoDecoder:
    """Stage, probe, and sequentially decode a bounded local video upload.

    Args:
        limits: Admission limits checked against filename, bytes, FFprobe data,
            and actual streamed frame count.
        ffprobe_binary: Explicit FFprobe executable name/path in the runtime image.
        ffmpeg_binary: Explicit FFmpeg executable name/path in the runtime image.
        temporary_root: Optional existing scratch directory for securely-created
            per-upload staging directories.
        probe_timeout_seconds: Maximum wall-clock time for one FFprobe command.
        decode_timeout_seconds: Maximum wall-clock time for one frame iterator.
        poll_interval_seconds: Cancellation/timeout polling interval while an
            FFmpeg pipe has no data available.
    """

    def __init__(
        self,
        *,
        limits: VideoLimits = DEFAULT_VIDEO_LIMITS,
        ffprobe_binary: str = "ffprobe",
        ffmpeg_binary: str = "ffmpeg",
        temporary_root: Path | None = None,
        probe_timeout_seconds: float = 30.0,
        decode_timeout_seconds: float = 15 * 60,
        poll_interval_seconds: float = 0.1,
    ) -> None:
        """Configure a decoder without running FFmpeg or creating directories."""
        if not ffprobe_binary:
            raise ValueError("ffprobe_binary must not be empty")
        if not ffmpeg_binary:
            raise ValueError("ffmpeg_binary must not be empty")
        _require_positive_float(probe_timeout_seconds, "probe_timeout_seconds")
        _require_positive_float(decode_timeout_seconds, "decode_timeout_seconds")
        _require_positive_float(poll_interval_seconds, "poll_interval_seconds")
        self.limits = limits
        self.ffprobe_binary = ffprobe_binary
        self.ffmpeg_binary = ffmpeg_binary
        self.temporary_root = temporary_root
        self.probe_timeout_seconds = probe_timeout_seconds
        self.decode_timeout_seconds = decode_timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds

    def open_bytes(
        self,
        payload: bytes,
        filename: str,
        *,
        is_cancelled: CancelCallback | None = None,
    ) -> PreparedVideo:
        """Safely stage uploaded bytes, run FFprobe, and return an owned video.

        The caller must close the returned :class:`PreparedVideo` or use a
        context manager.  A filename is used only to enforce the extension
        allowlist; it never becomes part of a filesystem path.
        """
        if not isinstance(payload, bytes):
            raise TypeError("payload must be immutable bytes")
        extension = self._validate_filename(filename)
        if not payload:
            raise VideoDecodeError("uploaded video is empty")
        self._validate_upload_bytes(len(payload))
        _raise_if_cancelled(is_cancelled)

        temporary_directory = self._create_temporary_directory()
        try:
            staged_path = Path(temporary_directory.name) / f"source{extension}"
            with staged_path.open("xb") as staged_file:
                for offset in range(0, len(payload), _COPY_CHUNK_BYTES):
                    _raise_if_cancelled(is_cancelled)
                    staged_file.write(payload[offset : offset + _COPY_CHUNK_BYTES])
            os.chmod(staged_path, 0o600)
            _raise_if_cancelled(is_cancelled)
            probe = self._probe_staged_file(staged_path, is_cancelled=is_cancelled)
        except BaseException:
            temporary_directory.cleanup()
            raise
        return PreparedVideo(
            probe=probe,
            source_path=staged_path,
            _decoder=self,
            _temporary_directory=temporary_directory,
        )

    def open_file(
        self, source_path: Path, *, is_cancelled: CancelCallback | None = None
    ) -> PreparedVideo:
        """Copy an existing local file into private staging before probing it.

        The copy avoids time-of-check/time-of-use changes to a path owned by an
        HTTP upload layer or another process.  Its extension and actual copied
        size are both checked against :attr:`limits`.
        """
        extension = self._validate_filename(source_path.name)
        try:
            resolved_source = source_path.resolve(strict=True)
        except OSError as error:
            raise VideoDecodeError(f"video source file does not exist: {source_path}") from error
        if not resolved_source.is_file():
            raise VideoDecodeError(f"video source is not a regular file: {source_path}")
        try:
            source_size = resolved_source.stat().st_size
        except OSError as error:
            raise VideoDecodeError(f"cannot inspect video source file: {source_path}") from error
        if source_size <= 0:
            raise VideoDecodeError("video source file is empty")
        self._validate_upload_bytes(source_size)
        _raise_if_cancelled(is_cancelled)

        temporary_directory = self._create_temporary_directory()
        try:
            staged_path = Path(temporary_directory.name) / f"source{extension}"
            self._copy_file_to_staging(
                resolved_source,
                staged_path,
                is_cancelled=is_cancelled,
            )
            probe = self._probe_staged_file(staged_path, is_cancelled=is_cancelled)
        except BaseException:
            temporary_directory.cleanup()
            raise
        return PreparedVideo(
            probe=probe,
            source_path=staged_path,
            _decoder=self,
            _temporary_directory=temporary_directory,
        )

    def _validate_filename(self, filename: str) -> str:
        """Return an allowlisted lowercase extension without trusting a path name."""
        if not isinstance(filename, str) or not filename:
            raise VideoDecodeError("video filename is required for extension validation")
        extension = Path(filename).suffix.lower()
        if extension not in self.limits.allowed_extensions:
            supported = ", ".join(sorted(self.limits.allowed_extensions))
            raise VideoDecodeError(
                f"unsupported video extension {extension or '<none>'}; allowed: {supported}"
            )
        return extension

    def _validate_upload_bytes(self, byte_count: int) -> None:
        """Reject uploads beyond the configured byte admission limit."""
        if byte_count > self.limits.max_upload_bytes:
            raise VideoResourceLimitError(
                f"video upload has {byte_count} bytes; limit is {self.limits.max_upload_bytes}"
            )

    def _create_temporary_directory(self) -> tempfile.TemporaryDirectory[str]:
        """Create one mode-0700 private directory under an optional safe scratch root."""
        directory_argument: str | None = None
        if self.temporary_root is not None:
            try:
                resolved_root = self.temporary_root.resolve(strict=True)
            except OSError as error:
                raise VideoDecodeError(
                    f"configured video temporary root does not exist: {self.temporary_root}"
                ) from error
            if not resolved_root.is_dir():
                raise VideoDecodeError(
                    f"configured video temporary root is not a directory: {self.temporary_root}"
                )
            directory_argument = str(resolved_root)
        try:
            return tempfile.TemporaryDirectory(prefix="sam3-api-video-", dir=directory_argument)
        except OSError as error:
            raise VideoDecodeError("cannot create private video staging directory") from error

    def _copy_file_to_staging(
        self,
        source_path: Path,
        staged_path: Path,
        *,
        is_cancelled: CancelCallback | None,
    ) -> None:
        """Copy bounded source bytes while rechecking cancellation and byte limits."""
        copied_bytes = 0
        try:
            with source_path.open("rb") as source_file, staged_path.open("xb") as staged_file:
                while chunk := source_file.read(_COPY_CHUNK_BYTES):
                    _raise_if_cancelled(is_cancelled)
                    copied_bytes += len(chunk)
                    self._validate_upload_bytes(copied_bytes)
                    staged_file.write(chunk)
        except OSError as error:
            raise VideoDecodeError("cannot copy local video into private staging") from error
        os.chmod(staged_path, 0o600)
        _raise_if_cancelled(is_cancelled)

    def _probe_staged_file(
        self, staged_path: Path, *, is_cancelled: CancelCallback | None
    ) -> VideoProbe:
        """Run FFprobe's JSON output and validate the selected primary video stream."""
        _raise_if_cancelled(is_cancelled)
        command = [
            self.ffprobe_binary,
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_type,width,height,avg_frame_rate,r_frame_rate,nb_frames,nb_read_frames,duration",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(staged_path),
        ]
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=self.probe_timeout_seconds,
            )
        except FileNotFoundError as error:
            raise VideoToolUnavailableError(
                "ffprobe executable is not available in this runtime"
            ) from error
        except subprocess.TimeoutExpired as error:
            raise VideoDecodeError("ffprobe timed out while inspecting the video") from error
        except OSError as error:
            raise VideoDecodeError("ffprobe could not inspect the staged video") from error
        _raise_if_cancelled(is_cancelled)
        if completed.returncode != 0:
            detail = completed.stderr.strip().splitlines()
            message = detail[-1][:400] if detail else "unknown FFprobe failure"
            raise VideoDecodeError(f"ffprobe rejected uploaded video: {message}")

        try:
            document = json.loads(completed.stdout)
        except json.JSONDecodeError as error:
            raise VideoDecodeError("ffprobe returned malformed JSON") from error
        probe = _parse_probe_document(document)
        self._validate_probe_limits(probe)
        return probe

    def _validate_probe_limits(self, probe: VideoProbe) -> None:
        """Apply duration, geometry, FPS, count, and decoded-byte admission limits."""
        if probe.duration_seconds > self.limits.max_duration_seconds:
            raise VideoResourceLimitError(
                "video duration exceeds limit: "
                f"{probe.duration_seconds:.3f}s > {self.limits.max_duration_seconds:.3f}s"
            )
        if probe.width > self.limits.max_width or probe.height > self.limits.max_height:
            raise VideoResourceLimitError(
                "video dimensions exceed limit: "
                f"{probe.width}x{probe.height} > {self.limits.max_width}x{self.limits.max_height}"
            )
        if probe.pixel_count > self.limits.max_pixels_per_frame:
            raise VideoResourceLimitError(
                "video frame has "
                f"{probe.pixel_count} pixels; limit is {self.limits.max_pixels_per_frame}"
            )
        if probe.frames_per_second > self.limits.max_fps:
            raise VideoResourceLimitError(
                "video frame rate exceeds limit: "
                f"{probe.frames_per_second:.3f} > {self.limits.max_fps:.3f}"
            )
        if probe.frame_count > self.limits.max_frame_count:
            raise VideoResourceLimitError(
                f"video has {probe.frame_count} frames; limit is {self.limits.max_frame_count}"
            )
        estimated_decoded_bytes = probe.frame_count * probe.rgb24_frame_bytes
        if estimated_decoded_bytes > self.limits.max_decoded_bytes:
            raise VideoResourceLimitError(
                "video estimated decoded RGB24 bytes exceed limit: "
                f"{estimated_decoded_bytes} > {self.limits.max_decoded_bytes}"
            )

    def _iter_frames(
        self, video: PreparedVideo, *, is_cancelled: CancelCallback | None
    ) -> Iterator[VideoFrame]:
        """Drive one FFmpeg RGB24 pipe and yield independently-owned NumPy frames."""
        _raise_if_cancelled(is_cancelled)
        command = [
            self.ffmpeg_binary,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(video.source_path),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-fps_mode",
            "passthrough",
            "-frames:v",
            str(self.limits.max_frame_count + 1),
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
        except FileNotFoundError as error:
            raise VideoToolUnavailableError(
                "ffmpeg executable is not available in this runtime"
            ) from error
        except OSError as error:
            raise VideoDecodeError("ffmpeg could not start video decoding") from error

        video._active_process = process
        stream = process.stdout
        if stream is None:
            self._terminate_process(process)
            video._active_process = None
            raise VideoDecodeError("ffmpeg did not provide a frame output pipe")

        finished_normally = False
        deadline = time.monotonic() + self.decode_timeout_seconds
        frame_index = 0
        try:
            while True:
                payload = self._read_exact_frame(
                    cast(BinaryIO, stream),
                    video.probe.rgb24_frame_bytes,
                    is_cancelled=is_cancelled,
                    deadline=deadline,
                )
                if not payload:
                    break
                if len(payload) != video.probe.rgb24_frame_bytes:
                    raise VideoDecodeError("ffmpeg produced a truncated RGB24 frame")
                if frame_index >= self.limits.max_frame_count:
                    raise VideoResourceLimitError(
                        f"decoded frame count exceeds limit {self.limits.max_frame_count}"
                    )
                decoded_bytes = (frame_index + 1) * video.probe.rgb24_frame_bytes
                if decoded_bytes > self.limits.max_decoded_bytes:
                    raise VideoResourceLimitError(
                        f"actual decoded RGB24 bytes exceed limit {self.limits.max_decoded_bytes}"
                    )
                pixels = (
                    np.frombuffer(payload, dtype=np.uint8)
                    .reshape(video.probe.height, video.probe.width, _RGB_CHANNEL_COUNT)
                    .copy()
                )
                timestamp_seconds = frame_index / video.probe.frames_per_second
                yield VideoFrame(
                    index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    pixels=pixels,
                )
                frame_index += 1

            _raise_if_cancelled(is_cancelled)
            return_code = self._wait_for_process(
                process,
                is_cancelled=is_cancelled,
                deadline=deadline,
            )
            if return_code != 0:
                raise VideoDecodeError("ffmpeg failed while decoding video frames")
            if frame_index == 0:
                raise VideoDecodeError("ffmpeg decoded no video frames")
            finished_normally = True
        finally:
            try:
                if not finished_normally:
                    self._terminate_process(process)
            finally:
                stream.close()
                if video._active_process is process:
                    video._active_process = None

    def _read_exact_frame(
        self,
        stream: BinaryIO,
        expected_bytes: int,
        *,
        is_cancelled: CancelCallback | None,
        deadline: float,
    ) -> bytes:
        """Read one fixed-size raw frame while polling cancellation and timeout."""
        collected = bytearray()
        while len(collected) < expected_bytes:
            _raise_if_cancelled(is_cancelled)
            if time.monotonic() >= deadline:
                raise VideoDecodeError("ffmpeg frame decoding timed out")
            remaining = expected_bytes - len(collected)
            chunk = self._read_pipe_chunk(
                stream,
                min(remaining, _READ_CHUNK_BYTES),
                is_cancelled=is_cancelled,
                deadline=deadline,
            )
            if not chunk:
                break
            collected.extend(chunk)
        return bytes(collected)

    def _wait_for_process(
        self,
        process: subprocess.Popen[bytes],
        *,
        is_cancelled: CancelCallback | None,
        deadline: float,
    ) -> int:
        """Wait in short intervals so cancellation applies after the final frame too."""
        while True:
            _raise_if_cancelled(is_cancelled)
            remaining_seconds = deadline - time.monotonic()
            if remaining_seconds <= 0:
                raise VideoDecodeError("ffmpeg did not exit after frame decoding")
            try:
                return process.wait(timeout=min(self.poll_interval_seconds, remaining_seconds))
            except subprocess.TimeoutExpired:
                continue

    def _read_pipe_chunk(
        self,
        stream: BinaryIO,
        byte_count: int,
        *,
        is_cancelled: CancelCallback | None,
        deadline: float,
    ) -> bytes:
        """Read available pipe bytes, with ``select`` polling on real OS pipes."""
        try:
            file_descriptor = stream.fileno()
        except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
            return stream.read(byte_count)

        while True:
            _raise_if_cancelled(is_cancelled)
            remaining_seconds = deadline - time.monotonic()
            if remaining_seconds <= 0:
                raise VideoDecodeError("ffmpeg frame decoding timed out")
            timeout = min(self.poll_interval_seconds, remaining_seconds)
            try:
                readable, _, _ = select.select([file_descriptor], [], [], timeout)
            except (OSError, ValueError):
                return stream.read(byte_count)
            if not readable:
                continue
            try:
                return os.read(file_descriptor, byte_count)
            except BlockingIOError:
                continue

    def _terminate_process(self, process: subprocess.Popen[bytes]) -> None:
        """Best-effort stop for cancellation, caller break, timeout, or close."""
        if process.poll() is not None:
            return
        try:
            process.terminate()
            process.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            try:
                process.kill()
                process.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                return


def _parse_probe_document(document: Any) -> VideoProbe:
    """Convert narrow FFprobe JSON into finite metadata with actionable errors."""
    if not isinstance(document, dict):
        raise VideoDecodeError("ffprobe JSON root must be an object")
    raw_streams = document.get("streams")
    if not isinstance(raw_streams, list):
        raise VideoDecodeError("ffprobe JSON does not contain a streams array")
    video_stream = next(
        (
            stream
            for stream in raw_streams
            if isinstance(stream, dict) and stream.get("codec_type") in {None, "video"}
        ),
        None,
    )
    if not isinstance(video_stream, dict):
        raise VideoDecodeError("ffprobe found no decodable video stream")

    width = _parse_required_positive_int(video_stream.get("width"), "video width")
    height = _parse_required_positive_int(video_stream.get("height"), "video height")
    frames_per_second = _parse_frame_rate(video_stream.get("avg_frame_rate"))
    if frames_per_second is None:
        frames_per_second = _parse_frame_rate(video_stream.get("r_frame_rate"))
    if frames_per_second is None:
        raise VideoDecodeError("ffprobe did not provide a positive video frame rate")

    duration = _parse_duration(video_stream.get("duration"))
    if duration is None:
        raw_format = document.get("format")
        if isinstance(raw_format, dict):
            duration = _parse_duration(raw_format.get("duration"))

    frame_count = _parse_frame_count(video_stream.get("nb_read_frames"))
    if frame_count is None:
        frame_count = _parse_frame_count(video_stream.get("nb_frames"))
    frame_count_is_estimate = frame_count is None
    if duration is None and frame_count is not None:
        duration = frame_count / frames_per_second
    if duration is None:
        raise VideoDecodeError("ffprobe did not provide video duration or frame count")
    if frame_count is None:
        frame_count = math.ceil(duration * frames_per_second)
    if frame_count <= 0:
        raise VideoDecodeError("ffprobe reported no decodable video frames")
    return VideoProbe(
        duration_seconds=duration,
        frame_count=frame_count,
        width=width,
        height=height,
        frames_per_second=frames_per_second,
        frame_count_is_estimate=frame_count_is_estimate,
    )


def _parse_required_positive_int(value: Any, field_name: str) -> int:
    """Parse a positive FFprobe integer field without accepting booleans/floats."""
    parsed = _parse_frame_count(value)
    if parsed is None:
        raise VideoDecodeError(f"ffprobe did not provide a positive {field_name}")
    return parsed


def _parse_frame_count(value: Any) -> int | None:
    """Parse FFprobe's optional frame-count values including its ``N/A`` marker."""
    if value is None:
        return None
    if isinstance(value, str):
        normalized = value.strip()
        if not normalized or normalized.upper() == "N/A":
            return None
        candidate: Any = normalized
    else:
        candidate = value
    if type(candidate) is not int and not isinstance(candidate, str):
        return None
    try:
        parsed = int(candidate)
    except ValueError:
        return None
    return parsed if parsed > 0 else None


def _parse_duration(value: Any) -> float | None:
    """Parse FFprobe's optional finite, strictly positive duration in seconds."""
    if value is None:
        return None
    if isinstance(value, str) and (not value.strip() or value.strip().upper() == "N/A"):
        return None
    if isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) and parsed > 0 else None


def _parse_frame_rate(value: Any) -> float | None:
    """Parse FFprobe's rational FPS syntax while rejecting zero/infinite values."""
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    if not normalized or normalized.upper() == "N/A":
        return None
    try:
        fraction = Fraction(normalized)
        parsed = float(fraction)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) and parsed > 0 else None


def _raise_if_cancelled(callback: CancelCallback | None) -> None:
    """Stop eagerly whenever the caller's cancellation signal is set."""
    if callback is not None and callback():
        raise VideoDecodeCancelled("video decoding was cancelled")
