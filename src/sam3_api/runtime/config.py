"""Validated, model-independent runtime configuration."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from sam3_api.constants import (
    DEFAULT_CHECKPOINT_FILENAME,
    DEFAULT_MODEL_DIRECTORY,
    ENVIRONMENT_PREFIX,
)

DEFAULT_MAX_IMAGE_BATCH_ITEMS = 8
"""Default maximum number of images accepted by one batch request."""

DEFAULT_MAX_IMAGE_BATCH_UPLOAD_BYTES = 64 * 1024 * 1024
"""Default aggregate source-image bytes accepted by one batch request."""

DEFAULT_MAX_VIDEO_OBJECTS_PER_SESSION = 16
"""Default tracked-object cap matching the native temporal pointer budget."""


class ServiceMode(StrEnum):
    """Model role loaded by one GPU-owning worker process."""

    IMAGE = "image"
    VIDEO = "video"
    ALL = "all"


class ConfigurationError(ValueError):
    """Raised when an environment value cannot form a safe runtime configuration."""


def _positive_int(value: str, *, variable: str) -> int:
    """Parse a positive decimal environment value with an actionable error."""
    try:
        parsed = int(value)
    except ValueError as error:
        message = f"{variable} must be a positive integer, got {value!r}"
        raise ConfigurationError(message) from error
    if parsed <= 0:
        raise ConfigurationError(f"{variable} must be a positive integer, got {value!r}")
    return parsed


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Configuration available before a checkpoint or CUDA device is touched.

    Attributes:
        service_mode: Image, video, or explicitly measured combined profile.
        model_directory: Local asset directory; remote model download is unsupported.
        checkpoint_filename: Native checkpoint filename inside ``model_directory``.
        max_queue_depth: Synchronous calls allowed to wait for the GPU.
        sync_wait_seconds: Maximum GPU wait per synchronous operation.
        async_wait_seconds: Maximum wait before the first and each later GPU turn.
        sync_timeout_seconds: Cooperative time budget for a synchronous REST call.
        job_timeout_seconds: Cooperative time budget for a running background job.
        gpu_watchdog_seconds: Hard worker exit threshold for a single stalled GPU call.
        job_max_retries: Total safe pre-execution retries per job, including zero.
        session_ttl_seconds: Maximum in-memory image/video session lifetime.
        max_image_sessions: Bounded number of cached image embeddings.
        max_video_sessions: Bounded number of decoded/tracker video sessions.
        max_video_objects_per_session: Bounded number of persistent temporal
            tracker objects retained by one video session.
        max_upload_bytes: Maximum accepted multipart file size for one input.
        max_image_batch_items: Maximum number of images accepted by one image
            batch request before any image bytes are read into application memory.
        max_image_batch_upload_bytes: Maximum aggregate source-image bytes
            retained while admitting one image batch request.
        max_image_pixels: Maximum decoded image area, preventing decompression
            bombs before a 1008px model resize is attempted.
        max_video_frames: Maximum decoded frames retained by one video session.
        max_jobs: Slots for queued, running and retained asynchronous jobs combined.
        job_ttl_seconds: Retention time after a job reaches a terminal state.
        max_job_result_bytes: Maximum encoded result size per job.
    """

    service_mode: ServiceMode = ServiceMode.IMAGE
    model_directory: Path = DEFAULT_MODEL_DIRECTORY
    checkpoint_filename: str = DEFAULT_CHECKPOINT_FILENAME
    max_queue_depth: int = 1
    sync_wait_seconds: int = 5
    async_wait_seconds: int = 300
    sync_timeout_seconds: int = 300
    job_timeout_seconds: int = 1800
    gpu_watchdog_seconds: int = 120
    job_max_retries: int = 2
    session_ttl_seconds: int = 900
    max_image_sessions: int = 32
    max_video_sessions: int = 4
    max_video_objects_per_session: int = DEFAULT_MAX_VIDEO_OBJECTS_PER_SESSION
    max_upload_bytes: int = 64 * 1024 * 1024
    max_image_batch_items: int = DEFAULT_MAX_IMAGE_BATCH_ITEMS
    max_image_batch_upload_bytes: int = DEFAULT_MAX_IMAGE_BATCH_UPLOAD_BYTES
    max_image_pixels: int = 64_000_000
    max_video_frames: int = 1_800
    max_jobs: int = 8
    job_ttl_seconds: int = 900
    max_job_result_bytes: int = 64 * 1024 * 1024

    @property
    def checkpoint_path(self) -> Path:
        """Return the local checkpoint path without performing filesystem access."""
        return self.model_directory / self.checkpoint_filename

    @classmethod
    def from_environ(cls, environ: Mapping[str, str] | None = None) -> RuntimeConfig:
        """Create configuration from ``SAM3_*`` variables without global side effects.

        The optional mapping makes parsing deterministic in unit tests and avoids
        importing model/CUDA code merely to inspect a server configuration.
        """
        source = os.environ if environ is None else environ
        raw_mode = source.get(f"{ENVIRONMENT_PREFIX}SERVICE_MODE", ServiceMode.IMAGE)
        try:
            service_mode = ServiceMode(raw_mode)
        except ValueError as error:
            choices = ", ".join(mode.value for mode in ServiceMode)
            message = f"{ENVIRONMENT_PREFIX}SERVICE_MODE must be one of: {choices}"
            raise ConfigurationError(message) from error

        raw_model_directory = source.get(
            f"{ENVIRONMENT_PREFIX}MODEL_DIRECTORY", str(DEFAULT_MODEL_DIRECTORY)
        )
        raw_checkpoint_filename = source.get(
            f"{ENVIRONMENT_PREFIX}CHECKPOINT_FILENAME", DEFAULT_CHECKPOINT_FILENAME
        )
        is_plain_filename = (
            bool(raw_checkpoint_filename)
            and Path(raw_checkpoint_filename).name == raw_checkpoint_filename
        )
        if not is_plain_filename:
            message = f"{ENVIRONMENT_PREFIX}CHECKPOINT_FILENAME must be a single file name"
            raise ConfigurationError(message)

        raw_queue_depth = source.get(f"{ENVIRONMENT_PREFIX}MAX_QUEUE_DEPTH", "1")
        raw_ttl = source.get(f"{ENVIRONMENT_PREFIX}SESSION_TTL_SECONDS", "900")
        raw_image_sessions = source.get(f"{ENVIRONMENT_PREFIX}MAX_IMAGE_SESSIONS", "32")
        raw_video_sessions = source.get(f"{ENVIRONMENT_PREFIX}MAX_VIDEO_SESSIONS", "4")
        raw_video_objects = source.get(
            f"{ENVIRONMENT_PREFIX}MAX_VIDEO_OBJECTS_PER_SESSION",
            str(DEFAULT_MAX_VIDEO_OBJECTS_PER_SESSION),
        )
        raw_upload_bytes = source.get(
            f"{ENVIRONMENT_PREFIX}MAX_UPLOAD_BYTES", str(64 * 1024 * 1024)
        )
        raw_image_batch_items = source.get(
            f"{ENVIRONMENT_PREFIX}MAX_IMAGE_BATCH_ITEMS", str(DEFAULT_MAX_IMAGE_BATCH_ITEMS)
        )
        raw_image_batch_upload_bytes = source.get(
            f"{ENVIRONMENT_PREFIX}MAX_IMAGE_BATCH_UPLOAD_BYTES",
            str(DEFAULT_MAX_IMAGE_BATCH_UPLOAD_BYTES),
        )
        raw_image_pixels = source.get(f"{ENVIRONMENT_PREFIX}MAX_IMAGE_PIXELS", "64000000")
        raw_video_frames = source.get(f"{ENVIRONMENT_PREFIX}MAX_VIDEO_FRAMES", "1800")

        def job_limit(name: str, default: int) -> int:
            variable = f"{ENVIRONMENT_PREFIX}{name}"
            raw = source.get(variable, str(default))
            if name == "JOB_MAX_RETRIES" and raw == "0":
                return 0
            return _positive_int(raw, variable=variable)

        return cls(
            sync_wait_seconds=job_limit("SYNC_WAIT_SECONDS", 5),
            async_wait_seconds=job_limit("ASYNC_WAIT_SECONDS", 300),
            sync_timeout_seconds=job_limit("SYNC_TIMEOUT_SECONDS", 300),
            job_timeout_seconds=job_limit("JOB_TIMEOUT_SECONDS", 1800),
            gpu_watchdog_seconds=job_limit("GPU_WATCHDOG_SECONDS", 120),
            job_max_retries=job_limit("JOB_MAX_RETRIES", 2),
            max_jobs=job_limit("MAX_JOBS", 8),
            job_ttl_seconds=job_limit("JOB_TTL_SECONDS", 900),
            max_job_result_bytes=job_limit("MAX_JOB_RESULT_BYTES", 64 * 1024 * 1024),
            service_mode=service_mode,
            model_directory=Path(raw_model_directory),
            checkpoint_filename=raw_checkpoint_filename,
            max_queue_depth=_positive_int(
                raw_queue_depth, variable=f"{ENVIRONMENT_PREFIX}MAX_QUEUE_DEPTH"
            ),
            session_ttl_seconds=_positive_int(
                raw_ttl, variable=f"{ENVIRONMENT_PREFIX}SESSION_TTL_SECONDS"
            ),
            max_image_sessions=_positive_int(
                raw_image_sessions, variable=f"{ENVIRONMENT_PREFIX}MAX_IMAGE_SESSIONS"
            ),
            max_video_sessions=_positive_int(
                raw_video_sessions, variable=f"{ENVIRONMENT_PREFIX}MAX_VIDEO_SESSIONS"
            ),
            max_video_objects_per_session=_positive_int(
                raw_video_objects,
                variable=f"{ENVIRONMENT_PREFIX}MAX_VIDEO_OBJECTS_PER_SESSION",
            ),
            max_upload_bytes=_positive_int(
                raw_upload_bytes, variable=f"{ENVIRONMENT_PREFIX}MAX_UPLOAD_BYTES"
            ),
            max_image_batch_items=_positive_int(
                raw_image_batch_items,
                variable=f"{ENVIRONMENT_PREFIX}MAX_IMAGE_BATCH_ITEMS",
            ),
            max_image_batch_upload_bytes=_positive_int(
                raw_image_batch_upload_bytes,
                variable=f"{ENVIRONMENT_PREFIX}MAX_IMAGE_BATCH_UPLOAD_BYTES",
            ),
            max_image_pixels=_positive_int(
                raw_image_pixels, variable=f"{ENVIRONMENT_PREFIX}MAX_IMAGE_PIXELS"
            ),
            max_video_frames=_positive_int(
                raw_video_frames, variable=f"{ENVIRONMENT_PREFIX}MAX_VIDEO_FRAMES"
            ),
        )
