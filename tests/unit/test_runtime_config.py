"""Unit coverage for model-independent environment parsing."""

from __future__ import annotations

import pytest

from sam3_api.runtime.config import ConfigurationError, RuntimeConfig, ServiceMode


def test_default_runtime_config_uses_local_native_checkpoint() -> None:
    """Defaults describe the local asset contract without accessing the checkpoint."""
    config = RuntimeConfig.from_environ({})

    assert config.service_mode is ServiceMode.IMAGE
    assert config.checkpoint_path.as_posix() == "huggingface_facebook_sam3/sam3.1_multiplex.pt"
    assert config.max_queue_depth == 1
    assert config.session_ttl_seconds == 900
    assert config.max_image_sessions == 32
    assert config.max_video_sessions == 4
    assert config.max_video_objects_per_session == 16
    assert config.max_upload_bytes == 64 * 1024 * 1024
    assert config.max_image_batch_items == 8
    assert config.max_image_batch_upload_bytes == 64 * 1024 * 1024
    assert config.max_image_pixels == 64_000_000
    assert config.max_video_frames == 1_800
    assert (config.max_jobs, config.job_ttl_seconds, config.max_job_result_bytes) == (
        8,
        900,
        64 * 1024 * 1024,
    )


def test_runtime_config_parses_explicit_values() -> None:
    """Configuration remains deterministic when a caller passes a mapping."""
    config = RuntimeConfig.from_environ(
        {
            "SAM3_SERVICE_MODE": "video",
            "SAM3_MODEL_DIRECTORY": "/models/sam3",
            "SAM3_CHECKPOINT_FILENAME": "checkpoint.pt",
            "SAM3_MAX_QUEUE_DEPTH": "3",
            "SAM3_SESSION_TTL_SECONDS": "120",
            "SAM3_MAX_IMAGE_SESSIONS": "7",
            "SAM3_MAX_VIDEO_SESSIONS": "2",
            "SAM3_MAX_VIDEO_OBJECTS_PER_SESSION": "5",
            "SAM3_MAX_UPLOAD_BYTES": "12345",
            "SAM3_MAX_IMAGE_BATCH_ITEMS": "6",
            "SAM3_MAX_IMAGE_BATCH_UPLOAD_BYTES": "23456",
            "SAM3_MAX_IMAGE_PIXELS": "67890",
            "SAM3_MAX_VIDEO_FRAMES": "345",
            "SAM3_MAX_JOBS": "4",
            "SAM3_JOB_TTL_SECONDS": "30",
            "SAM3_MAX_JOB_RESULT_BYTES": "2048",
        }
    )

    assert config.service_mode is ServiceMode.VIDEO
    assert config.checkpoint_path.as_posix() == "/models/sam3/checkpoint.pt"
    assert config.max_queue_depth == 3
    assert config.session_ttl_seconds == 120
    assert config.max_image_sessions == 7
    assert config.max_video_sessions == 2
    assert config.max_video_objects_per_session == 5
    assert config.max_upload_bytes == 12345
    assert config.max_image_batch_items == 6
    assert config.max_image_batch_upload_bytes == 23456
    assert config.max_image_pixels == 67890
    assert config.max_video_frames == 345
    assert (config.max_jobs, config.job_ttl_seconds, config.max_job_result_bytes) == (4, 30, 2048)


@pytest.mark.parametrize(
    ("environment", "message"),
    [
        ({"SAM3_MAX_JOBS": "0"}, "SAM3_MAX_JOBS"),
        ({"SAM3_JOB_TTL_SECONDS": "-1"}, "SAM3_JOB_TTL_SECONDS"),
        ({"SAM3_MAX_JOB_RESULT_BYTES": "0"}, "SAM3_MAX_JOB_RESULT_BYTES"),
        ({"SAM3_SERVICE_MODE": "invalid"}, "SAM3_SERVICE_MODE"),
        ({"SAM3_MAX_QUEUE_DEPTH": "0"}, "SAM3_MAX_QUEUE_DEPTH"),
        ({"SAM3_SESSION_TTL_SECONDS": "not-a-number"}, "SAM3_SESSION_TTL_SECONDS"),
        ({"SAM3_MAX_IMAGE_SESSIONS": "0"}, "SAM3_MAX_IMAGE_SESSIONS"),
        ({"SAM3_MAX_VIDEO_OBJECTS_PER_SESSION": "0"}, "SAM3_MAX_VIDEO_OBJECTS_PER_SESSION"),
        ({"SAM3_MAX_UPLOAD_BYTES": "nope"}, "SAM3_MAX_UPLOAD_BYTES"),
        ({"SAM3_MAX_IMAGE_BATCH_ITEMS": "0"}, "SAM3_MAX_IMAGE_BATCH_ITEMS"),
        (
            {"SAM3_MAX_IMAGE_BATCH_UPLOAD_BYTES": "nope"},
            "SAM3_MAX_IMAGE_BATCH_UPLOAD_BYTES",
        ),
        ({"SAM3_CHECKPOINT_FILENAME": "nested/sam3.1_multiplex.pt"}, "SAM3_CHECKPOINT_FILENAME"),
    ],
)
def test_runtime_config_rejects_invalid_values(environment: dict[str, str], message: str) -> None:
    """Bad configuration fails before a model/CUDA import can occur."""
    with pytest.raises(ConfigurationError, match=message):
        RuntimeConfig.from_environ(environment)


def test_scheduler_settings_allow_disabling_retries_and_validate_deadlines():
    """Parse the same values supplied by Docker and expose configuration errors early."""
    env = {
        "SAM3_SYNC_WAIT_SECONDS": "2",
        "SAM3_ASYNC_WAIT_SECONDS": "3",
        "SAM3_SYNC_TIMEOUT_SECONDS": "4",
        "SAM3_JOB_TIMEOUT_SECONDS": "5",
        "SAM3_GPU_WATCHDOG_SECONDS": "6",
        "SAM3_JOB_MAX_RETRIES": "0",
    }
    config = RuntimeConfig.from_environ(env)
    for key, expected in env.items():
        assert getattr(config, key.removeprefix("SAM3_").lower()) == int(expected)
        with pytest.raises(ConfigurationError, match=key):
            RuntimeConfig.from_environ({key: "-1"})
