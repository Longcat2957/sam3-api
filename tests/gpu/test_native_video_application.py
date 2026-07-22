"""Opt-in GPU integration test for the native video application boundary.

The test intentionally dispatches each synchronous adapter operation through
``asyncio.to_thread``.  FastAPI uses the same off-event-loop boundary, so this
catches CUDA/session assumptions that a direct predictor-only test would miss.
The tiny in-memory decoder keeps this focused on the native model and service;
FFmpeg's bounded decoder contract is covered independently by CPU tests.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable, Iterator

import numpy as np
import pytest
import torch

from sam3_api.api.contracts import VideoPointRequest, VideoPromptRequest, VideoPropagationRequest
from sam3_api.application.video_service import VideoApiAdapter, VideoApplicationService
from sam3_api.media.video import VideoFrame, VideoProbe
from sam3_api.model.config import NativeModelLoadConfig
from sam3_api.model.video_model import build_native_video_tracker_model
from sam3_api.model.video_predictor import NativeVideoTrackerPredictor
from sam3_api.runtime.config import RuntimeConfig, ServiceMode
from sam3_api.runtime.gpu import GpuRecoveryController
from sam3_api.runtime.state import RuntimeState


def _gpu_integration_enabled() -> bool:
    """Require an explicit opt-in before loading the full local checkpoint."""
    return os.environ.get("SAM3_RUN_GPU_PARITY") == "1"


class _TwoFrameVideo:
    """Small reusable decoded-video double satisfying the application protocol."""

    def __init__(self) -> None:
        """Build two deterministic RGB source frames in original pixel space."""
        self.probe = VideoProbe(
            duration_seconds=2 / 30,
            frame_count=2,
            width=64,
            height=48,
            frames_per_second=30.0,
            frame_count_is_estimate=False,
        )
        first = np.zeros((48, 64, 3), dtype=np.uint8)
        first[16:32, 24:40] = 255
        second = np.zeros((48, 64, 3), dtype=np.uint8)
        second[17:33, 25:41] = 255
        self._frames = (
            VideoFrame(index=0, timestamp_seconds=0.0, pixels=first),
            VideoFrame(index=1, timestamp_seconds=1 / 30, pixels=second),
        )
        self.closed = False

    def iter_frames(
        self,
        *,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> Iterator[VideoFrame]:
        """Yield ordered source frames while modeling the decoder cancellation hook."""
        for frame in self._frames:
            if is_cancelled is not None and is_cancelled():
                return
            yield frame

    def close(self) -> None:
        """Mark this tiny staged input released for service cleanup assertions."""
        self.closed = True


class _TwoFrameDecoder:
    """Return one in-memory staged video without making FFmpeg part of this GPU test."""

    def __init__(self) -> None:
        """Retain the only prepared input so cleanup can be observed."""
        self.prepared: _TwoFrameVideo | None = None

    def open_bytes(
        self,
        payload: bytes,
        filename: str,
        *,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> _TwoFrameVideo:
        """Validate the test upload shape and produce a fresh staged source."""
        assert payload == b"tiny-video"
        assert filename == "tiny.mp4"
        assert is_cancelled is None
        self.prepared = _TwoFrameVideo()
        return self.prepared


@pytest.mark.gpu
@pytest.mark.skipif(
    not _gpu_integration_enabled(),
    reason="set SAM3_RUN_GPU_PARITY=1 to run GPU integration tests",
)
def test_native_video_session_runs_through_fastapi_worker_thread_boundary() -> None:
    """A numeric video session prompts and streams native tracker frames through threads."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not visible to PyTorch")

    built = None
    service = None
    try:
        built = build_native_video_tracker_model(NativeModelLoadConfig(device="cuda"))
        predictor = NativeVideoTrackerPredictor(built.model)
        state = RuntimeState()
        state.mark_ready()
        decoder = _TwoFrameDecoder()
        service = VideoApplicationService(
            predictor,
            decoder,
            RuntimeConfig(
                service_mode=ServiceMode.VIDEO,
                max_upload_bytes=1_024,
                max_video_frames=8,
                max_video_sessions=2,
            ),
            GpuRecoveryController(state, device=predictor.device),
        )
        adapter = VideoApiAdapter(service)

        session = asyncio.run(asyncio.to_thread(adapter.create_session, b"tiny-video", "tiny.mp4"))
        prompt = asyncio.run(
            asyncio.to_thread(
                adapter.add_prompt,
                session.session_id,
                VideoPromptRequest(
                    frame_index=0,
                    points=(VideoPointRequest(x=32.0, y=24.0, label=1),),
                ),
            )
        )
        events = asyncio.run(
            asyncio.to_thread(
                adapter.propagate,
                session.session_id,
                VideoPropagationRequest(direction="forward"),
            )
        )
        frames = asyncio.run(asyncio.to_thread(list, events))
        asyncio.run(asyncio.to_thread(adapter.delete_session, session.session_id))

        assert session.session_id == 1
        assert prompt.object.object_id == 1
        assert [frame.frame_index for frame in frames] == [0, 1]
        assert decoder.prepared is not None
        assert decoder.prepared.closed is True
    finally:
        if service is not None:
            service.close()
        del service, built
        torch.cuda.empty_cache()
