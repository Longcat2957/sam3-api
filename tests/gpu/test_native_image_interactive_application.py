"""Opt-in GPU integration checks for the shared static interactive image service.

This test deliberately dispatches synchronous application methods through
``asyncio.to_thread``. That is the same FastAPI route boundary used in
``api.images`` and catches CUDA device/thread assumptions that a direct model
call would miss.
"""

from __future__ import annotations

import asyncio
import os
from io import BytesIO

import pytest
import torch
from PIL import Image, ImageDraw

from sam3_api.api.contracts import ImagePointRequest, ImagePromptRequest, PreviousMaskRequest
from sam3_api.application.native_lifecycle import NativeRuntimeLifecycle
from sam3_api.runtime.config import RuntimeConfig, ServiceMode


def _gpu_integration_enabled() -> bool:
    """Require an explicit opt-in before loading the full 3.50 GB checkpoint."""
    return os.environ.get("SAM3_RUN_GPU_PARITY") == "1"


def _synthetic_image_bytes() -> bytes:
    """Return a deterministic small RGB input with one obvious foreground region."""
    image = Image.new("RGB", (128, 96), "black")
    ImageDraw.Draw(image).ellipse((42, 27, 86, 70), fill="white")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.gpu
@pytest.mark.skipif(
    not _gpu_integration_enabled(),
    reason="set SAM3_RUN_GPU_PARITY=1 to run GPU integration tests",
)
def test_native_interactive_session_runs_through_fastapi_worker_thread_boundary() -> None:
    """A numeric session retains candidate logits across thread-dispatched prompts."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not visible to PyTorch")

    lifecycle = NativeRuntimeLifecycle(RuntimeConfig(service_mode=ServiceMode.IMAGE))
    try:
        lifecycle.start()
        adapter = lifecycle.image_api_adapter
        assert adapter is not None
        payload = _synthetic_image_bytes()

        session = asyncio.run(asyncio.to_thread(adapter.create_session, payload))
        first = asyncio.run(
            asyncio.to_thread(
                adapter.predict_session,
                session.session_id,
                ImagePromptRequest(points=(ImagePointRequest(x=64.0, y=48.0, label=1),)),
            )
        )
        candidate_id = first.candidates[0].candidate_id
        assert candidate_id is not None

        refined = asyncio.run(
            asyncio.to_thread(
                adapter.predict_session,
                session.session_id,
                ImagePromptRequest(
                    points=(ImagePointRequest(x=65.0, y=48.0, label=1),),
                    previous_mask=PreviousMaskRequest(candidate_id=candidate_id),
                    multimask_output=False,
                ),
            )
        )

        assert len(first.candidates) >= 1
        assert all(0 <= candidate.score <= 1 for candidate in first.candidates)
        assert len(refined.candidates) == 1
        assert 0 <= refined.candidates[0].score <= 1
        assert refined.candidates[0].candidate_id is not None
        adapter.delete_session(session.session_id)
    finally:
        lifecycle.close()
