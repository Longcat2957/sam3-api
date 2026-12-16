"""Exercise the shared SAM 3.1 graph with a real MP4 and two moving objects."""

from __future__ import annotations

import os
import shutil
import subprocess
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from sam3_api.api.contracts import (
    ImagePointRequest,
    ImagePromptRequest,
    PixelBoxRequest,
    VideoPointRequest,
    VideoPromptRequest,
    VideoPropagationRequest,
)
from sam3_api.application.native_lifecycle import NativeRuntimeLifecycle
from sam3_api.runtime.config import RuntimeConfig, ServiceMode
from sam3_api.serialization import decode_binary_mask


@pytest.mark.gpu
@pytest.mark.skipif(os.getenv("SAM3_RUN_GPU_PARITY") != "1", reason="opt-in GPU test")
def test_shared_graph_tracks_two_objects_in_both_directions(tmp_path: Path) -> None:
    """Check anchor replay, object order and masks across both temporal windows."""
    if not torch.cuda.is_available() or not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("CUDA, ffmpeg and ffprobe are required")

    pixels = np.zeros((20, 96, 128, 3), dtype=np.uint8)
    for i, frame in enumerate(pixels):
        frame[20:50, 12 + i : 42 + i] = (240, 60, 20)
        frame[44:78, 76 - i : 115 - i] = (20, 190, 220)
    clip = tmp_path / "two.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "128x96",
            "-framerate",
            "10",
            "-i",
            "pipe:0",
            "-c:v",
            "mpeg4",
            "-q:v",
            "2",
            str(clip),
        ],
        input=pixels.tobytes(),
        check=True,
    )

    lifecycle = NativeRuntimeLifecycle(RuntimeConfig(service_mode=ServiceMode.ALL))
    try:
        lifecycle.start()
        image = lifecycle.image_api_adapter
        video = lifecycle.video_api_adapter
        assert image is not None and video is not None
        png = BytesIO()
        Image.fromarray(pixels[2]).save(png, format="PNG")
        result = image.segment(
            png.getvalue(), ImagePromptRequest(points=(ImagePointRequest(x=29, y=35, label=1),))
        )
        assert result.candidates and all(0 <= c.score <= 1 for c in result.candidates)

        sid = video.create_session(clip.read_bytes(), clip.name).session_id
        for x, y in ((29, 35), (94, 60)):
            video.add_prompt(
                sid,
                VideoPromptRequest(frame_index=2, points=(VideoPointRequest(x=x, y=y, label=1),)),
            )
        events = list(
            video.propagate(sid, VideoPropagationRequest(direction="both", object_ids=(2, 1)))
        )
        assert [e.frame_index for e in events] == [2, 1, 0, *range(3, 20)]
        for event in events:
            assert [obj.object_id for obj in event.objects] == [2, 1]
            for obj in event.objects:
                assert 0 < obj.score <= 1
                actual = decode_binary_mask(obj.mask.model_dump(mode="json"))
                expected = pixels[event.frame_index, :, :, 0 if obj.object_id == 1 else 2] > 200
                assert (actual & expected).sum() / (actual | expected).sum() > 0.95

        # Re-select one object after propagation and replace its anchor with a box.
        video.add_prompt(
            sid,
            VideoPromptRequest(
                frame_index=18,
                object_id=1,
                positive_boxes=(PixelBoxRequest(xyxy=(30, 20, 60, 50)),),
            ),
        )
        replay = list(
            video.propagate(sid, VideoPropagationRequest(direction="forward", object_ids=(1,)))
        )
        assert [e.frame_index for e in replay] == [18, 19]
        assert all([obj.object_id for obj in e.objects] == [1] for e in replay)
        concept = video.add_prompt(sid, VideoPromptRequest(frame_index=0, text="red rectangle"))
        assert decode_binary_mask(concept.object.mask.model_dump(mode="json"))[35, 27]
        video.delete_session(sid)
    finally:
        lifecycle.close()
