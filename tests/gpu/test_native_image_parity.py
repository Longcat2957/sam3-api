"""Opt-in GPU parity fixture for the native non-interactive SAM 3 image graph.

The expected values were captured from the pinned local reference clone at
``facebookresearch/sam3@46957e47805eaa273f4aa7bbbd25a88bca9108ce`` with the
same synthetic pixels, 1008px preprocessing, checkpoint, CUDA BF16 autocast,
and ``confidence_threshold=0``.  This test intentionally needs no upstream
runtime at execution time: the frozen compact fixture catches drift in the
reconstructed inference path while Docker stays self-contained.
"""

from __future__ import annotations

import gc
import os

import pytest
import torch
from PIL import Image, ImageDraw

from sam3_api.model.builders import build_native_image_model
from sam3_api.model.config import NativeModelLoadConfig
from sam3_api.model.image_predictor import Sam3ImagePredictor


def _parity_enabled() -> bool:
    """Require an explicit opt-in because full SAM 3 parity takes GPU VRAM/time."""
    return os.environ.get("SAM3_RUN_GPU_PARITY") == "1"


@pytest.mark.gpu
@pytest.mark.skipif(not _parity_enabled(), reason="set SAM3_RUN_GPU_PARITY=1 to run GPU parity")
def test_native_image_grounding_matches_pinned_reference_fixture() -> None:
    """Native graph preserves reference query ordering, scores, boxes, and masks."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not visible to PyTorch")
    image = Image.new("RGB", (128, 96), "black")
    ImageDraw.Draw(image).ellipse((42, 27, 86, 70), fill="white")

    built = None
    predictor = None
    state = None
    result = None
    try:
        built = build_native_image_model(NativeModelLoadConfig(verify_asset_hashes=False))
        predictor = Sam3ImagePredictor(built.model, confidence_threshold=0.0)
        state = predictor.set_image(image)
        result = predictor.predict(state, text="circle", confidence_threshold=0.0)
        top_indices = result.scores.argsort(descending=True)[:3]

        assert built.checkpoint_partition_counts.detector_tensor_count == 1_156
        assert built.checkpoint_partition_counts.tracker_tensor_count == 309
        assert result.scores.numel() == 200
        assert int(result.masks.sum()) == 11_281
        torch.testing.assert_close(
            result.scores.float().sum().cpu(),
            torch.tensor(4.863525),
            atol=2e-4,
            rtol=0,
        )
        assert top_indices.detach().cpu().tolist() == [144, 157, 3]
        torch.testing.assert_close(
            result.scores[top_indices].float().cpu(),
            torch.tensor([0.1738281, 0.0588379, 0.0554199]),
            atol=2e-4,
            rtol=0,
        )
        torch.testing.assert_close(
            result.boxes_xyxy[top_indices].float().cpu(),
            torch.tensor(
                [
                    [42.92751, 27.53300, 86.78320, 70.60318],
                    [55.50129, 29.10460, 84.05013, 66.70660],
                    [53.28944, 37.44972, 71.29779, 58.69502],
                ]
            ),
            atol=1e-3,
            rtol=0,
        )
        assert result.masks[top_indices].sum(dim=(1, 2)).detach().cpu().tolist() == [1189, 413, 218]
    finally:
        del result, state, predictor, built
        gc.collect()
        torch.cuda.empty_cache()
