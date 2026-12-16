"""Compare SAM 3.1 to the official tri-neck plus Sam3Image and Sam3Processor.

Reference a922b94a49a24e442a452361d1cc661bd969d2f4, official SAM 3.1
detector tensors loaded strictly, torchvision resizing on CPU as in this
service, then CUDA BF16 inference with a zero score threshold.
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

        assert built.checkpoint_partition_counts.detector_tensor_count == 1_166
        assert built.checkpoint_partition_counts.tracker_tensor_count == 457
        assert result.scores.numel() == 200
        assert int(result.masks.sum()) == 14_509
        torch.testing.assert_close(
            result.scores.float().sum().cpu(),
            torch.tensor(4.880523681640625),
            atol=2e-4,
            rtol=0,
        )
        assert top_indices.detach().cpu().tolist() == [144, 174, 3]
        torch.testing.assert_close(
            result.scores[top_indices].float().cpu(),
            torch.tensor([0.169921875, 0.056884765625, 0.055908203125]),
            atol=2e-4,
            rtol=0,
        )
        torch.testing.assert_close(
            result.boxes_xyxy[top_indices].float().cpu(),
            torch.tensor(
                [
                    [42.89703, 27.46438, 86.79588, 70.66130],
                    [55.12070, 33.36134, 76.14116, 58.36050],
                    [53.61468, 37.98610, 71.56334, 58.68690],
                ]
            ),
            atol=1e-3,
            rtol=0,
        )
        assert result.masks[top_indices].sum(dim=(1, 2)).detach().cpu().tolist() == [1189, 263, 198]
    finally:
        del result, state, predictor, built
        gc.collect()
        torch.cuda.empty_cache()
