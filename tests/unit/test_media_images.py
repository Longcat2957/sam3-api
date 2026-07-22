"""Tests for native image preprocessing and API-coordinate preservation."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pytest
import torch
from PIL import Image

from sam3_api.media.images import (
    DEFAULT_MODEL_IMAGE_SIZE,
    ImageDecodeError,
    ImageGeometry,
    decode_image_bytes,
    prepare_image,
)


def test_prepare_image_matches_native_shape_range_and_geometry() -> None:
    """Square preprocessing retains original geometry outside the model tensor."""
    image = Image.fromarray(np.full((5, 9, 3), 255, dtype=np.uint8))

    prepared = prepare_image(image)

    assert prepared.tensor.shape == (1, 3, DEFAULT_MODEL_IMAGE_SIZE, DEFAULT_MODEL_IMAGE_SIZE)
    assert prepared.tensor.dtype is torch.float32
    assert prepared.tensor.min().item() == pytest.approx(1.0)
    assert prepared.geometry == ImageGeometry(original_width=9, original_height=5)


def test_geometry_round_trips_detector_box_coordinates() -> None:
    """Native cxcywh prompt conversion preserves original API xyxy pixels."""
    geometry = ImageGeometry(original_width=200, original_height=100)
    xyxy = torch.tensor([[10.0, 20.0, 150.0, 80.0]])

    native = geometry.xyxy_pixels_to_normalized_cxcywh(xyxy)

    torch.testing.assert_close(native, torch.tensor([[0.4, 0.5, 0.7, 0.6]]))
    torch.testing.assert_close(geometry.normalized_cxcywh_to_xyxy_pixels(native), xyxy)


def test_restore_mask_logits_resizes_each_leading_candidate() -> None:
    """Mask output restoration supports model batches and query candidates."""
    geometry = ImageGeometry(original_width=7, original_height=5)
    logits = torch.ones((2, 3, 2, 2), dtype=torch.float32)

    restored = geometry.restore_mask_logits(logits)

    assert restored.shape == (2, 3, 5, 7)
    torch.testing.assert_close(restored, torch.ones_like(restored), rtol=0, atol=1e-6)


def test_decode_image_bytes_enforces_single_frame_and_limit() -> None:
    """Uploads are decoded locally and bounded before model preprocessing."""
    buffer = BytesIO()
    Image.fromarray(np.zeros((4, 5, 3), dtype=np.uint8)).save(buffer, format="PNG")

    decoded = decode_image_bytes(buffer.getvalue(), max_pixels=20)

    assert decoded.mode == "RGB"
    assert decoded.size == (5, 4)
    with pytest.raises(ImageDecodeError, match="limit"):
        decode_image_bytes(buffer.getvalue(), max_pixels=19)
