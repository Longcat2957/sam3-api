"""COCO compressed-RLE wire compatibility tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sam3_api.serialization.rle import (
    CocoCompressedRle,
    RleCodecError,
    decode_binary_mask,
    encode_binary_mask,
)


def test_encode_uses_coco_column_major_order_and_delta_encoding() -> None:
    """A small hand-derived mask catches accidental row-major serialization."""
    mask = np.array([[0, 1, 1], [1, 0, 1]], dtype=np.uint8)

    encoded = encode_binary_mask(mask)

    # Fortran flattening is [0, 1, 1, 0, 1, 1] -> runs [1, 2, 1, 2].
    # The fourth count is delta-coded against the second: 2 - 2 = 0.
    assert encoded == CocoCompressedRle(size=(2, 3), counts="1210")
    assert np.array_equal(decode_binary_mask(encoded), mask.astype(bool))


def test_tensor_masks_round_trip_and_emit_json_safe_counts() -> None:
    """GPU/CPU tensor sources serialize after detaching from model computation."""
    mask = torch.tensor([[True, False], [True, True], [False, False]])

    encoded = encode_binary_mask(mask)

    assert isinstance(encoded.counts, str)
    assert encoded.as_dict()["size"] == [3, 2]
    assert np.array_equal(decode_binary_mask(encoded.as_dict()), mask.numpy())


def test_rle_rejects_logits_and_invalid_or_truncated_wire_data() -> None:
    """Probability maps and malformed client-provided RLE cannot pass silently."""
    with pytest.raises(RleCodecError, match="only 0 or 1"):
        encode_binary_mask(np.array([[0.2]], dtype=np.float32))
    with pytest.raises(RleCodecError, match="truncated"):
        decode_binary_mask(CocoCompressedRle(size=(1, 1), counts="P"))
    with pytest.raises(RleCodecError, match="run total"):
        decode_binary_mask(CocoCompressedRle(size=(2, 2), counts="1"))
