"""Small dependency-free COCO compressed-RLE codec for binary segmentation masks.

The native SAM 3 model returns dense GPU mask logits.  HTTP responses should
not expose those tensors or require ``pycocotools`` just to serialize them, so
this module implements the interoperable COCO run-length convention directly:
column-major pixel order, a zero-run first count, and the compact ASCII delta
encoding used by the official COCO API.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


class RleCodecError(ValueError):
    """Raised when a mask or compressed COCO RLE violates its wire contract."""


@dataclass(frozen=True, slots=True)
class CocoCompressedRle:
    """JSON-safe COCO compressed run-length mask representation.

    Attributes:
        size: Mask dimensions as ``(height, width)``.
        counts: COCO's compact ASCII run-length string. Pixels are encoded in
            column-major order, matching the standard COCO API rather than a
            row-major NumPy layout.
    """

    size: tuple[int, int]
    counts: str

    def __post_init__(self) -> None:
        """Validate basic dimensions and ensure response data is JSON-safe text."""
        height, width = self.size
        if height <= 0 or width <= 0:
            raise RleCodecError("COCO RLE size must contain positive height and width")
        if not isinstance(self.counts, str):
            raise RleCodecError("COCO compressed RLE counts must be a string")

    def as_dict(self) -> dict[str, Any]:
        """Return the canonical JSON representation used in API responses."""
        return {"size": [self.size[0], self.size[1]], "counts": self.counts}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> CocoCompressedRle:
        """Parse a JSON-decoded RLE object and validate its narrow public shape."""
        raw_size = value.get("size")
        raw_counts = value.get("counts")
        if (
            not isinstance(raw_size, list)
            or len(raw_size) != 2
            or any(type(dimension) is not int for dimension in raw_size)
        ):
            raise RleCodecError("COCO RLE size must be a two-integer JSON array")
        if not isinstance(raw_counts, str):
            raise RleCodecError("COCO RLE counts must be a JSON string")
        return cls(size=(raw_size[0], raw_size[1]), counts=raw_counts)


def encode_binary_mask(mask: torch.Tensor | np.ndarray) -> CocoCompressedRle:
    """Encode one ``[height, width]`` boolean/binary mask as COCO compressed RLE.

    A tensor is deliberately moved to CPU here: serialization occurs after the
    GPU work completes and should not retain model outputs in device memory.
    Values must be exactly binary for numeric inputs so accidental probability
    logits cannot silently become a public segmentation result.
    """
    mask_array = _coerce_binary_mask(mask)
    height, width = mask_array.shape
    flattened = np.asfortranarray(mask_array).reshape(-1, order="F")
    counts = _binary_values_to_counts(flattened)
    return CocoCompressedRle(size=(height, width), counts=_encode_counts(counts))


def decode_binary_mask(rle: CocoCompressedRle | dict[str, Any]) -> np.ndarray:
    """Decode COCO compressed RLE into a boolean NumPy mask of shape ``[H, W]``."""
    parsed = CocoCompressedRle.from_dict(rle) if isinstance(rle, dict) else rle
    counts = _decode_counts(parsed.counts)
    expected_pixels = parsed.size[0] * parsed.size[1]
    if sum(counts) != expected_pixels:
        raise RleCodecError(
            f"COCO RLE run total {sum(counts)} does not match size {expected_pixels}"
        )
    flattened = np.empty(expected_pixels, dtype=np.bool_)
    cursor = 0
    value = False
    for count in counts:
        if count < 0:
            raise RleCodecError("COCO RLE contains a negative run length")
        flattened[cursor : cursor + count] = value
        cursor += count
        value = not value
    return flattened.reshape(parsed.size, order="F")


def _coerce_binary_mask(mask: torch.Tensor | np.ndarray) -> np.ndarray:
    """Make a checked two-dimensional boolean mask without accepting logits."""
    if isinstance(mask, torch.Tensor):
        candidate = mask.detach().to(device="cpu").numpy()
    elif isinstance(mask, np.ndarray):
        candidate = mask
    else:
        raise TypeError("mask must be a torch.Tensor or NumPy ndarray")
    if candidate.ndim != 2:
        raise RleCodecError("COCO RLE encodes exactly one two-dimensional mask")
    if candidate.shape[0] <= 0 or candidate.shape[1] <= 0:
        raise RleCodecError("COCO RLE mask dimensions must be positive")
    if candidate.dtype == np.bool_:
        return candidate
    if not np.isin(candidate, (0, 1)).all():
        raise RleCodecError("numeric masks must contain only 0 or 1 values")
    return candidate.astype(np.bool_, copy=False)


def _binary_values_to_counts(values: np.ndarray) -> list[int]:
    """Convert Fortran-ordered booleans into COCO's alternating zero/one runs."""
    counts: list[int] = []
    current_value = False
    current_count = 0
    for raw_value in values:
        value = bool(raw_value)
        if value == current_value:
            current_count += 1
        else:
            counts.append(current_count)
            current_count = 1
            current_value = value
    counts.append(current_count)
    return counts


def _encode_counts(counts: Sequence[int]) -> str:
    """Apply the official COCO signed 5-bit ASCII count-delta encoding."""
    characters: list[str] = []
    for index, raw_count in enumerate(counts):
        if raw_count < 0:
            raise RleCodecError("COCO RLE counts cannot be negative")
        value = raw_count - counts[index - 2] if index > 2 else raw_count
        while True:
            chunk = value & 0x1F
            value >>= 5
            more = value != (-1 if chunk & 0x10 else 0)
            if more:
                chunk |= 0x20
            characters.append(chr(chunk + 48))
            if not more:
                break
    return "".join(characters)


def _decode_counts(encoded: str) -> list[int]:
    """Invert COCO's signed 5-bit ASCII count-delta encoding with validation."""
    counts: list[int] = []
    cursor = 0
    while cursor < len(encoded):
        value = 0
        bit_offset = 0
        while True:
            if cursor >= len(encoded):
                raise RleCodecError("truncated COCO compressed RLE count")
            chunk = ord(encoded[cursor]) - 48
            cursor += 1
            if chunk < 0 or chunk > 0x3F:
                raise RleCodecError("COCO compressed RLE contains an invalid ASCII character")
            value |= (chunk & 0x1F) << bit_offset
            bit_offset += 5
            if not chunk & 0x20:
                if chunk & 0x10:
                    value |= -1 << bit_offset
                break
            if bit_offset > 60:
                raise RleCodecError("COCO compressed RLE count is implausibly large")
        if len(counts) > 2:
            value += counts[-2]
        counts.append(value)
    if not counts:
        raise RleCodecError("COCO compressed RLE counts cannot be empty")
    return counts
