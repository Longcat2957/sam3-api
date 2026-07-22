"""Image decoding and coordinate transforms shared by CLI and HTTP inference.

SAM 3's native image processor resizes every input directly to a square
``1008 × 1008`` tensor.  It does not letterbox, so API code must retain the
original width and height and map geometric prompts/results at the boundary.
Keeping that mapping here prevents the CLI and FastAPI routes from drifting
away from the model-facing coordinate convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import cast

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image, UnidentifiedImageError
from torchvision.transforms import v2  # type: ignore[import-untyped]

DEFAULT_MODEL_IMAGE_SIZE = 1008
"""Square input resolution required by the native SAM 3 checkpoint."""


class ImageDecodeError(ValueError):
    """Raised when an uploaded image cannot be safely decoded as RGB pixels."""


@dataclass(frozen=True, slots=True)
class ImageGeometry:
    """Coordinate mapping between one original image and SAM 3's square input.

    Coordinates supplied to the public API use original-image pixels with
    ``x`` increasing rightward and ``y`` increasing downward.  Native detector
    box prompts use normalized ``(center_x, center_y, width, height)`` values,
    while masks are predicted at model resolution and must be resized back to
    :attr:`original_height` × :attr:`original_width`.
    """

    original_width: int
    original_height: int
    model_size: int = DEFAULT_MODEL_IMAGE_SIZE

    def __post_init__(self) -> None:
        """Reject impossible image dimensions before tensor allocation."""
        if self.original_width <= 0 or self.original_height <= 0 or self.model_size <= 0:
            raise ValueError("image dimensions and model_size must be positive")

    def xyxy_pixels_to_normalized_cxcywh(self, box: torch.Tensor) -> torch.Tensor:
        """Convert original pixel ``[..., 4]`` xyxy boxes to native prompt space.

        The method preserves the input tensor's dtype/device.  It deliberately
        does not clip boxes: public request validation decides whether an
        out-of-bounds prompt is an error rather than silently changing intent.
        """
        _require_last_dimension(box, 4, "box")
        scale = box.new_tensor(
            [self.original_width, self.original_height, self.original_width, self.original_height]
        )
        normalized_xyxy = box / scale
        x0, y0, x1, y1 = normalized_xyxy.unbind(dim=-1)
        return torch.stack(
            ((x0 + x1) * 0.5, (y0 + y1) * 0.5, x1 - x0, y1 - y0), dim=-1
        )

    def normalized_cxcywh_to_xyxy_pixels(self, box: torch.Tensor) -> torch.Tensor:
        """Convert native normalized ``[..., 4]`` cxcywh boxes to API pixels."""
        _require_last_dimension(box, 4, "box")
        center_x, center_y, width, height = box.unbind(dim=-1)
        xyxy = torch.stack(
            (
                center_x - width * 0.5,
                center_y - height * 0.5,
                center_x + width * 0.5,
                center_y + height * 0.5,
            ),
            dim=-1,
        )
        scale = box.new_tensor(
            [self.original_width, self.original_height, self.original_width, self.original_height]
        )
        return xyxy * scale

    def points_pixels_to_model(self, points: torch.Tensor) -> torch.Tensor:
        """Map original ``[..., 2]`` pixel points to square-model pixel space."""
        _require_last_dimension(points, 2, "points")
        scale = points.new_tensor(
            [self.model_size / self.original_width, self.model_size / self.original_height]
        )
        return points * scale

    def restore_mask_logits(self, mask_logits: torch.Tensor) -> torch.Tensor:
        """Resize ``[..., H, W]`` logits to original image size with bilinear sampling.

        The model commonly produces ``[B, Q, 288, 288]`` logits.  Flattening
        leading dimensions lets the same exact interpolation convention support
        a single candidate or a whole query batch without changing values.
        """
        if mask_logits.ndim < 2:
            raise ValueError("mask_logits must have at least two spatial dimensions")
        leading_shape = mask_logits.shape[:-2]
        flattened = mask_logits.reshape(-1, 1, *mask_logits.shape[-2:])
        restored = functional.interpolate(
            flattened,
            size=(self.original_height, self.original_width),
            mode="bilinear",
            align_corners=False,
        )
        return restored.reshape(*leading_shape, self.original_height, self.original_width)


@dataclass(frozen=True, slots=True)
class PreparedImage:
    """Decoded original image plus its native normalized tensor and geometry.

    ``tensor`` is CPU float32 with shape ``[1, 3, 1008, 1008]`` and range
    approximately ``[-1, 1]``.  The model runtime moves it to CUDA only when a
    bounded inference job starts, avoiding accidental GPU allocation in HTTP
    parsing code.
    """

    image: Image.Image
    tensor: torch.Tensor
    geometry: ImageGeometry


def decode_image_bytes(payload: bytes, *, max_pixels: int) -> Image.Image:
    """Decode an uploaded image into an eagerly-loaded RGB PIL image.

    Args:
        payload: Complete uploaded image bytes. URL/path loading is intentionally
            unsupported by this service.
        max_pixels: Inclusive image-pixel limit enforced after decoding headers.

    Raises:
        ImageDecodeError: If the bytes are empty, malformed, animated, oversized,
            or cannot form a finite RGB image.
    """
    if not payload:
        raise ImageDecodeError("uploaded image is empty")
    if max_pixels <= 0:
        raise ValueError("max_pixels must be positive")
    try:
        with Image.open(BytesIO(payload)) as opened:
            if getattr(opened, "n_frames", 1) != 1:
                raise ImageDecodeError("animated images are not supported")
            width, height = opened.size
            if width <= 0 or height <= 0:
                raise ImageDecodeError("decoded image has invalid dimensions")
            if width * height > max_pixels:
                raise ImageDecodeError(
                    f"image has {width * height} pixels; limit is {max_pixels}"
                )
            opened.load()
            return cast(Image.Image, opened.convert("RGB"))
    except (Image.DecompressionBombError, OSError, UnidentifiedImageError) as error:
        raise ImageDecodeError("uploaded bytes are not a supported image") from error


def prepare_image(image: Image.Image | np.ndarray | torch.Tensor) -> PreparedImage:
    """Apply the native SAM 3 CPU image preprocessing contract.

    The implementation follows the pinned upstream ``Sam3Processor`` sequence:
    uint8 conversion, square resize, float conversion with ``1/255`` scaling,
    then channelwise ``mean=std=0.5`` normalization.  A single central function
    makes this numerically testable before the model core is involved.
    """
    pil_image = _coerce_rgb_pil(image)
    geometry = ImageGeometry(original_width=pil_image.width, original_height=pil_image.height)
    transform = v2.Compose(
        [
            v2.ToDtype(torch.uint8, scale=True),
            v2.Resize(size=(geometry.model_size, geometry.model_size)),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )
    tensor = transform(v2.functional.to_image(pil_image)).unsqueeze(0)
    return PreparedImage(image=pil_image, tensor=tensor, geometry=geometry)


def _coerce_rgb_pil(image: Image.Image | np.ndarray | torch.Tensor) -> Image.Image:
    """Convert supported in-process representations to an RGB PIL image."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        try:
            return Image.fromarray(image).convert("RGB")
        except (TypeError, ValueError) as error:
            raise ImageDecodeError("NumPy value cannot be represented as an RGB image") from error
    if isinstance(image, torch.Tensor):
        array = image.detach().cpu().numpy()
        try:
            return Image.fromarray(array).convert("RGB")
        except (TypeError, ValueError) as error:
            raise ImageDecodeError("tensor cannot be represented as an RGB image") from error
    raise TypeError("image must be a PIL image, NumPy array, or torch tensor")


def _require_last_dimension(value: torch.Tensor, expected: int, name: str) -> None:
    """Raise an actionable error for malformed public geometry tensors."""
    if value.ndim == 0 or value.shape[-1] != expected:
        raise ValueError(f"{name} must have final dimension {expected}")
