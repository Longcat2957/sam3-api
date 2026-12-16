"""Project tiled predictions to the source image and build small review previews."""

from __future__ import annotations

from collections.abc import Iterator
from io import BytesIO
from typing import Self

import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as coco  # type: ignore[import-untyped]
from pydantic import BaseModel, model_validator

from sam3_api.api.contracts import CocoCompressedRleResponse, ImageSegmentationResult

type Box = tuple[int, int, int, int]


class Mask(CocoCompressedRleResponse):
    """Compressed COCO RLE in original image coordinates."""

    @model_validator(mode="after")
    def check_runs(self) -> Self:
        """Check signed COCO count deltas before passing local or API data to native code."""
        remaining = self.size[0] * self.size[1]
        if min(self.size) <= 0 or remaining > 0xFFFFFFFF:
            raise ValueError("Invalid mask dimensions")
        older = last = value = shift = runs = 0
        for char in self.counts:
            chunk = ord(char) - 48
            if not 0 <= chunk <= 63 or shift > 30:
                raise ValueError("Invalid COCO RLE encoding")
            value |= (chunk & 31) << shift
            shift += 5
            if chunk & 32:
                continue
            if chunk & 16:
                value -= 1 << shift
            if runs > 2:
                value += older
            if not 0 <= value <= remaining:
                raise ValueError("Invalid COCO RLE run length")
            remaining -= value
            older, last = last, value
            runs += 1
            value = shift = 0
        if shift or remaining:
            raise ValueError("Incomplete COCO RLE mask")
        return self


class Instance(BaseModel):
    """One nonempty object with a mask-derived, exclusive-end pixel box."""

    label: str
    score: float
    box: Box
    area: int
    mask: Mask


class Record(BaseModel):
    """Portable result independent of GPU sessions and temporary candidate IDs."""

    image: str
    sha256: str
    width: int
    height: int
    labels: list[str]
    objects: list[Instance]
    settings: dict[str, object]


def tiles(width: int, height: int, size: int) -> Iterator[Box]:
    """Cover every pixel with 25 percent overlap, including the last row and column."""
    if not size:
        yield (0, 0, width, height)
        return
    if size < 32:
        raise ValueError("tile_size must be 0 (whole image) or at least 32 pixels")

    def starts(length: int) -> list[int]:
        last = max(0, length - size)
        return [*range(0, last, size - size // 4), last]

    for y in starts(height):
        for x in starts(width):
            yield x, y, min(x + size, width), min(y + size, height)


def instances(
    result: ImageSegmentationResult, label: str, region: Box, size: tuple[int, int]
) -> Iterator[Instance]:
    """Discard empty masks and recover original image coordinates after tiling."""
    width, height = size
    x, y, right, bottom = region
    shape = (bottom - y, right - x)
    if (result.original_height, result.original_width) != shape:
        raise ValueError("Unexpected API image dimensions")
    for candidate in result.candidates:
        if candidate.mask.size != shape:
            raise ValueError("Unexpected API mask dimensions")
        rle = candidate.mask.model_dump(mode="json")
        full_mask = Mask.model_validate(rle)
        if region != (0, 0, width, height):
            mask = np.zeros((height, width), dtype=np.uint8, order="F")
            mask[y:bottom, x:right] = coco.decode(rle)
            rle = coco.encode(mask)
            rle["counts"] = rle["counts"].decode("ascii")
            full_mask = Mask.model_validate(rle)
        area = int(coco.area(rle))
        if area:
            left, top, w, h = map(int, coco.toBbox(rle))
            yield Instance(
                label=label,
                score=candidate.score,
                area=area,
                mask=full_mask,
                box=(left, top, left + w, top + h),
            )


def deduplicate(objects: list[Instance]) -> list[Instance]:
    """Suppress high-overlap masks only within the same label, preferring higher scores."""
    kept: list[Instance] = []
    for obj in sorted(objects, key=lambda item: -item.score):
        x, y, r, b = obj.box
        overlaps = [
            old.mask.model_dump(mode="json")
            for old in kept
            if old.label == obj.label
            and old.box[0] < r
            and old.box[2] > x
            and old.box[1] < b
            and old.box[3] > y
        ]
        if overlaps:
            iou = coco.iou([obj.mask.model_dump(mode="json")], overlaps, [0] * len(overlaps))
            if iou.max() >= 0.7:
                continue
        kept.append(obj)
    return kept


def visualize(image: Image.Image, record: Record) -> bytes:
    """Render a bounded JPEG. Object numbers match the refinement IDs."""
    if max(image.size) < 480:
        scale = 480 / max(image.size)
        image = image.resize((round(image.width * scale), round(image.height * scale)))
    else:
        image.thumbnail((896, 896))
    scale_x, scale_y = image.width / record.width, image.height / record.height
    colors = ("#12c5dd", "#fc913a", "#c8ea46", "#da83ff", "#ff526a")
    draw = ImageDraw.Draw(image)
    for index, obj in enumerate(record.objects, 1):
        color = colors[record.labels.index(obj.label) % len(colors)]
        mask = Image.fromarray(coco.decode(obj.mask.model_dump(mode="json")) * 84)
        image.paste(color, (0, 0, *image.size), mask.resize(image.size, Image.Resampling.NEAREST))
        x, y, right, bottom = obj.box
        left, top = int(x * scale_x), int(y * scale_y)
        draw.rectangle((left, top, right * scale_x, bottom * scale_y), outline=color, width=2)
        text = f"{index} {obj.label[:32]} {obj.score:.2f}"
        label_x = max(0, min(left, image.width - draw.textlength(text) - 3))
        draw.text(
            (label_x, max(0, top - 15)), text, fill="white", stroke_width=2, stroke_fill="black"
        )
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=85)
    return buffer.getvalue()
