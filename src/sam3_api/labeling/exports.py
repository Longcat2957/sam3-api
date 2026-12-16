"""Lossless COCO RLE, YOLO detection and single-contour YOLO segmentation."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import contourpy
import numpy as np
from pycocotools import mask as coco  # type: ignore[import-untyped]

from .masks import Instance, Record


def _polygon(obj: Instance, width: int, height: int) -> list[float]:
    """Trace the external contour at pixel edges with a closed background border."""
    left, top, right, bottom = obj.box
    cropped = coco.decode(obj.mask.model_dump(mode="json"))[top:bottom, left:right]
    contours = contourpy.contour_generator(z=np.pad(cropped, 1)).lines(0.5)
    if len(contours) != 1:
        raise ValueError("Mask has holes or disconnected parts. Use coco for lossless export.")
    points = np.asarray(contours[0])[:-1]
    # Keep corners without emitting every point on straight lines.
    edges = points - np.roll(points, 1, axis=0)
    corners = points[np.any(edges != np.roll(edges, -1, axis=0), axis=1)]
    coords = (corners + [left - 0.5, top - 0.5]) / [width, height]
    return [float(v) for v in coords.ravel()]


def _yolo(record: Record, categories: dict[str, int], segmentation: bool) -> Iterator[str]:
    for obj in record.objects:
        x, y, r, b = obj.box
        w, h = record.width, record.height
        coords = (
            _polygon(obj, w, h)
            if segmentation
            else [(x + r) / (2 * w), (y + b) / (2 * h), (r - x) / w, (b - y) / h]
        )
        yield str(categories[obj.label]) + " " + " ".join(f"{v:.8f}" for v in coords) + "\n"


def export_records(
    out: Path, labels: list[str], records: Iterable[Record], format: str
) -> dict[str, str | int]:
    """Stream large masks to disk and publish only after every record succeeds."""
    if format not in ("coco", "yolo_detection", "yolo_segmentation"):
        raise ValueError("format must be coco, yolo_detection or yolo_segmentation")
    categories = {name: i for i, name in enumerate(labels)}
    target = out / f"{format}-{uuid4().hex[:12]}"
    images: list[object] = []
    count = 0
    with TemporaryDirectory(dir=out) as tmp:
        directory = Path(tmp)
        if format == "coco":
            with (directory / "annotations.json").open("w", encoding="utf-8") as f:
                f.write('{"annotations":[')
                for i, record in enumerate(records, 1):
                    images.append(
                        {
                            "id": i,
                            "file_name": record.image,
                            "width": record.width,
                            "height": record.height,
                        }
                    )
                    for obj in record.objects:
                        if count:
                            f.write(",")
                        count += 1
                        x, y, r, b = obj.box
                        json.dump(
                            {
                                "id": count,
                                "image_id": i,
                                "category_id": categories[obj.label] + 1,
                                "area": obj.area,
                                "bbox": [x, y, r - x, b - y],
                                "iscrowd": 0,
                                "segmentation": obj.mask.model_dump(mode="json"),
                            },
                            f,
                        )
                f.write('],"images":')
                json.dump(images, f)
                f.write(',"categories":')
                json.dump([{"id": i + 1, "name": name} for name, i in categories.items()], f)
                f.write("}")
        else:
            (directory / "classes.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
            for record in records:
                images.append(record.image)
                path = (directory / "labels" / record.image).with_suffix(".txt")
                if path.exists():
                    raise ValueError("Two images share a YOLO label path. Rename one or use coco.")
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x", encoding="utf-8") as stream:
                    stream.writelines(_yolo(record, categories, format == "yolo_segmentation"))
                count += len(record.objects)
            (directory / "images.json").write_text(json.dumps(images), encoding="utf-8")
        directory.rename(target)
    return {
        "directory": target.relative_to(out.parent).as_posix(),
        "format": format,
        "images": len(images),
        "objects": count,
    }
