"""Workspace-bounded labeling and annotation export for the GPU worker."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from PIL import Image

from sam3_api.errors import ErrorCode, Sam3ApiError

from .backend import ImageBackend
from .masks import Instance, Record, deduplicate, instances, tiles, visualize

_IMAGE_TYPES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def _key(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:20]


def _save(path: Path, data: bytes) -> None:
    """Publish a complete artifact even when a client cancels during a batch."""
    path.parent.mkdir(mode=0o700, exist_ok=True)
    if path.parent.is_symlink():
        raise ValueError("sam3-output must be a local directory")
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(data)
    Path(temp.name).replace(path)


def _labels(labels: list[str]) -> list[str]:
    clean = [label.strip() for label in labels]
    if not clean or any(not label.isprintable() or not 0 < len(label) <= 2048 for label in clean):
        raise ValueError("Use short, nonempty class names such as ['car', 'truck']")
    if len(set(clean)) != len(clean):
        raise ValueError("Each class name must occur once")
    return clean


class Labeler:
    """Run inference inside one workspace and return compact artifact references."""

    def __init__(self, workspace: Path, client: ImageBackend) -> None:
        """Keep the workspace fixed by the operator, independently of the MCP caller."""
        self.root = workspace.resolve()
        self.client = client
        self.out = self.root / "sam3-output"

    def _source(self, name: str, *, folder: bool = False) -> Path:
        if not self.root.is_dir():
            raise ValueError("Mount a dataset at /data to use file tools")
        relative = Path(name)
        if relative.is_absolute() or any(p.startswith(".") for p in relative.parts):
            raise ValueError(
                "Use a relative path inside SAM3_WORKSPACE without hidden folders or .."
            )
        path = self.root / relative
        if path.resolve() != path or path.is_relative_to(self.out):
            raise ValueError("Symlinks and sam3-output are not input paths")
        if folder:
            if not path.is_dir():
                raise ValueError(f"Folder not found: {name}")
        elif path.suffix.lower() not in _IMAGE_TYPES or not path.is_file():
            raise ValueError(f"Image not found or unsupported: {name}")
        return path

    def _files(self, folder: str) -> Iterator[str]:
        for directory, dirs, files in self._source(folder, folder=True).walk():
            dirs[:] = sorted(
                d
                for d in dirs
                if not d.startswith(".")
                and directory / d != self.out
                and not (directory / d).is_symlink()
            )
            for name in sorted(files):
                path = directory / name
                if (
                    not name.startswith(".")
                    and path.suffix.lower() in _IMAGE_TYPES
                    and path.is_file()
                    and not path.is_symlink()
                ):
                    yield path.relative_to(self.root).as_posix()

    def status(self, folder: str = "") -> dict[str, Any]:
        """Report service availability and optionally list a sample of a dataset."""
        info = self.client.status()
        info["workspace"] = str(self.root)
        info["workspace_available"] = self.root.is_dir()
        info["can_write"] = not self.out.is_symlink() and os.access(
            self.out if self.out.exists() else self.root, os.W_OK | os.X_OK
        )
        if folder:
            sample = []
            count = 0
            for count, path in enumerate(self._files(folder), start=1):
                if count <= 5:
                    sample.append(path)
            info.update(images=count, sample=sample)
        return info

    def _ready(self) -> dict[str, Any]:
        info = self.client.status()
        if not info["ready"]:
            raise Sam3ApiError(
                ErrorCode.MODEL_UNAVAILABLE, "Wait for /health/ready before labeling."
            )
        return info

    def _read(self, image: str, info: dict[str, Any]) -> tuple[bytes, Image.Image]:
        path = self._source(image)
        if path.stat().st_size > info["max_bytes"]:
            raise ValueError(f"Image exceeds {info['max_bytes']} bytes")
        raw = path.read_bytes()
        with Image.open(BytesIO(raw)) as source:
            if getattr(source, "n_frames", 1) != 1:
                raise ValueError("Use a single-frame image")
            if source.width * source.height > info["max_pixels"]:
                raise ValueError(f"Image exceeds {info['max_pixels']} pixels")
            return raw, source.convert("RGB")

    def _file(self, result: str) -> Path:
        if not re.fullmatch(r"(im|batch)-[a-f0-9]{20}", result):
            raise ValueError("Use the result ID returned by a labeling tool")
        path = self.out / f"{result}.json"
        if self.out.is_symlink() or path.is_symlink() or not path.is_file():
            raise ValueError("Unknown result ID in this workspace")
        return path

    def record(self, result: str) -> Record:
        """Load a single image result including masks without contacting the server."""
        if not result.startswith("im-"):
            raise ValueError("Use an im- result ID, e.g. from the batch sample")
        return Record.model_validate_json(self._file(result).read_bytes())

    def _store(self, result: str, record: Record) -> None:
        _save(self.out / f"{result}.json", record.model_dump_json().encode())

    def _segment(
        self, image: str, labels: list[str], threshold: float, tile_size: int, info: dict[str, Any]
    ) -> tuple[str, Record, bool]:
        image = Path(image).as_posix()
        raw, pixels = self._read(image, info)
        digest = hashlib.sha256(raw).hexdigest()
        settings = {
            "threshold": threshold,
            "tile_size": tile_size,
            "checkpoint": info["checkpoint"],
            "revision": info["revision"],
        }
        result = "im-" + _key([image, digest, labels, settings])
        if (self.out / f"{result}.json").exists():
            return result, self.record(result), True
        objects: list[Instance] = []
        for box in tiles(*pixels.size, tile_size):
            payload = raw
            if box != (0, 0, *pixels.size):
                buffer = BytesIO()
                pixels.crop(box).save(buffer, format="PNG")
                payload = buffer.getvalue()
            responses = self.client.concepts(payload, labels, threshold)
            for label, response in zip(labels, responses, strict=True):
                objects.extend(instances(response, label, box, pixels.size))
        record = Record(
            image=image,
            sha256=digest,
            width=pixels.width,
            height=pixels.height,
            objects=deduplicate(objects),
            labels=labels,
            settings=settings,
        )
        self._store(result, record)
        return result, record, False

    @staticmethod
    def _summary(result: str, record: Record) -> dict[str, Any]:
        return {
            "result": result,
            "image": record.image,
            "size": [record.width, record.height],
            "count": len(record.objects),
            "objects": [
                {"id": i, "label": obj.label, "score": round(obj.score, 4), "box": obj.box}
                for i, obj in enumerate(record.objects[:8], 1)
            ],
            "file": f"sam3-output/{result}.json",
        }

    def segment(
        self, image: str, labels: list[str], threshold: float = 0.5, tile_size: int = 0
    ) -> dict[str, Any]:
        """Segment one image, using one embedding per image or tile for all classes."""
        labels = _labels(labels)
        self._check_options(threshold, tile_size)
        result, record, cached = self._segment(image, labels, threshold, tile_size, self._ready())
        return {**self._summary(result, record), "cached": cached}

    @staticmethod
    def _check_options(threshold: float, tile_size: int) -> None:
        if not 0 <= threshold <= 1 or (tile_size and tile_size < 32):
            raise ValueError("Use threshold 0..1 and tile_size 0 or at least 32")

    def refine(
        self,
        image: str,
        label: str,
        points: list[list[int]],
        box: list[int],
        previous: str = "",
        object_id: int = 1,
    ) -> dict[str, Any]:
        """Add a box/click mask or replace one previous object in a new result."""
        label = _labels([label])[0]
        if not (box or points):
            raise ValueError("Give a box [x1,y1,x2,y2] or points [[x,y,1]]")
        info = self._ready()
        image = Path(image).as_posix()
        raw, pixels = self._read(image, info)
        w, h = pixels.size
        digest = hashlib.sha256(raw).hexdigest()
        prompt = {"mode": "interactive", "multimask_output": False}
        if box:
            if len(box) != 4 or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
                raise ValueError(f"Box must be xyxy inside {w}x{h}")
            prompt["positive_boxes"] = [{"xyxy": box}]
        if any(
            len(p) != 3 or not (0 <= p[0] < w and 0 <= p[1] < h and p[2] in (0, 1)) for p in points
        ):
            raise ValueError("Use original [x,y,1] foreground or [x,y,0] background points")
        prompt["points"] = [dict(x=x, y=y, label=v) for x, y, v in points]
        settings = {
            "checkpoint": info["checkpoint"],
            "revision": info["revision"],
            "box": box,
            "points": points,
            "previous": previous,
            "object_id": object_id,
        }
        if previous:
            record = self.record(previous)
            if record.image != image or record.sha256 != digest:
                raise ValueError("The previous mask belongs to a different image")
            if not 1 <= object_id <= len(record.objects):
                raise ValueError("Choose a valid 1-based object_id")
            old = record.objects[object_id - 1]
            if old.label != label:
                raise ValueError(f"Object {object_id} belongs to label {old.label}")
            prompt["previous_mask"] = {"rle": old.mask.model_dump(mode="json")}
            record.settings = settings
        else:
            record = Record(
                image=image,
                sha256=digest,
                width=w,
                height=h,
                labels=[label],
                objects=[],
                settings=settings,
            )
        response = self.client.predict(raw, prompt)
        best = max(
            instances(response, label, (0, 0, w, h), pixels.size),
            key=lambda obj: obj.score,
            default=None,
        )
        if best is None:
            raise ValueError("No usable mask. Try a tighter box or a foreground point.")
        if previous:
            record.objects[object_id - 1] = best
        else:
            record.objects.append(best)
        result = "im-" + _key(record.model_dump(mode="json"))
        self._store(result, record)
        return self._summary(result, record)

    def preview(self, result: str) -> Path:
        """Render masks on the exact original file, refusing stale image coordinates."""
        record = self.record(result)
        raw = self._source(record.image).read_bytes()
        if hashlib.sha256(raw).hexdigest() != record.sha256:
            raise ValueError("Image changed. Segment it again before previewing.")
        path = self.out / f"{result}.jpg"
        with Image.open(BytesIO(raw)) as image:
            _save(path, visualize(image.convert("RGB"), record))
        return path

    def batch(
        self,
        folder: str,
        labels: list[str],
        threshold: float = 0.5,
        tile_size: int = 0,
        limit: int = 0,
    ) -> dict[str, Any]:
        """Process a folder sequentially with resumable per-image results and a manifest."""
        labels = _labels(labels)
        self._check_options(threshold, tile_size)
        if limit < 0:
            raise ValueError("limit must be non-negative")
        info = self._ready()
        entries: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        counts: Counter[str] = Counter()
        cached = 0
        for image in self._files(folder):
            if limit and len(entries) + len(errors) >= limit:
                break
            try:
                key, record, hit = self._segment(image, labels, threshold, tile_size, info)
            except (OSError, ValueError, Image.DecompressionBombError, Sam3ApiError) as exc:
                if isinstance(exc, Sam3ApiError) and exc.code != ErrorCode.INVALID_REQUEST:
                    raise
                errors.append({"image": image, "error": str(exc)[:180]})
                continue
            cached += hit
            entries.append({"image": image, "result": key, "count": len(record.objects)})
            counts.update(obj.label for obj in record.objects)
        if not entries and not errors:
            raise ValueError("No images found. Check folder with sam3_status.")
        manifest = {"labels": labels, "entries": entries, "errors": errors}
        result = "batch-" + _key(manifest)
        _save(self.out / f"{result}.json", json.dumps(manifest, ensure_ascii=False).encode())
        return {
            "result": result,
            "processed": len(entries),
            "cached": cached,
            "empty": sum(item["count"] == 0 for item in entries),
            "failed": len(errors),
            "first_error": errors[0] if errors else None,
            "counts": dict(counts),
            "sample": entries[:3],
            "file": f"sam3-output/{result}.json",
        }

    def export(
        self, result: str, format: str = "coco", edits: tuple[str, ...] = ()
    ) -> dict[str, Any]:
        """Export a single result or completed batch without another GPU call."""
        from .exports import export_records

        if result.startswith("batch-"):
            manifest = json.loads(self._file(result).read_text())
            labels = manifest["labels"]
            keys = [entry["result"] for entry in manifest["entries"]]
            failed = len(manifest["errors"])
        else:
            labels = self.record(result).labels
            keys, failed = [result], 0
        if not keys:
            raise ValueError("Nothing to export. Check the manifest for failed inputs.")

        replacements = {}
        for edited in edits:
            record = self.record(edited)
            if record.labels != labels or record.image in replacements:
                raise ValueError("Use one edited result per image with the same classes")
            replacements[record.image] = edited

        def checked_records() -> Iterator[Record]:
            for key in keys:
                record = self.record(key)
                if record.image in replacements:
                    record = self.record(replacements.pop(record.image))
                source = self._source(record.image)
                if hashlib.sha256(source.read_bytes()).hexdigest() != record.sha256:
                    raise ValueError(f"Image changed. Re-run labeling for {record.image}")
                yield record
            if replacements:
                raise ValueError("An edited image is missing from the requested result")

        return {
            **export_records(self.out, labels, checked_records(), format),
            "failed_inputs": failed,
        }
