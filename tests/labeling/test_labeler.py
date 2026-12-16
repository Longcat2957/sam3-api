"""CPU-only tests for the image adapter, caching, coordinates, and annotation export."""

import json
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image
from pycocotools import mask as coco

from sam3_api.api.contracts import ImageSegmentationCandidateResponse, ImageSegmentationResult
from sam3_api.errors import ErrorCode, Sam3ApiError
from sam3_api.labeling.backend import ImageBackend
from sam3_api.labeling.labeler import Labeler
from sam3_api.labeling.masks import Mask, tiles


def _mask_response(pixels: np.ndarray) -> ImageSegmentationResult:
    encoded = coco.encode(np.asfortranarray(pixels, dtype=np.uint8))
    h, w = pixels.shape
    return ImageSegmentationResult(
        original_width=w,
        original_height=h,
        candidates=[
            ImageSegmentationCandidateResponse(
                score=0.9,
                box_xyxy=(0, 0, w, h),
                mask=Mask(size=(h, w), counts=encoded["counts"].decode()),
            )
        ],
    )


def test_api_closes_session_even_on_service_error() -> None:
    """Each multi-label source is uploaded once and always releases the GPU cache."""
    image = Mock()
    image.create_session.return_value.session_id = 57
    image.predict_session.side_effect = [
        _mask_response(np.ones((3, 4))),
        Sam3ApiError(ErrorCode.REQUEST_REJECTED, "queue full"),
    ]
    with pytest.raises(Sam3ApiError, match="queue full"):
        ImageBackend(image, Mock()).concepts(b"data", ["car", "truck"], 0.3)
    image.create_session.assert_called_once_with(b"data")
    assert [c.args[1].text for c in image.predict_session.call_args_list] == ["car", "truck"]
    image.delete_session.assert_called_once_with(57)


def test_mask_validation_before_native_decode() -> None:
    """Malformed or incomplete RLE must fail before invoking the native decoder."""
    for bad in ("o", "1", "5", "!", "110O"):
        with pytest.raises(ValueError, match="RLE"):
            Mask(size=(2, 2), counts=bad)
    rng = np.random.default_rng(42)
    for pixels in [np.ones((32, 32)), np.zeros((32, 32)), rng.integers(2, size=(81, 122))]:
        candidate = _mask_response(pixels).candidates[0]
        assert candidate.mask.size == pixels.shape


class _Client:
    """Detect bright pixels exactly so projected coordinates are independently testable."""

    def __init__(self) -> None:
        """Record inference work and the last interactive prompt."""
        self.calls = 0
        self.last_prompt = None

    def status(self):
        """Emulate a ready image worker."""
        return {
            "ready": True,
            "max_bytes": 100000,
            "max_pixels": 100000,
            "revision": "test",
            "checkpoint": "fixture.pt",
        }

    def predict(self, image, prompt):
        """Return one response for the thresholded source."""
        self.calls += 1
        self.last_prompt = prompt
        with Image.open(BytesIO(image)) as im:
            return _mask_response(np.asarray(im.convert("L")) > 128)

    def concepts(self, image, labels, threshold):
        """Return a separate copy for each class."""
        return [self.predict(image, {"text": name}) for name in labels]


def _image(path: Path) -> None:
    data = np.zeros((32, 56), dtype=np.uint8)
    data[10:20, 26:30] = 255
    Image.fromarray(data).save(path)


@pytest.fixture
def labeler(tmp_path: Path) -> Labeler:
    """Provide an isolated workspace with one source."""
    _image(tmp_path / "one.png")
    return Labeler(tmp_path, _Client())


def test_tiles_project_masks_and_deduplicate_within_class(labeler: Labeler) -> None:
    """An object entirely in an overlap survives once per class."""
    assert list(tiles(56, 32, 32)) == [(0, 0, 32, 32), (24, 0, 56, 32)]
    response = labeler.segment("one.png", ["a", "b"], tile_size=32)
    assert response["count"] == 2
    assert all(list(o["box"]) == [26, 10, 30, 20] for o in response["objects"])
    assert "mask" not in json.dumps(response)
    assert labeler.record(response["result"]).objects[0].area == 40
    assert labeler.preview(response["result"]).exists()


def test_resumable_batch_and_modified_input(labeler: Labeler) -> None:
    """Reuse completed files, preserve negatives, and isolate failures."""
    root = labeler.root
    Image.new("RGB", (32, 32)).save(root / "two.png")
    (root / "three.jpg").write_bytes(b"not a JPEG")
    sample = labeler.batch(".", ["a"], limit=1)
    assert sample["processed"] == 1
    first = labeler.batch(".", ["a"])
    assert (first["processed"], first["cached"], first["empty"], first["failed"]) == (2, 1, 1, 1)
    assert labeler.batch(".", ["a"])["cached"] == 2
    assert labeler.batch(".", ["a"], threshold=0.4)["cached"] == 0
    Image.new("RGB", (5, 5)).save(root / "one.png")
    assert labeler.batch(".", ["a"])["cached"] == 1
    with pytest.raises(ValueError, match="changed"):
        labeler.export(first["result"])
    assert not list(labeler.out.glob("coco-*"))


def test_refine_and_export_uses_portable_mask(labeler: Labeler) -> None:
    """Preserve sibling objects, coordinates, and label order across edits and exports."""
    labeler.segment("./one.png", ["person", "car"])
    batch = labeler.batch(".", ["person", "car"])
    assert batch["cached"] == 1
    old = batch["sample"][0]["result"]
    edit = labeler.refine("./one.png", "car", [[27, 15, 1]], [], old, 2)
    assert edit["count"] == 2 and edit["result"] != old
    prompt = labeler.client.last_prompt
    assert prompt["previous_mask"]["rle"]["size"] == [32, 56]
    assert prompt["mode"] == "interactive" and "text" not in prompt
    generated = labeler.export(batch["result"], edits=(edit["result"],))
    data = json.loads((labeler.root / generated["directory"] / "annotations.json").read_text())
    assert data["categories"] == [{"id": 1, "name": "person"}, {"id": 2, "name": "car"}]
    assert data["annotations"][1]["bbox"] == [26, 10, 4, 10]
    assert coco.decode(data["annotations"][0]["segmentation"]).sum() == 40
    for mode in ("yolo_detection", "yolo_segmentation"):
        output = labeler.root / labeler.export(edit["result"], mode)["directory"]
        rows = (output / "labels/one.txt").read_text().splitlines()
        assert (output / "classes.txt").read_text().splitlines() == ["person", "car"]
        assert len(rows) == 2 and rows[1].startswith("1 ")
        coords = np.array(rows[0].split()[1:], float)
        if mode == "yolo_detection":
            np.testing.assert_allclose(coords, [0.5, 15 / 32, 4 / 56, 10 / 32], atol=1e-7)
        else:
            assert coords.size >= 6 and (coords >= 0).all() and (coords <= 1).all()


def test_rejects_invalid_prompts_and_escaped_paths(labeler: Labeler) -> None:
    """Bad coordinates, traversal and symlinks never reach inference."""
    root = labeler.root
    (root / "link.png").symlink_to(root / "one.png")
    for name in ["../one.png", "/tmp/one.png", "link.png", "sam3-output/test.png"]:
        with pytest.raises(ValueError):
            labeler.segment(name, ["car"])
    for points, box in [([], []), ([[0, 0, 3]], []), ([], [0, 10, 5, 33])]:
        with pytest.raises(ValueError):
            labeler.refine("one.png", "car", points, box)
    with pytest.raises(ValueError):
        labeler.batch(".", ["car", "car"])
    with pytest.raises(ValueError):
        labeler.preview("../x")
    assert labeler.client.calls == 0


def test_lossy_export_requires_explicit_choice(labeler: Labeler) -> None:
    """COCO preserves holes. A YOLO polygon must never silently fill them."""
    pixels = np.full((20, 20), 255, dtype=np.uint8)
    pixels[8:12, 8:12] = 0
    Image.fromarray(pixels).save(labeler.root / "donut.png")
    result = labeler.segment("donut.png", ["ring"])["result"]
    with pytest.raises(ValueError, match="holes"):
        labeler.export(result, "yolo_segmentation")
    assert labeler.export(result)["objects"] == 1
