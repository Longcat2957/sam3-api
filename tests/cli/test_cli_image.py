"""GPU-free tests for local image CLI request construction and lifecycle ownership."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sam3_api import cli
from sam3_api.api.contracts import ImagePromptRequest, ImageSegmentationResult
from sam3_api.cli import EXIT_CUDA, EXIT_INFERENCE, EXIT_OK, EXIT_USAGE, main
from sam3_api.errors import ErrorCode, Sam3ApiError


class FakeImageAdapter:
    """Capture local CLI calls without importing/loading any native model."""

    def __init__(self, *, error: Exception | None = None) -> None:
        """Create a deterministic empty segmentation result and optional failure."""
        self.calls: list[tuple[bytes, ImagePromptRequest]] = []
        self.error = error
        self.result = ImageSegmentationResult(
            original_width=8,
            original_height=6,
            candidates=(),
        )

    def segment(self, image_bytes: bytes, request: ImagePromptRequest) -> ImageSegmentationResult:
        """Record one adapter request or expose its configured domain failure."""
        self.calls.append((image_bytes, request))
        if self.error is not None:
            raise self.error
        return self.result


class FakeImageLifecycle:
    """Small lifecycle fake proving the CLI owns normal start/close sequencing."""

    def __init__(self, adapter: FakeImageAdapter) -> None:
        """Retain the supplied adapter with observable lifecycle flags."""
        self.image_api_adapter = adapter
        self.started = False
        self.closed = False

    def start(self) -> None:
        """Record native-lifecycle startup without doing CUDA work."""
        self.started = True

    def close(self) -> None:
        """Record deterministic teardown after either success or failure."""
        self.closed = True


def _install_fake_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    adapter: FakeImageAdapter,
) -> FakeImageLifecycle:
    """Replace CUDA/lifecycle setup while retaining the real CLI command path."""
    lifecycle = FakeImageLifecycle(adapter)
    monkeypatch.setattr(cli, "_cuda_diagnostics", lambda: {"available": True})
    monkeypatch.setattr(cli, "_create_native_lifecycle", lambda _: lifecycle)
    return lifecycle


def test_image_segment_uses_shared_adapter_and_emits_one_json_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Detector prompts remain public-contract values until the adapter owns conversion."""
    source = tmp_path / "source.png"
    source.write_bytes(b"fake-local-image")
    adapter = FakeImageAdapter()
    lifecycle = _install_fake_lifecycle(monkeypatch, adapter)

    exit_code = main(
        [
            "image",
            "segment",
            str(source),
            "--text",
            "road sign",
            "--positive-box",
            "1,2,7,5",
            "--negative-box",
            "0,0,1,1",
            "--threshold",
            "0.35",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == EXIT_OK
    assert captured.err == ""
    assert json.loads(captured.out) == {
        "candidates": [],
        "original_height": 6,
        "original_width": 8,
    }
    assert lifecycle.started is True
    assert lifecycle.closed is True
    assert len(adapter.calls) == 1
    image_bytes, request = adapter.calls[0]
    assert image_bytes == b"fake-local-image"
    assert request.text == "road sign"
    assert request.positive_boxes[0].xyxy == (1.0, 2.0, 7.0, 5.0)
    assert request.negative_boxes[0].xyxy == (0.0, 0.0, 1.0, 1.0)
    assert request.confidence_threshold == 0.35


def test_image_interactive_preserves_click_order_and_static_sam_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Foreground/background flags, prior RLE, and multimask toggle map to one request."""
    source = tmp_path / "source.png"
    source.write_bytes(b"fake-local-image")
    prior_rle = tmp_path / "prior-rle.json"
    prior_rle.write_text('{"size":[6,8],"counts":"a"}', encoding="utf-8")
    adapter = FakeImageAdapter()
    lifecycle = _install_fake_lifecycle(monkeypatch, adapter)

    exit_code = main(
        [
            "image",
            "interactive",
            str(source),
            "--foreground-point",
            "1,2",
            "--background-point",
            "3,4",
            "--fg",
            "5,1",
            "--positive-box",
            "0,0,7,5",
            "--previous-rle",
            str(prior_rle),
            "--no-multimask",
            "--threshold",
            "0.8",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == EXIT_OK
    assert captured.err == ""
    assert json.loads(captured.out)["candidates"] == []
    assert lifecycle.started is True
    assert lifecycle.closed is True
    _, request = adapter.calls[0]
    assert tuple((point.x, point.y, point.label) for point in request.points) == (
        (1.0, 2.0, 1),
        (3.0, 4.0, 0),
        (5.0, 1.0, 1),
    )
    assert request.positive_boxes[0].xyxy == (0.0, 0.0, 7.0, 5.0)
    assert request.previous_mask is not None
    assert request.previous_mask.rle is not None
    assert request.previous_mask.rle.size == (6, 8)
    assert request.previous_mask.rle.counts == "a"
    assert request.mode == "interactive"
    assert request.multimask_output is False
    assert request.confidence_threshold == 0.8


def test_image_commands_reject_missing_local_source_before_lifecycle_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A nonexistent local source produces diagnostics only, with no JSON or GPU startup."""
    adapter = FakeImageAdapter()
    lifecycle = _install_fake_lifecycle(monkeypatch, adapter)

    exit_code = main(["image", "segment", str(tmp_path / "missing.png"), "--text", "cat"])

    captured = capsys.readouterr()
    assert exit_code == EXIT_USAGE
    assert captured.out == ""
    assert "source image does not exist" in captured.err
    assert lifecycle.started is False
    assert lifecycle.closed is False


def test_image_command_maps_domain_failure_to_inference_exit_and_closes_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Application errors stay on stderr and preserve a stable nonzero CLI outcome."""
    source = tmp_path / "source.png"
    source.write_bytes(b"fake-local-image")
    adapter = FakeImageAdapter(
        error=Sam3ApiError(
            code=ErrorCode.REQUEST_REJECTED,
            message="GPU request queue is full",
            retryable=True,
        )
    )
    lifecycle = _install_fake_lifecycle(monkeypatch, adapter)

    exit_code = main(["image", "segment", str(source), "--text", "cat"])

    captured = capsys.readouterr()
    assert exit_code == EXIT_INFERENCE
    assert captured.out == ""
    assert "request_rejected: GPU request queue is full" in captured.err
    assert lifecycle.started is True
    assert lifecycle.closed is True


def test_image_command_requires_cuda_before_lifecycle_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A CPU-only host gets the existing CUDA-specific stable exit code."""
    source = tmp_path / "source.png"
    source.write_bytes(b"fake-local-image")
    adapter = FakeImageAdapter()
    lifecycle = FakeImageLifecycle(adapter)
    monkeypatch.setattr(cli, "_cuda_diagnostics", lambda: {"available": False})
    monkeypatch.setattr(cli, "_create_native_lifecycle", lambda _: lifecycle)

    exit_code = main(["image", "segment", str(source), "--text", "cat"])

    captured = capsys.readouterr()
    assert exit_code == EXIT_CUDA
    assert captured.out == ""
    assert "CUDA is unavailable" in captured.err
    assert lifecycle.started is False
    assert lifecycle.closed is False


def test_image_interactive_requires_at_least_one_static_sam_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The explicit command rejects only a fully empty static-SAM prompt."""
    source = tmp_path / "source.png"
    source.write_bytes(b"fake-local-image")
    adapter = FakeImageAdapter()
    lifecycle = _install_fake_lifecycle(monkeypatch, adapter)

    exit_code = main(["image", "interactive", str(source)])

    captured = capsys.readouterr()
    assert exit_code == EXIT_USAGE
    assert captured.out == ""
    assert "requires a point, --positive-box, or --previous-rle" in captured.err
    assert lifecycle.started is False
    assert lifecycle.closed is False
