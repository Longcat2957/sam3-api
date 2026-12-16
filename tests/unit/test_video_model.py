"""Focused contracts for bounded native SAM 3 video model assembly."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
import torch
from torch import Tensor, nn

from sam3_api.model import video_model
from sam3_api.model.config import NativeModelLoadConfig, NativeSam3Architecture
from sam3_api.model.image import Sam3Image
from sam3_api.model.interactive import (
    StaticInteractiveSAM,
    build_static_interactive_image_sam,
    build_static_interactive_sam,
)
from sam3_api.model.tracker import TrackerMemoryCore, build_tracker_memory_core
from sam3_api.model.video_model import (
    NativeVideoModelBuildError,
    NativeVideoTrackerModel,
    VideoFrameBackboneFeatures,
    build_native_video_tracker_model,
    load_v1_video_tracker_state,
)


class _FakeBackbone(nn.Module):
    """Return a small dual-FPN mapping without constructing the native ViT."""

    def forward_image(self, image_tensor: Tensor) -> dict[str, object]:
        """Return detector and interactive feature maps on the input device."""
        batch_size = image_tensor.size(0)
        device = image_tensor.device
        detector_features = [torch.ones((batch_size, 2, 2, 2), device=device)]
        detector_positions = [torch.zeros((batch_size, 2, 2, 2), device=device)]
        interactive_features = [
            torch.ones((batch_size, 2, 8, 8), device=device),
            torch.ones((batch_size, 2, 4, 4), device=device),
            torch.ones((batch_size, 2, 2, 2), device=device),
        ]
        interactive_positions = [torch.zeros_like(feature) for feature in interactive_features]
        return {
            "vision_features": detector_features[-1],
            "vision_pos_enc": detector_positions,
            "backbone_fpn": detector_features,
            "sam2_backbone_out": {
                "vision_features": interactive_features[-1],
                "vision_pos_enc": interactive_positions,
                "backbone_fpn": interactive_features,
            },
        }


class _FakeDetector(nn.Module):
    """Minimal detector protocol implementation for wrapper-only CPU tests."""

    def __init__(self) -> None:
        """Register one parameter so the device contract remains meaningful."""
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.backbone = _FakeBackbone()

    @property
    def device(self) -> torch.device:
        """Expose the same device property used by the real detector shell."""
        return self.weight.device


class _FakeStaticSam(nn.Module):
    """Create exactly 148 prefix-compatible static-head keys for loader tests."""

    def __init__(self) -> None:
        """Register static-SAM keys under the tracker partition's expected prefix."""
        super().__init__()
        self.sam_prompt_encoder = nn.ParameterList(
            [nn.Parameter(torch.zeros(1)) for _ in range(148)]
        )


class _FakeTemporalCore(nn.Module):
    """Create exactly 161 temporal keys, with no-memory embedding ownership."""

    def __init__(self) -> None:
        """Register no_mem_embed plus 160 ordinary temporal parameters."""
        super().__init__()
        self.no_mem_embed = nn.Parameter(torch.zeros(1))
        self.temporal_parameters = nn.ParameterList(
            [nn.Parameter(torch.zeros(1)) for _ in range(160)]
        )


class _FakeTokenizer:
    """Offline tokenizer stand-in used only to test builder wiring."""

    @classmethod
    def from_model_directory(cls, _: Path) -> _FakeTokenizer:
        """Return a stand-in without opening model vocabulary files."""
        return cls()


class _FakeAssets:
    """Local asset-validation result stand-in for a synthetic checkpoint."""

    model_directory = Path(".")

    def path_for(self, _: str) -> Path:
        """Return a stable synthetic checkpoint path consumed by the patched reader."""
        return Path("synthetic-sam3.pt")


class _FakeManifest:
    """Asset manifest stand-in that keeps the builder's offline boundary intact."""

    @classmethod
    def load(cls, _: Path, *, checkpoint_filename: str) -> _FakeManifest:
        """Return one manifest without reading the filesystem."""
        return cls()

    def validate_directory(self, _: Path, **__: object) -> _FakeAssets:
        """Return synthetic, already-validated local assets."""
        return _FakeAssets()


def test_video_components_own_the_complete_non_overlapping_tracker_contract() -> None:
    """The production factories use 148 static and 161 temporal tracker tensors."""
    static_sam = build_static_interactive_sam()
    temporal_core = build_tracker_memory_core()

    static_keys = set(static_sam.state_dict())
    temporal_keys = set(temporal_core.state_dict())

    assert len(static_keys) == 148
    assert len(temporal_keys) == 161
    assert "no_mem_embed" not in static_keys
    assert "no_mem_embed" in temporal_keys
    assert not (static_keys & temporal_keys)


def test_video_loader_rejects_the_image_only_149_key_static_head() -> None:
    """Video cannot silently duplicate no_mem_embed from the image-only head."""
    with pytest.raises(NativeVideoModelBuildError, match="image-only"):
        load_v1_video_tracker_state(
            build_static_interactive_image_sam(),
            build_tracker_memory_core(),
            {},
        )


def test_builder_strict_loads_detector_and_both_tracker_partitions_with_mock_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Assembly exact-loads all components before placing the bounded wrapper on CPU."""
    checkpoint_detector = _FakeDetector()
    checkpoint_static = _FakeStaticSam()
    checkpoint_temporal = _FakeTemporalCore()
    checkpoint_state = {
        **{f"detector.{key}": value for key, value in checkpoint_detector.state_dict().items()},
        **{f"tracker.{key}": value for key, value in checkpoint_static.state_dict().items()},
        **{f"tracker.{key}": value for key, value in checkpoint_temporal.state_dict().items()},
    }

    monkeypatch.setattr(video_model, "ModelAssetManifest", _FakeManifest)
    monkeypatch.setattr(video_model, "NativeClipBpeTokenizer", _FakeTokenizer)
    monkeypatch.setattr(
        video_model,
        "_create_native_image_graph",
        lambda _config, _tokenizer: cast(Sam3Image, _FakeDetector()),
    )
    monkeypatch.setattr(
        video_model,
        "build_static_interactive_sam",
        lambda: cast(StaticInteractiveSAM, _FakeStaticSam()),
    )
    monkeypatch.setattr(
        video_model,
        "build_tracker_memory_core",
        lambda: cast(TrackerMemoryCore, _FakeTemporalCore()),
    )
    monkeypatch.setattr(video_model, "read_native_checkpoint", lambda _: checkpoint_state)

    built = build_native_video_tracker_model(
        NativeModelLoadConfig(
            device="cpu", checkpoint_filename="sam3.pt", verify_asset_hashes=False
        ),
        asset_lock_path=Path("synthetic.lock.json"),
    )

    assert built.config.enable_instance_interactivity is True
    assert built.detector_checkpoint_report.loaded_tensor_count == 1
    assert built.static_sam_checkpoint_report.loaded_tensor_count == 148
    assert built.temporal_memory_checkpoint_report.loaded_tensor_count == 161
    assert built.tracker_checkpoint_reports.loaded_tensor_count == 309
    assert built.model.device == torch.device("cpu")
    assert built.static_sam is built.model.static_sam
    assert built.temporal_core is built.model.temporal_core


def test_builder_rejects_architecture_variants_before_asset_or_graph_work() -> None:
    """The v1 video builder retains the same fixed architecture safety boundary."""
    with pytest.raises(NativeVideoModelBuildError, match="fixed native"):
        build_native_video_tracker_model(
            NativeModelLoadConfig(
                device="cpu",
                architecture=NativeSam3Architecture(detector_queries=201),
            )
        )


def test_wrapper_exposes_one_shared_dual_fpn_frame_pass_for_a_later_predictor() -> None:
    """Frame features preserve detector FPN and expose sequence-ready tracker tensors."""
    model = NativeVideoTrackerModel(
        detector=cast(Sam3Image, _FakeDetector()),
        static_sam=cast(StaticInteractiveSAM, _FakeDetector()),
        temporal_core=cast(TrackerMemoryCore, _FakeDetector()),
    ).eval()

    frame = model.encode_frame(torch.zeros((2, 3, 16, 16), dtype=torch.float32))
    feature_tokens, position_tokens = frame.as_tracker_tokens()

    assert isinstance(frame, VideoFrameBackboneFeatures)
    assert frame.feature_size == (2, 2)
    assert frame.image_embeddings.shape == (2, 2, 2, 2)
    assert tuple(feature_tokens.shape) == (4, 2, 2)
    assert tuple(position_tokens.shape) == (4, 2, 2)
    assert tuple(frame.raw_high_res_features[0].shape[-2:]) == (8, 8)
    assert frame.detector_backbone["sam2_backbone_out"] is not None
