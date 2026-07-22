"""Tests for explicit fixed native architecture/model build settings."""

from __future__ import annotations

import pytest

from sam3_api.model.config import NativeModelLoadConfig, NativeSam3Architecture


def test_native_architecture_matches_checkpoint_sensitive_defaults() -> None:
    """Native v1 dimensions remain visible and cannot silently drift."""
    architecture = NativeSam3Architecture()

    assert architecture.image_size == 1008
    assert architecture.patch_size == 14
    assert architecture.vision_depth == 32
    assert architecture.text_context_length == 32
    assert architecture.detector_queries == 200


def test_model_config_rejects_path_traversal_and_multi_gpu_device() -> None:
    """One GPU worker cannot be redirected to an arbitrary checkpoint/device."""
    with pytest.raises(ValueError, match="single local file"):
        NativeModelLoadConfig(checkpoint_filename="../sam3.pt")
    with pytest.raises(ValueError, match="one service worker"):
        NativeModelLoadConfig(device="cuda:1")
