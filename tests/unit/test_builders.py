"""Static builder-policy tests that avoid constructing the 848M parameter graph."""

from __future__ import annotations

from pathlib import Path

import pytest

from sam3_api.model.assets import ModelAssetError
from sam3_api.model.builders import (
    _NONINTERACTIVE_SAM2_NECK_EXTRA_KEYS,
    NativeModelBuildError,
    build_native_image_model,
)
from sam3_api.model.config import NativeModelLoadConfig, NativeSam3Architecture


def test_noninteractive_profile_has_explicit_reference_extra_key_allowlist() -> None:
    """The known absent SAM2 FPN tensors are neither silently accepted nor wildcarded."""
    assert len(_NONINTERACTIVE_SAM2_NECK_EXTRA_KEYS) == 22
    assert all("sam2_convs" in key for key in _NONINTERACTIVE_SAM2_NECK_EXTRA_KEYS)


def test_builder_accepts_interactive_profile_and_rejects_architecture_variants() -> None:
    """Interactive mode reaches local asset validation before graph construction."""
    with pytest.raises(ModelAssetError, match="cannot read model asset lock"):
        build_native_image_model(
            NativeModelLoadConfig(enable_instance_interactivity=True),
            asset_lock_path=Path("missing.json"),
        )
    with pytest.raises(NativeModelBuildError, match="fixed native"):
        build_native_image_model(
            NativeModelLoadConfig(architecture=NativeSam3Architecture(detector_queries=201)),
            asset_lock_path=Path("missing.json"),
        )
