"""Safe native checkpoint parser and exact module-load tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from sam3_api.model.checkpoint import (
    CheckpointLoadError,
    load_exact_module_state,
    partition_native_checkpoint,
    read_native_checkpoint,
)


def test_native_checkpoint_reader_and_partition_accept_flat_tensor_mapping(tmp_path: Path) -> None:
    """Only direct detector/tracker tensor state survives safe deserialization."""
    checkpoint_path = tmp_path / "sam3.pt"
    torch.save(
        {
            "detector.linear.weight": torch.ones((1, 2)),
            "tracker.embed": torch.ones((2,)),
        },
        checkpoint_path,
    )

    partitions = partition_native_checkpoint(read_native_checkpoint(checkpoint_path))

    assert set(partitions.detector) == {"linear.weight"}
    assert set(partitions.tracker) == {"embed"}
    assert partitions.tensor_count == 2
    assert partitions.counts.detector_tensor_count == 1
    assert partitions.counts.tracker_tensor_count == 1
    assert partitions.counts.tensor_count == 2


def test_partition_rejects_unknown_prefix() -> None:
    """A changed checkpoint layout must not be silently ignored at startup."""
    with pytest.raises(CheckpointLoadError, match="unsupported state prefixes"):
        partition_native_checkpoint(
            {
                "detector.weight": torch.ones((1,)),
                "tracker.weight": torch.ones((1,)),
                "other.weight": torch.ones((1,)),
            }
        )


def test_exact_module_load_allows_only_explicit_profile_extra_key() -> None:
    """Profile-specific detector extras remain documented rather than implicit."""
    module = nn.Linear(2, 1)
    state = {
        "weight": torch.ones_like(module.weight),
        "bias": torch.zeros_like(module.bias),
        "sam2_only.weight": torch.ones((1,)),
    }

    report = load_exact_module_state(
        module,
        state,
        module_name="test-detector",
        permitted_extra_keys=("sam2_only.weight",),
    )

    assert report.loaded_tensor_count == 2
    assert report.permitted_extra_keys == ("sam2_only.weight",)
    assert module.weight.tolist() == [[1.0, 1.0]]


def test_exact_module_load_rejects_missing_shape_dtype_and_unexpected_tensors() -> None:
    """State drift stops startup before a partially initialized model is used."""
    module = nn.Linear(2, 1)
    with pytest.raises(CheckpointLoadError, match="missing"):
        load_exact_module_state(module, {"weight": torch.ones_like(module.weight)}, module_name="m")
    with pytest.raises(CheckpointLoadError, match="shape mismatch"):
        load_exact_module_state(
            module,
            {"weight": torch.ones((1, 3)), "bias": torch.zeros_like(module.bias)},
            module_name="m",
        )
    with pytest.raises(CheckpointLoadError, match="unexpected"):
        load_exact_module_state(
            module,
            {
                "weight": torch.ones_like(module.weight),
                "bias": torch.zeros_like(module.bias),
                "extra": torch.ones((1,)),
            },
            module_name="m",
        )
