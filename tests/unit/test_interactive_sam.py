"""Native static SAM prompt-head checkpoint and CPU execution checks."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from sam3_api.model.checkpoint import (
    load_exact_module_state,
    partition_native_checkpoint,
    split_multiplex_tracker,
)
from sam3_api.model.interactive import (
    build_static_interactive_image_sam,
    build_static_interactive_sam,
)


def test_static_interactive_head_exact_loads_tracker_subset_and_runs_cpu_prompts() -> None:
    """Load all native static-SAM tensors then exercise point, box, and prior-mask prompts."""
    project_root = Path(__file__).resolve().parents[2]
    checkpoint_path = project_root / "huggingface_facebook_sam3" / "sam3.1_multiplex.pt"
    if not checkpoint_path.is_file():
        pytest.skip("local SAM 3.1 checkpoint is not installed")
    model = build_static_interactive_sam(
        multiplex=True,
        image_embedding_size=(4, 4),
        input_image_size=(56, 56),
    )
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    tracker_static_head, _ = split_multiplex_tracker(
        partition_native_checkpoint(checkpoint).tracker
    )

    assert set(model.state_dict()) == set(tracker_static_head)
    report = load_exact_module_state(
        model,
        tracker_static_head,
        module_name="native static interactive SAM head",
    )
    assert report.loaded_tensor_count == 148

    model.eval()
    torch.manual_seed(9)
    with torch.inference_mode():
        image_embeddings = torch.randn(1, 256, 4, 4)
        raw_high_res_features = (
            torch.randn(1, 256, 16, 16),
            torch.randn(1, 256, 8, 8),
        )
        output = model(
            image_embeddings,
            points=(
                torch.tensor([[[9.0, 8.0]], [[17.0, 23.0]]]),
                torch.tensor([[1], [0]]),
            ),
            boxes=torch.tensor(
                [
                    [2.0, 3.0, 31.0, 32.0],
                    [10.0, 7.0, 44.0, 45.0],
                ]
            ),
            previous_mask_logits=torch.randn(2, 1, 56, 56),
            high_res_features=model.project_high_res_features(raw_high_res_features),
            multimask_output=True,
        )

    assert output.low_res_masks.shape == (2, 3, 16, 16)
    assert output.iou_predictions.shape == (2, 3)
    assert output.mask_tokens.shape == (2, 3, 256)
    assert output.object_score_logits.shape == (2, 1)
    assert bool(torch.isfinite(output.low_res_masks).all())


def test_static_image_adapter_exact_loads_no_memory_embedding_too() -> None:
    """The static image profile keeps its one required non-head tracker tensor explicit."""
    project_root = Path(__file__).resolve().parents[2]
    checkpoint_path = project_root / "huggingface_facebook_sam3" / "sam3.1_multiplex.pt"
    if not checkpoint_path.is_file():
        pytest.skip("local SAM 3.1 checkpoint is not installed")
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    static_image_state, temporal = split_multiplex_tracker(
        partition_native_checkpoint(checkpoint).tracker
    )
    static_image_state["no_mem_embed"] = temporal["interactivity_no_mem_embed"]
    model = build_static_interactive_image_sam(
        multiplex=True,
        image_embedding_size=(4, 4),
        input_image_size=(56, 56),
    )

    assert set(model.state_dict()) == set(static_image_state)
    assert len(static_image_state) == 149
    assert "no_mem_embed" in static_image_state
    report = load_exact_module_state(
        model,
        static_image_state,
        module_name="native static interactive image SAM head",
    )

    assert report.loaded_tensor_count == 149
