"""CPU contracts for the native SAM 3 v1 temporal-memory core."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from sam3_api.model.checkpoint import load_exact_module_state
from sam3_api.model.tracker import (
    TrackerMemoryBank,
    TrackerMemoryConfig,
    build_tracker_memory_core,
    partition_v1_video_tracker_state,
)


def _small_tracker_config() -> TrackerMemoryConfig:
    """Return a shape-equivalent 4 x 4 CPU configuration for focused tests."""
    return TrackerMemoryConfig(
        hidden_dim=8,
        memory_dim=4,
        num_maskmem=3,
        image_size=56,
        backbone_stride=14,
        memory_mask_interpolation_size=(64, 64),
        memory_fuser_layers=1,
        tracker_transformer_layers=1,
        tracker_transformer_feedforward_dim=16,
        max_cond_frames_in_attention=2,
        max_object_pointers_in_encoder=4,
    )


def test_default_temporal_core_has_the_161_native_video_tracker_keys() -> None:
    """The 148 static-SAM keys plus this core cover all 309 tracker tensors."""
    core = build_tracker_memory_core()
    keys = set(core.state_dict())

    assert len(keys) == 161
    assert {
        "mask_downsample.weight",
        "maskmem_backbone.mask_downsampler.encoder.0.weight",
        "maskmem_backbone.fuser.layers.1.gamma",
        "maskmem_backbone.out_proj.weight",
        "transformer.encoder.layers.0.self_attn.q_proj.weight",
        "transformer.encoder.layers.0.cross_attn_image.k_proj.weight",
        "transformer.encoder.layers.3.linear2.bias",
        "transformer.encoder.norm.weight",
        "maskmem_tpos_enc",
        "no_mem_embed",
        "no_mem_pos_enc",
        "no_obj_ptr",
        "no_obj_embed_spatial",
        "obj_ptr_proj.layers.2.weight",
        "obj_ptr_tpos_proj.bias",
    } <= keys
    assert not any(key.startswith("sam_prompt_encoder.") for key in keys)
    assert not any(key.startswith("sam_mask_decoder.") for key in keys)


def test_tracker_state_partition_is_non_overlapping_and_builder_ready() -> None:
    """Video loading gives no-memory embedding to temporal memory, not static SAM."""
    core = build_tracker_memory_core(_small_tracker_config())
    temporal = {key: value.detach().clone() for key, value in core.state_dict().items()}
    tracker_state = {
        **temporal,
        "sam_prompt_encoder.point_embeddings.0.weight": torch.zeros((1, 8)),
        "sam_mask_decoder.iou_token.weight": torch.zeros((1, 8)),
    }

    partitions = partition_v1_video_tracker_state(tracker_state)

    assert set(partitions.static_sam) == {
        "sam_prompt_encoder.point_embeddings.0.weight",
        "sam_mask_decoder.iou_token.weight",
    }
    assert set(partitions.temporal_memory) == set(temporal)
    assert "no_mem_embed" in partitions.temporal_memory
    assert not (set(partitions.static_sam) & set(partitions.temporal_memory))
    report = load_exact_module_state(
        core,
        partitions.temporal_memory,
        module_name="small native video tracker temporal core",
    )
    assert report.loaded_tensor_count == len(temporal)


def test_temporal_memory_encodes_a_frame_then_conditions_the_next_cpu_frame() -> None:
    """The typed frame/bank flow retains no HTTP or predictor state."""
    torch.manual_seed(12)
    config = _small_tracker_config()
    core = build_tracker_memory_core(config).eval()
    batch_size = 2
    height, width = config.feature_grid_size
    current_features = torch.randn(height * width, batch_size, config.hidden_dim)
    current_positions = torch.randn_like(current_features)

    with torch.inference_mode():
        core.no_mem_embed.fill_(0.25)
        initial = core.condition_current_features(
            frame_index=0,
            is_initial_conditioning_frame=True,
            current_vision_features=torch.zeros_like(current_features),
            current_vision_positions=current_positions,
            feature_size=(height, width),
            memory_bank=TrackerMemoryBank.empty(),
            num_frames=4,
        )
        assert initial.features.shape == (batch_size, config.hidden_dim, height, width)
        assert torch.allclose(initial.features, torch.full_like(initial.features, 0.25))
        assert initial.source_frame_indices == ()

        object_scores = torch.tensor([[1.0], [-1.0]])
        frame_zero = core.build_frame_output(
            frame_index=0,
            current_vision_features=current_features,
            feature_size=(height, width),
            predicted_mask_logits=torch.randn(batch_size, 1, config.image_size, config.image_size),
            sam_output_token=torch.randn(batch_size, config.hidden_dim),
            object_score_logits=object_scores,
            is_mask_from_points=True,
            iou_scores=torch.tensor([[0.8], [0.2]]),
        )
        assert frame_zero.mask_memory is not None
        assert frame_zero.mask_memory.features.shape == (
            batch_size,
            config.memory_dim,
            height,
            width,
        )
        assert frame_zero.mask_memory.position_encodings[0].shape == (
            batch_size,
            config.memory_dim,
            height,
            width,
        )
        assert torch.equal(frame_zero.object_pointer[1], core.no_obj_ptr[0])

        bank = TrackerMemoryBank.empty().with_frame(frame_zero, is_conditioning=True)
        conditioned = core.condition_current_features(
            frame_index=1,
            is_initial_conditioning_frame=False,
            current_vision_features=current_features,
            current_vision_positions=current_positions,
            feature_size=(height, width),
            memory_bank=bank,
            num_frames=4,
        )

    assert conditioned.features.shape == (batch_size, config.hidden_dim, height, width)
    assert conditioned.source_frame_indices == (0,)
    # A 8-channel object pointer is split into 2 memory-width (4-channel) tokens.
    assert conditioned.object_pointer_token_count == 2
    assert bool(torch.isfinite(conditioned.features).all())
    assert core.downsample_mask_prompt(torch.ones(batch_size, 1, 56, 56)).shape == (
        batch_size,
        1,
        14,
        14,
    )


def test_tracker_sources_do_not_import_the_official_runtime_package() -> None:
    """The temporal core remains self-contained after porting local primitives."""
    project_root = Path(__file__).resolve().parents[2]
    for module_name in ("memory.py", "tracker.py"):
        source = (project_root / "src" / "sam3_api" / "model" / module_name).read_text()
        assert "from sam3" not in source
        assert "import sam3" not in source


def test_video_tracker_partition_rejects_one_sided_state() -> None:
    """A future builder cannot silently start from an incomplete tracker state."""
    with pytest.raises(ValueError, match="static-SAM and temporal-memory"):
        partition_v1_video_tracker_state({"no_mem_embed": torch.zeros((1, 1, 8))})
