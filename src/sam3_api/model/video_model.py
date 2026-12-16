# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from facebookresearch/sam3 at commit
# 46957e47805eaa273f4aa7bbbd25a88bca9108ce, especially
# sam3/model_builder.py and sam3/model/sam3_video_inference.py.
# Adapted code remains subject to the SAM License distributed with this service.

"""Strict assembly of the SAM 3.1 Object Multiplex and legacy SAM 3 graphs."""

from __future__ import annotations

import gc
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import torch
from torch import Tensor, nn

from sam3_api.constants import DEFAULT_CHECKPOINT_FILENAME, LEGACY_CHECKPOINT_FILENAME

from .assets import ModelAssetManifest, ValidatedModelAssets
from .builders import NativeModelBuildError, _configure_tf32, _create_native_image_graph
from .checkpoint import (
    CheckpointPartitionCounts,
    StateDictLoadReport,
    load_exact_module_state,
    partition_native_checkpoint,
    read_native_checkpoint,
    split_multiplex_tracker,
)
from .config import DEFAULT_NATIVE_ARCHITECTURE, NativeModelLoadConfig
from .core.data import NestedTensor
from .image import ImageBackboneOutput, Sam3Image
from .interactive import HighResolutionFeatures, StaticInteractiveSAM, build_static_interactive_sam
from .multiplex import MultiplexMemoryCore, PropagationGrid
from .tokenizer import NativeClipBpeTokenizer
from .tracker import (
    TrackerMemoryCore,
    build_tracker_memory_core,
    partition_v1_video_tracker_state,
)
from .vl_backbone import SAM3VLBackboneTri

__all__ = [
    "BuiltVideoTrackerModel",
    "NativeVideoModelBuildError",
    "NativeVideoTrackerModel",
    "VideoFrameBackboneFeatures",
    "VideoTrackerCheckpointReports",
    "build_native_video_tracker_model",
    "load_v1_video_tracker_state",
]


_STATIC_VIDEO_SAM_TENSOR_COUNT = 148
_TEMPORAL_MEMORY_TENSOR_COUNT = 161


class NativeVideoModelBuildError(NativeModelBuildError):
    """Raised when the local native video model cannot be assembled safely."""


@dataclass(frozen=True, slots=True)
class VideoTrackerCheckpointReports:
    """Exact-load reports for the two non-overlapping tracker components."""

    static_sam: StateDictLoadReport
    temporal_memory: StateDictLoadReport

    @property
    def loaded_tensor_count(self) -> int:
        """Return the complete tracker tensor count represented by these reports."""
        return self.static_sam.loaded_tensor_count + self.temporal_memory.loaded_tensor_count


@dataclass(frozen=True, slots=True)
class VideoFrameBackboneFeatures:
    """One frame's detector and interactive-FPN tensors before temporal conditioning.

    ``image_embeddings`` and ``image_positions`` are batch-first final
    interactive-FPN maps (normally ``[B, 256, 72, 72]``). SAM 3.1 additionally
    retains the propagation grid to encode all selected objects together.
    Legacy SAM 3 reuses the interactive features for temporal attention.

    ``detector_backbone`` retains the independently weighted detector FPN, so
    text grounding can reuse this same vision pass without a second ViT call.
    """

    detector_backbone: ImageBackboneOutput
    image_embeddings: Tensor
    image_positions: Tensor
    raw_high_res_features: HighResolutionFeatures
    feature_size: tuple[int, int]
    propagation: PropagationGrid | None = None

    def as_tracker_tokens(self) -> tuple[Tensor, Tensor]:
        """Return final interactive maps as ``[height*width, batch, channels]`` tokens."""
        features = self.image_embeddings.flatten(2).permute(2, 0, 1)
        positions = self.image_positions.flatten(2).permute(2, 0, 1)
        return features, positions


class NativeVideoTrackerModel(nn.Module):
    """Shared detector, interactive head and temporal core for video inference.

    The predictor owns the session state and selects the objects for each pass.
    """

    def __init__(
        self,
        *,
        detector: Sam3Image,
        static_sam: StaticInteractiveSAM,
        temporal_core: TrackerMemoryCore | MultiplexMemoryCore,
    ) -> None:
        """Register separately strict-loaded detector, SAM head, and memory modules."""
        super().__init__()
        self.detector = detector
        self.static_sam = static_sam
        self.temporal_core = temporal_core

    @property
    def device(self) -> torch.device:
        """Return the shared parameter device, rejecting partially moved components."""
        detector_parameter = next(self.detector.parameters(), None)
        if detector_parameter is None:
            raise RuntimeError("native video detector has no parameters")
        # Read the parameter directly rather than relying on Sam3Image's
        # cache: a parent ``nn.Module.to(...)`` moves children through _apply
        # and does not call an overridden child ``to`` method.
        detector_device = detector_parameter.device
        for name, module in (
            ("static_sam", self.static_sam),
            ("temporal_core", self.temporal_core),
        ):
            parameter = next(module.parameters(), None)
            if parameter is None:
                raise RuntimeError(f"native video {name} has no parameters")
            if parameter.device != detector_device:
                raise RuntimeError(
                    "native video model components are on different devices: "
                    f"detector={detector_device}, {name}={parameter.device}"
                )
        return detector_device

    def forward(self, image_tensor: Tensor) -> VideoFrameBackboneFeatures:
        """Alias :meth:`encode_frame` for ordinary ``nn.Module`` inference callers."""
        return self.encode_frame(image_tensor)

    def encode_frame(self, image_tensor: Tensor) -> VideoFrameBackboneFeatures:
        """Run the shared vision encoder once and expose detector/static-SAM FPN branches.

        This does not run the detector decoder, static SAM prompt decoder, or
        temporal cross-attention.  Those operations require caller-owned text
        prompts and a caller-owned temporal memory bank, respectively.
        """
        if image_tensor.ndim != 4 or image_tensor.shape[1] != 3:
            raise ValueError("video frame tensor must have shape [batch, 3, height, width]")
        if image_tensor.size(0) == 0:
            raise ValueError("video frame tensor batch must not be empty")
        if not image_tensor.is_floating_point():
            raise ValueError("video frame tensor must use a floating-point dtype")
        if image_tensor.device != self.device:
            raise ValueError("video frame tensor must be on the loaded model device")

        backbone = self.detector.backbone
        if isinstance(backbone, SAM3VLBackboneTri):
            raw_output = backbone.forward_prompt(image_tensor, video=True)
            return replace(
                self._coerce_frame_backbone_output(raw_output),
                propagation=PropagationGrid(*raw_output["propagation_grid"]),
            )
        raw_output = backbone.forward_image(image_tensor)
        return self._coerce_frame_backbone_output(raw_output)

    def encode_propagation(self, image: Tensor) -> tuple[PropagationGrid, HighResolutionFeatures]:
        """Skip detector and click features on ordinary SAM 3.1 tracking frames."""
        backbone = self.detector.backbone
        if not isinstance(backbone, SAM3VLBackboneTri):
            raise RuntimeError("multiplex tracking requires a tri-neck")
        output = backbone.forward_image(
            image, need_sam3_out=False, need_interactive_out=False, need_propagation_out=True
        )["sam2_backbone_out"]
        fine, middle, coarse = output["backbone_fpn"]
        grid = PropagationGrid(coarse.tensors, output["vision_pos_enc"][-1])
        return grid, (fine.tensors, middle.tensors)

    @staticmethod
    def _coerce_frame_backbone_output(
        raw_output: Mapping[str, object],
    ) -> VideoFrameBackboneFeatures:
        """Validate the dual-FPN contract emitted by the interactive detector graph."""
        vision_features = raw_output.get("vision_features")
        vision_positions = raw_output.get("vision_pos_enc")
        detector_fpn = raw_output.get("backbone_fpn")
        sam2_output = raw_output.get("sam2_backbone_out")
        if not isinstance(vision_features, Tensor):
            raise RuntimeError("video detector backbone output is missing vision_features")
        if not isinstance(vision_positions, list) or not all(
            isinstance(position, Tensor) for position in vision_positions
        ):
            raise RuntimeError("video detector backbone output is missing tensor vision_pos_enc")
        if not isinstance(detector_fpn, list) or not all(
            isinstance(feature, (Tensor, NestedTensor)) for feature in detector_fpn
        ):
            raise RuntimeError("video detector backbone output is missing tensor backbone_fpn")
        if not isinstance(sam2_output, Mapping):
            raise RuntimeError(
                "video detector has no interactive FPN branch; "
                "enable_instance_interactivity is required"
            )

        interactive_fpn = sam2_output.get("backbone_fpn")
        interactive_positions = sam2_output.get("vision_pos_enc")
        if not isinstance(interactive_fpn, list) or len(interactive_fpn) != 3:
            raise RuntimeError(
                "interactive FPN must contain stride-4, stride-2, and final stride-14 maps"
            )
        if not all(isinstance(feature, Tensor) for feature in interactive_fpn):
            raise RuntimeError("interactive FPN maps must be plain tensors")
        if not isinstance(interactive_positions, list) or len(interactive_positions) != 3:
            raise RuntimeError("interactive FPN must contain one positional map per feature map")
        if not all(isinstance(position, Tensor) for position in interactive_positions):
            raise RuntimeError("interactive FPN positional maps must be tensors")

        feature_s0, feature_s1, image_embeddings = cast(
            tuple[Tensor, Tensor, Tensor], tuple(interactive_fpn)
        )
        image_positions = cast(Tensor, interactive_positions[-1])
        if image_embeddings.ndim != 4 or image_positions.shape != image_embeddings.shape:
            raise RuntimeError(
                "interactive final feature and position maps must share "
                "[batch, channels, height, width]"
            )
        if image_embeddings.device != image_positions.device:
            raise RuntimeError("interactive final feature and position maps must share one device")
        if feature_s0.size(0) != image_embeddings.size(0) or feature_s1.size(
            0
        ) != image_embeddings.size(0):
            raise RuntimeError(
                "interactive FPN feature batches must match the final embedding batch"
            )

        detector_backbone: ImageBackboneOutput = {
            "vision_features": vision_features,
            "vision_pos_enc": cast(list[Tensor], vision_positions),
            "backbone_fpn": cast(list[Tensor | NestedTensor], detector_fpn),
            "sam2_backbone_out": dict(sam2_output),
        }
        return VideoFrameBackboneFeatures(
            detector_backbone=detector_backbone,
            image_embeddings=image_embeddings,
            image_positions=image_positions,
            raw_high_res_features=(feature_s0, feature_s1),
            feature_size=(int(image_embeddings.shape[-2]), int(image_embeddings.shape[-1])),
        )


@dataclass(frozen=True, slots=True)
class BuiltVideoTrackerModel:
    """Loaded video model plus only lightweight asset/checkpoint provenance.

    The full checkpoint mapping is released before this record is
    returned.  Component properties intentionally expose the same modules
    registered under ``model`` without duplicating ownership or state.
    """

    model: NativeVideoTrackerModel
    tokenizer: NativeClipBpeTokenizer
    assets: ValidatedModelAssets
    checkpoint_partition_counts: CheckpointPartitionCounts
    detector_checkpoint_report: StateDictLoadReport
    tracker_checkpoint_reports: VideoTrackerCheckpointReports
    config: NativeModelLoadConfig

    @property
    def detector(self) -> Sam3Image:
        """Return the text/geometry detector with its interactive FPN enabled."""
        return self.model.detector

    @property
    def static_sam(self) -> StaticInteractiveSAM:
        """Return the 148-key static video prompt/mask head."""
        return self.model.static_sam

    @property
    def temporal_core(self) -> TrackerMemoryCore | MultiplexMemoryCore:
        """Return the temporal memory component for the selected checkpoint."""
        return self.model.temporal_core

    @property
    def static_sam_checkpoint_report(self) -> StateDictLoadReport:
        """Return the exact-load report for the static video SAM head."""
        return self.tracker_checkpoint_reports.static_sam

    @property
    def temporal_memory_checkpoint_report(self) -> StateDictLoadReport:
        """Return the exact-load report for the temporal video-memory core."""
        return self.tracker_checkpoint_reports.temporal_memory


def build_native_video_tracker_model(
    config: NativeModelLoadConfig,
    *,
    asset_lock_path: Path = Path("models.lock.json"),
) -> BuiltVideoTrackerModel:
    """Build, strict-load, and place the local detector/static-SAM/tracker graph.

    Video execution always needs the independently weighted interactive FPN.
    Therefore this builder records an effective copy of ``config`` with
    ``enable_instance_interactivity=True``, even when a caller supplied the
    image-service default of ``False``.  It never attaches the image-only
    149-key head: video ``no_mem_embed`` belongs exclusively to the temporal
    core.
    """
    effective_config = _validate_and_make_video_config(config)
    manifest = ModelAssetManifest.load(
        asset_lock_path, checkpoint_filename=effective_config.checkpoint_filename
    )
    assets = manifest.validate_directory(
        effective_config.model_directory,
        verify_hashes=effective_config.verify_asset_hashes,
    )
    tokenizer = NativeClipBpeTokenizer.from_model_directory(assets.model_directory)
    detector = _create_native_image_graph(effective_config, tokenizer)
    temporal_core: MultiplexMemoryCore | TrackerMemoryCore
    if effective_config.multiplex:
        static_sam = build_static_interactive_sam(multiplex=True)
        temporal_core = MultiplexMemoryCore()
    else:
        static_sam = build_static_interactive_sam()
        temporal_core = build_tracker_memory_core()
    model = NativeVideoTrackerModel(
        detector=detector,
        static_sam=static_sam,
        temporal_core=temporal_core,
    )

    state = read_native_checkpoint(assets.path_for(effective_config.checkpoint_filename))
    partitions = partition_native_checkpoint(state)
    detector_report = load_exact_module_state(
        detector,
        partitions.detector,
        module_name="native SAM 3 video detector with interactive FPN",
    )
    if isinstance(temporal_core, MultiplexMemoryCore):
        head, temporal = split_multiplex_tracker(partitions.tracker)
        tracker_reports = VideoTrackerCheckpointReports(
            load_exact_module_state(static_sam, head, module_name="SAM 3.1 interactive"),
            load_exact_module_state(temporal_core, temporal, module_name="SAM 3.1 multiplex"),
        )
        del head, temporal
    else:
        tracker_reports = load_v1_video_tracker_state(static_sam, temporal_core, partitions.tracker)
    checkpoint_partition_counts = partitions.counts
    # The flat mapping and its partitions retain the complete CPU checkpoint.
    # All learned parameters have already been copied into their modules; only
    # lightweight reports/counts survive this point.
    del state
    del partitions
    gc.collect()

    _configure_tf32(effective_config.torch_device)
    model.to(effective_config.torch_device)
    model.eval()
    return BuiltVideoTrackerModel(
        model=model,
        tokenizer=tokenizer,
        assets=assets,
        checkpoint_partition_counts=checkpoint_partition_counts,
        detector_checkpoint_report=detector_report,
        tracker_checkpoint_reports=tracker_reports,
        config=effective_config,
    )


def load_v1_video_tracker_state(
    static_sam: StaticInteractiveSAM,
    temporal_core: TrackerMemoryCore,
    tracker_state: Mapping[str, Tensor],
) -> VideoTrackerCheckpointReports:
    """Partition and exact-load one prefix-stripped native ``tracker`` state mapping.

    This narrow helper is deliberately public so startup tests can validate the
    tracker split without constructing the 848M-parameter detector graph.  It
    accepts only the native video component types and rejects a static image
    head before any partial load can occur.
    """
    _validate_video_tracker_component_contract(static_sam, temporal_core)
    partitions = partition_v1_video_tracker_state(tracker_state)
    static_report = load_exact_module_state(
        static_sam,
        partitions.static_sam,
        module_name="native SAM 3 video static interactive head",
    )
    temporal_report = load_exact_module_state(
        temporal_core,
        partitions.temporal_memory,
        module_name="native SAM 3 video temporal memory core",
    )
    return VideoTrackerCheckpointReports(
        static_sam=static_report,
        temporal_memory=temporal_report,
    )


def _validate_and_make_video_config(config: NativeModelLoadConfig) -> NativeModelLoadConfig:
    """Apply the fixed model-device contract and force the required interactive FPN."""
    if config.architecture != DEFAULT_NATIVE_ARCHITECTURE:
        raise NativeVideoModelBuildError("only the fixed native SAM 3 architecture is supported")
    if config.checkpoint_filename not in (DEFAULT_CHECKPOINT_FILENAME, LEGACY_CHECKPOINT_FILENAME):
        raise NativeVideoModelBuildError(
            f"unsupported native checkpoint: {config.checkpoint_filename}"
        )
    if config.torch_device.type == "cuda" and not torch.cuda.is_available():
        raise NativeVideoModelBuildError(
            "CUDA model profile requested but torch.cuda.is_available() is false"
        )
    return replace(config, enable_instance_interactivity=True)


def _validate_video_tracker_component_contract(
    static_sam: StaticInteractiveSAM,
    temporal_core: TrackerMemoryCore,
) -> None:
    """Refuse a changed/mixed video tracker hierarchy before loading checkpoint tensors."""
    static_keys = static_sam.state_dict()
    temporal_keys = temporal_core.state_dict()
    if "no_mem_embed" in static_keys:
        raise NativeVideoModelBuildError(
            "video must use build_static_interactive_sam(), not the image-only static SAM head"
        )
    if len(static_keys) != _STATIC_VIDEO_SAM_TENSOR_COUNT:
        raise NativeVideoModelBuildError(
            "video static SAM head must own exactly "
            f"{_STATIC_VIDEO_SAM_TENSOR_COUNT} tracker tensors, got {len(static_keys)}"
        )
    if len(temporal_keys) != _TEMPORAL_MEMORY_TENSOR_COUNT:
        raise NativeVideoModelBuildError(
            "video temporal memory core must own exactly "
            f"{_TEMPORAL_MEMORY_TENSOR_COUNT} tracker tensors, got {len(temporal_keys)}"
        )
    if "no_mem_embed" not in temporal_keys:
        raise NativeVideoModelBuildError("video temporal memory core must own no_mem_embed")
    overlap = set(static_keys) & set(temporal_keys)
    if overlap:
        preview = ", ".join(sorted(overlap)[:3])
        raise NativeVideoModelBuildError(
            f"video static SAM and temporal memory state overlap: {preview}"
        )
