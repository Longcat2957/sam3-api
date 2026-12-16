"""Explicit assembly of the native SAM 3 image graph and local checkpoint.

This is the only production location that chooses SAM 3 module dimensions,
constructs their checkpoint-visible hierarchy, verifies local assets, and moves
the finished graph to CUDA.  There is no Hugging Face download, Hydra config,
or hidden global model initialization.
"""

from __future__ import annotations

import gc
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from sam3_api.constants import DEFAULT_CHECKPOINT_FILENAME, LEGACY_CHECKPOINT_FILENAME
from sam3_api.model.assets import ModelAssetManifest, ValidatedModelAssets
from sam3_api.model.checkpoint import (
    CheckpointPartitionCounts,
    StateDictLoadReport,
    load_exact_module_state,
    partition_native_checkpoint,
    read_native_checkpoint,
    split_multiplex_tracker,
)
from sam3_api.model.config import DEFAULT_NATIVE_ARCHITECTURE, NativeModelLoadConfig
from sam3_api.model.core.decoder import TransformerDecoder, TransformerDecoderLayer
from sam3_api.model.core.encoder import TransformerEncoderFusion, TransformerEncoderLayer
from sam3_api.model.core.geometry import SequenceGeometryEncoder
from sam3_api.model.core.model_misc import (
    MLP,
    DotProductScoring,
    MultiheadAttention,
    TransformerWrapper,
)
from sam3_api.model.core.position_encoding import PositionEmbeddingSine
from sam3_api.model.core.segmentation import PixelDecoder, UniversalSegmentationHead
from sam3_api.model.image import Sam3Image
from sam3_api.model.interactive import build_static_interactive_image_sam
from sam3_api.model.necks import Sam3DualViTDetNeck, Sam3TriViTDetNeck
from sam3_api.model.text_encoder import VETextEncoder
from sam3_api.model.tokenizer import NativeClipBpeTokenizer
from sam3_api.model.vision import ViT
from sam3_api.model.vl_backbone import SAM3VLBackbone, SAM3VLBackboneTri


class NativeModelBuildError(RuntimeError):
    """Raised when the local native image model cannot be assembled safely."""


_NONINTERACTIVE_SAM2_NECK_EXTRA_KEYS = (
    "backbone.vision_backbone.sam2_convs.0.conv_1x1.bias",
    "backbone.vision_backbone.sam2_convs.0.conv_1x1.weight",
    "backbone.vision_backbone.sam2_convs.0.conv_3x3.bias",
    "backbone.vision_backbone.sam2_convs.0.conv_3x3.weight",
    "backbone.vision_backbone.sam2_convs.0.dconv_2x2_0.bias",
    "backbone.vision_backbone.sam2_convs.0.dconv_2x2_0.weight",
    "backbone.vision_backbone.sam2_convs.0.dconv_2x2_1.bias",
    "backbone.vision_backbone.sam2_convs.0.dconv_2x2_1.weight",
    "backbone.vision_backbone.sam2_convs.1.conv_1x1.bias",
    "backbone.vision_backbone.sam2_convs.1.conv_1x1.weight",
    "backbone.vision_backbone.sam2_convs.1.conv_3x3.bias",
    "backbone.vision_backbone.sam2_convs.1.conv_3x3.weight",
    "backbone.vision_backbone.sam2_convs.1.dconv_2x2.bias",
    "backbone.vision_backbone.sam2_convs.1.dconv_2x2.weight",
    "backbone.vision_backbone.sam2_convs.2.conv_1x1.bias",
    "backbone.vision_backbone.sam2_convs.2.conv_1x1.weight",
    "backbone.vision_backbone.sam2_convs.2.conv_3x3.bias",
    "backbone.vision_backbone.sam2_convs.2.conv_3x3.weight",
    "backbone.vision_backbone.sam2_convs.3.conv_1x1.bias",
    "backbone.vision_backbone.sam2_convs.3.conv_1x1.weight",
    "backbone.vision_backbone.sam2_convs.3.conv_3x3.bias",
    "backbone.vision_backbone.sam2_convs.3.conv_3x3.weight",
)
"""Known detector tensors deliberately absent from the non-interactive FPN profile."""


_STATIC_INTERACTIVE_TRACKER_PREFIXES = (
    "sam_prompt_encoder.",
    "sam_mask_decoder.",
)
"""Tracker roots used by the static image prompt encoder and mask decoder."""


def _select_static_interactive_tracker_state(
    tracker_state: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    """Select the exact static-image tracker subset from one native checkpoint.

    The prompt/mask decoder contributes 148 tensors. The image-only path also
    needs no_mem_embed to match the reference tracker behavior before decoding
    an image with no temporal memory. All video-memory and tracking tensors
    remain deliberately excluded.
    """
    return {
        key: value
        for key, value in tracker_state.items()
        if key == "no_mem_embed"
        or any(key.startswith(prefix) for prefix in _STATIC_INTERACTIVE_TRACKER_PREFIXES)
    }


@dataclass(frozen=True, slots=True)
class BuiltImageModel:
    """A loaded native detector with its verified local asset/load provenance."""

    model: Sam3Image
    tokenizer: NativeClipBpeTokenizer
    assets: ValidatedModelAssets
    checkpoint_partition_counts: CheckpointPartitionCounts
    checkpoint_report: StateDictLoadReport
    interactive_checkpoint_report: StateDictLoadReport | None
    config: NativeModelLoadConfig


def build_native_image_model(
    config: NativeModelLoadConfig,
    *,
    asset_lock_path: Path = Path("models.lock.json"),
) -> BuiltImageModel:
    """Build, verify, strict-load, and place the text-grounding image graph.

    The checkpoint selects the detector neck. Interactive image workers
    also load the matching prompt and mask decoder and no-memory embedding.
    """
    if config.architecture != DEFAULT_NATIVE_ARCHITECTURE:
        raise NativeModelBuildError("only the fixed native SAM 3 architecture is supported")
    if config.checkpoint_filename not in (DEFAULT_CHECKPOINT_FILENAME, LEGACY_CHECKPOINT_FILENAME):
        raise NativeModelBuildError(f"unsupported native checkpoint: {config.checkpoint_filename}")
    if config.torch_device.type == "cuda" and not torch.cuda.is_available():
        raise NativeModelBuildError(
            "CUDA model profile requested but torch.cuda.is_available() is false"
        )

    manifest = ModelAssetManifest.load(
        asset_lock_path, checkpoint_filename=config.checkpoint_filename
    )
    assets = manifest.validate_directory(
        config.model_directory,
        verify_hashes=config.verify_asset_hashes,
    )
    tokenizer = NativeClipBpeTokenizer.from_model_directory(assets.model_directory)
    model = _create_native_image_graph(config, tokenizer)
    state = read_native_checkpoint(assets.path_for(config.checkpoint_filename))
    partitions = partition_native_checkpoint(state)
    report = load_exact_module_state(
        model,
        partitions.detector,
        module_name=(
            "native SAM 3 interactive image detector"
            if config.enable_instance_interactivity
            else "native SAM 3 non-interactive image detector"
        ),
        permitted_extra_keys=(
            ()
            if config.multiplex or config.enable_instance_interactivity
            else _NONINTERACTIVE_SAM2_NECK_EXTRA_KEYS
        ),
    )
    interactive_checkpoint_report: StateDictLoadReport | None = None
    if config.enable_instance_interactivity:
        interactive_sam = build_static_interactive_image_sam(multiplex=config.multiplex)
        if config.multiplex:
            head_state, video_state = split_multiplex_tracker(partitions.tracker)
            head_state["no_mem_embed"] = video_state["interactivity_no_mem_embed"]
            del video_state
        else:
            head_state = _select_static_interactive_tracker_state(partitions.tracker)
        interactive_checkpoint_report = load_exact_module_state(
            interactive_sam,
            head_state,
            module_name="native SAM 3 static image interactive head",
        )
        del head_state
        model.attach_static_interactive_sam(interactive_sam)
    checkpoint_partition_counts = partitions.counts
    # The state mapping owns several GB on CPU. Its two partitions
    # retain the same tensor objects, so both references must disappear before
    # moving the independently loaded module parameters to CUDA.  Keep only
    # count metadata for runtime diagnostics.
    del state
    del partitions
    gc.collect()
    _configure_tf32(config.torch_device)
    model.to(config.torch_device)
    model.eval()
    return BuiltImageModel(
        model=model,
        tokenizer=tokenizer,
        assets=assets,
        checkpoint_partition_counts=checkpoint_partition_counts,
        checkpoint_report=report,
        interactive_checkpoint_report=interactive_checkpoint_report,
        config=config,
    )


def _create_native_image_graph(
    config: NativeModelLoadConfig,
    tokenizer: NativeClipBpeTokenizer,
) -> Sam3Image:
    """Instantiate the exact detector module hierarchy before checkpoint loading."""
    architecture = config.architecture
    position_encoding = PositionEmbeddingSine(
        num_pos_feats=architecture.feature_width,
        normalize=True,
        scale=None,
        temperature=10_000,
        precompute_resolution=architecture.image_size,
    )
    vision = ViT(
        img_size=architecture.image_size,
        pretrain_img_size=336,
        patch_size=architecture.patch_size,
        embed_dim=architecture.vision_width,
        depth=architecture.vision_depth,
        num_heads=architecture.vision_heads,
        mlp_ratio=4.625,
        norm_layer="LayerNorm",
        drop_path_rate=0.1,
        qkv_bias=True,
        use_abs_pos=True,
        tile_abs_pos=True,
        global_att_blocks=(7, 15, 23, 31),
        rel_pos_blocks=(),
        use_rope=True,
        use_interp_rope=True,
        window_size=24,
        pretrain_use_cls_token=True,
        retain_cls_token=False,
        ln_pre=True,
        ln_post=False,
        return_interm_layers=False,
        bias_patch_embed=False,
        compile_mode=None,
        use_fa3=False,
        use_rope_real=False,
    )
    text_encoder = VETextEncoder(
        tokenizer=tokenizer,
        d_model=architecture.feature_width,
        width=architecture.text_width,
        heads=architecture.text_heads,
        layers=architecture.text_layers,
        context_length=architecture.text_context_length,
    )
    backbone: SAM3VLBackbone
    if config.multiplex:
        tri_neck = Sam3TriViTDetNeck(vision, position_encoding, architecture.feature_width)
        backbone = SAM3VLBackboneTri(visual=tri_neck, text=text_encoder, scalp=0)
    else:
        visual_neck = Sam3DualViTDetNeck(
            trunk=vision,
            position_encoding=position_encoding,
            d_model=architecture.feature_width,
            add_sam2_neck=config.enable_instance_interactivity,
        )
        backbone = SAM3VLBackbone(visual=visual_neck, text=text_encoder, scalp=1)
    transformer = _create_detector_transformer(architecture.feature_width, architecture.image_size)
    geometry_encoder = _create_geometry_encoder(architecture.feature_width)
    segmentation_head = _create_segmentation_head(
        architecture.feature_width, normalized_residual=not config.multiplex
    )
    scoring = _create_dot_product_scoring(architecture.feature_width)
    return Sam3Image(
        backbone=backbone,
        transformer=transformer,
        input_geometry_encoder=geometry_encoder,
        segmentation_head=segmentation_head,
        num_feature_levels=1,
        o2m_mask_predict=True,
        dot_prod_scoring=scoring,
        use_instance_query=False,
        multimask_output=True,
    )


def _create_detector_transformer(feature_width: int, image_size: int) -> TransformerWrapper:
    """Construct native six-layer fusion encoder and six-layer DETR decoder."""
    encoder_layer = TransformerEncoderLayer(
        activation="relu",
        d_model=feature_width,
        dim_feedforward=2048,
        dropout=0.1,
        pos_enc_at_attn=True,
        pos_enc_at_cross_attn_keys=False,
        pos_enc_at_cross_attn_queries=False,
        pre_norm=True,
        self_attention=MultiheadAttention(
            num_heads=8,
            dropout=0.1,
            embed_dim=feature_width,
            batch_first=True,
            use_fa3=False,
        ),
        cross_attention=MultiheadAttention(
            num_heads=8,
            dropout=0.1,
            embed_dim=feature_width,
            batch_first=True,
            use_fa3=False,
        ),
    )
    encoder = TransformerEncoderFusion(
        layer=encoder_layer,
        num_layers=6,
        d_model=feature_width,
        num_feature_levels=1,
        frozen=False,
        use_act_checkpoint=True,
        add_pooled_text_to_img_feat=False,
        pool_text_with_mask=True,
    )
    decoder_layer = TransformerDecoderLayer(
        activation="relu",
        d_model=feature_width,
        dim_feedforward=2048,
        dropout=0.1,
        cross_attention=MultiheadAttention(
            num_heads=8,
            dropout=0.1,
            embed_dim=feature_width,
            use_fa3=False,
        ),
        n_heads=8,
        use_text_cross_attention=True,
    )
    decoder = TransformerDecoder(
        layer=decoder_layer,
        num_layers=6,
        num_queries=200,
        return_intermediate=True,
        box_refine=True,
        num_o2m_queries=0,
        dac=True,
        boxRPB="log",
        d_model=feature_width,
        frozen=False,
        interaction_layer=None,
        dac_use_selfatt_ln=True,
        resolution=image_size,
        stride=14,
        use_act_checkpoint=True,
        presence_token=True,
    )
    return TransformerWrapper(encoder=encoder, decoder=decoder, d_model=feature_width)


def _create_geometry_encoder(feature_width: int) -> SequenceGeometryEncoder:
    """Construct the three-layer detector box/point prompt encoder."""
    position_encoding = PositionEmbeddingSine(
        num_pos_feats=feature_width,
        normalize=True,
        scale=None,
        temperature=10_000,
    )
    layer = TransformerEncoderLayer(
        activation="relu",
        d_model=feature_width,
        dim_feedforward=2048,
        dropout=0.1,
        pos_enc_at_attn=False,
        pre_norm=True,
        self_attention=MultiheadAttention(
            num_heads=8,
            dropout=0.1,
            embed_dim=feature_width,
            batch_first=False,
        ),
        pos_enc_at_cross_attn_queries=False,
        pos_enc_at_cross_attn_keys=True,
        cross_attention=MultiheadAttention(
            num_heads=8,
            dropout=0.1,
            embed_dim=feature_width,
            batch_first=False,
        ),
    )
    return SequenceGeometryEncoder(
        pos_enc=position_encoding,
        encode_boxes_as_points=False,
        points_direct_project=True,
        points_pool=True,
        points_pos_enc=True,
        boxes_direct_project=True,
        boxes_pool=True,
        boxes_pos_enc=True,
        d_model=feature_width,
        num_layers=3,
        layer=layer,
        use_act_ckpt=True,
        add_cls=True,
        add_post_encode_proj=True,
    )


def _create_segmentation_head(
    feature_width: int, *, normalized_residual: bool
) -> UniversalSegmentationHead:
    """Construct the native pixel upsampler and query-conditioned mask head."""
    pixel_decoder = PixelDecoder(
        num_upsampling_stages=3,
        interpolation_mode="nearest",
        hidden_dim=feature_width,
        compile_mode=None,
    )
    return UniversalSegmentationHead(
        hidden_dim=feature_width,
        upsampling_stages=3,
        aux_masks=False,
        presence_head=False,
        dot_product_scorer=None,
        act_ckpt=True,
        normalized_residual=normalized_residual,
        cross_attend_prompt=MultiheadAttention(
            num_heads=8,
            dropout=0,
            embed_dim=feature_width,
            use_fa3=False,
        ),
        pixel_decoder=pixel_decoder,
    )


def _create_dot_product_scoring(feature_width: int) -> DotProductScoring:
    """Construct detector query/prompt scoring without an external classifier."""
    prompt_mlp = MLP(
        input_dim=feature_width,
        hidden_dim=2048,
        output_dim=feature_width,
        num_layers=2,
        dropout=0.1,
        residual=True,
        out_norm=nn.LayerNorm(feature_width),
    )
    return DotProductScoring(d_model=feature_width, d_proj=feature_width, prompt_mlp=prompt_mlp)


def _configure_tf32(device: torch.device) -> None:
    """Enable Ampere-or-newer TF32 matmul/cudnn only for a CUDA model profile."""
    if device.type != "cuda":
        return
    properties = torch.cuda.get_device_properties(device)
    if properties.major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
