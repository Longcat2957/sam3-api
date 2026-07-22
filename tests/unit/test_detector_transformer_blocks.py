"""CPU smoke tests for the standalone SAM 3 detector transformer blocks."""

from __future__ import annotations

import re
from pathlib import Path

import torch

from sam3_api.model.core.decoder import (
    DecoupledTransformerDecoderLayerv2,
    SimpleRoPEAttention,
    TransformerDecoder,
    TransformerDecoderLayer,
    TransformerEncoderDecoupledCrossAttention,
)
from sam3_api.model.core.encoder import TransformerEncoderFusion, TransformerEncoderLayer
from sam3_api.model.core.geometry import Prompt, SequenceGeometryEncoder
from sam3_api.model.core.model_misc import MultiheadAttention
from sam3_api.model.core.position_encoding import PositionEmbeddingSine
from sam3_api.model.core.segmentation import PixelDecoder, UniversalSegmentationHead


def _detector_encoder_layer(d_model: int) -> TransformerEncoderLayer:
    """Build the batch-first fusion layer used by the SAM 3 image detector."""
    return TransformerEncoderLayer(
        activation="relu",
        cross_attention=MultiheadAttention(d_model, 2, batch_first=True),
        d_model=d_model,
        dim_feedforward=2 * d_model,
        dropout=0.0,
        pos_enc_at_attn=True,
        pos_enc_at_cross_attn_keys=False,
        pos_enc_at_cross_attn_queries=False,
        pre_norm=True,
        self_attention=MultiheadAttention(d_model, 2, batch_first=True),
    )


def test_detector_fusion_and_decoder_keep_native_shapes_and_keys() -> None:
    """Image/text fusion and box refinement work without the official sam3 package."""
    torch.manual_seed(4)
    d_model, batch_size = 8, 2
    fusion = TransformerEncoderFusion(
        layer=_detector_encoder_layer(d_model),
        num_layers=2,
        d_model=d_model,
        num_feature_levels=1,
        add_pooled_text_to_img_feat=True,
        pool_text_with_mask=True,
    ).eval()
    prompt = torch.randn(5, batch_size, d_model)
    fused = fusion(
        [torch.randn(batch_size, d_model, 2, 2)],
        prompt=prompt,
        src_pos=[torch.randn(batch_size, d_model, 2, 2)],
        prompt_key_padding_mask=torch.zeros(batch_size, 5, dtype=torch.bool),
    )

    assert fused["memory"] is not None
    assert fused["memory"].shape == (4, batch_size, d_model)
    assert fused["spatial_shapes"] is not None
    assert torch.equal(fused["spatial_shapes"], torch.tensor([[2, 2]]))

    decoder_layer = TransformerDecoderLayer(
        activation="relu",
        d_model=d_model,
        dim_feedforward=2 * d_model,
        dropout=0.0,
        cross_attention=MultiheadAttention(d_model, 2),
        n_heads=2,
        use_text_cross_attention=True,
    )
    decoder = TransformerDecoder(
        d_model=d_model,
        frozen=False,
        interaction_layer=None,
        layer=decoder_layer,
        num_layers=2,
        num_queries=3,
        return_intermediate=True,
        box_refine=True,
        dac=True,
        boxRPB="log",
        resolution=28,
        stride=14,
        presence_token=True,
    ).eval()
    hidden, boxes, presence, presence_features = decoder(
        decoder.query_embed.weight[:, None].expand(-1, batch_size, -1),
        fused["memory"],
        pos=fused["pos_embed"],
        valid_ratios=fused["valid_ratios"],
        spatial_shapes=fused["spatial_shapes"],
        memory_text=prompt,
        text_attention_mask=torch.zeros(batch_size, 5, dtype=torch.bool),
    )

    assert hidden.shape == (2, 6, batch_size, d_model)
    assert boxes.shape == (2, 6, batch_size, 4)
    assert presence is not None and presence.shape == (2, 1, batch_size)
    assert presence_features is not None and presence_features.shape == (1, batch_size, d_model)
    expected_keys = {
        "layers.0.cross_attn.in_proj_weight",
        "layers.0.ca_text.in_proj_weight",
        "bbox_embed.layers.0.weight",
        "query_embed.weight",
        "reference_points.weight",
        "boxRPB_embed_x.layers.0.weight",
        "boxRPB_embed_y.layers.1.bias",
        "presence_token.weight",
        "presence_token_head.layers.2.weight",
        "ref_point_head.layers.1.bias",
    }
    assert expected_keys <= set(decoder.state_dict())


def test_geometry_and_segmentation_blocks_return_detector_contracts() -> None:
    """Point/box prompts and mask heads preserve sequence and mask conventions."""
    d_model = 8
    prompt = Prompt(
        box_embeddings=torch.tensor([[[0.5, 0.5, 0.4, 0.4]]]),
        point_embeddings=torch.tensor([[[0.25, 0.75]]]),
    )
    geometry = SequenceGeometryEncoder(
        encode_boxes_as_points=False,
        points_direct_project=True,
        points_pool=False,
        points_pos_enc=True,
        boxes_direct_project=True,
        boxes_pool=False,
        boxes_pos_enc=True,
        d_model=d_model,
        pos_enc=PositionEmbeddingSine(d_model),
        num_layers=0,
        layer=_detector_encoder_layer(d_model),
        add_cls=True,
    ).eval()
    encoded, padding_mask = geometry(prompt, [torch.randn(4, 1, d_model)], [(2, 2)])

    assert encoded.shape == (3, 1, d_model)
    assert torch.equal(padding_mask, torch.zeros(1, 3, dtype=torch.bool))
    assert "points_direct_project.weight" in geometry.state_dict()
    assert "boxes_pos_enc_project.bias" in geometry.state_dict()

    # Text-only image grounding still initializes the geometry container so
    # the encoder can append its class token.  Empty point/box tensors must
    # therefore preserve their known embedding width rather than using an
    # ambiguous ``view(..., -1)``.
    empty_prompt = Prompt(
        box_embeddings=torch.empty((0, 1, 4)),
        point_embeddings=torch.empty((0, 1, 2)),
    )
    empty_encoded, empty_mask = geometry(
        empty_prompt,
        [torch.randn(4, 1, d_model)],
        [(2, 2)],
    )
    assert empty_encoded.shape == (1, 1, d_model)
    assert torch.equal(empty_mask, torch.zeros(1, 1, dtype=torch.bool))

    head = UniversalSegmentationHead(
        hidden_dim=d_model,
        upsampling_stages=1,
        pixel_decoder=PixelDecoder(d_model, 1),
        presence_head=True,
    ).eval()
    result = head(
        [torch.randn(2, d_model, 4, 4), torch.randn(2, d_model, 2, 2)],
        torch.randn(1, 2, 3, d_model),
        torch.tensor([0, 1]),
        encoder_hidden_states=torch.randn(4, 2, d_model),
        prompt=torch.randn(5, 2, d_model),
        prompt_mask=torch.zeros(2, 5, dtype=torch.bool),
    )

    assert result["pred_masks"].shape == (2, 3, 4, 4)
    assert result["semantic_seg"].shape == (2, 1, 4, 4)
    assert result["presence_logit"] is not None
    assert result["presence_logit"].shape == (2, 1)
    assert "pixel_decoder.conv_layers.0.weight" in head.state_dict()
    assert "instance_seg_head.weight" in head.state_dict()


def test_native_rope_and_decoupled_tracker_blocks_run_without_fa3() -> None:
    """The inference-safe multiplex attention path remains native PyTorch."""
    d_model = 8
    rope = SimpleRoPEAttention(d_model, 2, dropout_p=0.0, feat_sizes=(2, 2)).eval()
    attended = rope(
        torch.randn(1, 4, d_model), torch.randn(1, 4, d_model), torch.randn(1, 4, d_model)
    )
    assert attended.shape == (1, 4, d_model)

    layer = DecoupledTransformerDecoderLayerv2(
        activation="relu",
        d_model=d_model,
        num_heads=2,
        dim_feedforward=2 * d_model,
        dropout=0.0,
        pos_enc_at_attn=False,
        pos_enc_at_cross_attn_keys=True,
        pos_enc_at_cross_attn_queries=False,
        pre_norm=True,
        self_attention_rope=SimpleRoPEAttention(d_model, 2, 0.0, feat_sizes=(2, 2)),
        cross_attention_rope=SimpleRoPEAttention(d_model, 2, 0.0, feat_sizes=(2, 2)),
    )
    encoder = TransformerEncoderDecoupledCrossAttention(
        d_model=d_model,
        frozen=False,
        pos_enc_at_input=True,
        layer=layer,
        num_layers=1,
        batch_first=True,
        use_image_in_output=False,
    ).eval()
    output = encoder(
        torch.randn(4, 1, d_model),
        torch.randn(4, 1, d_model),
        torch.randn(4, 1, d_model),
        torch.randn(4, 1, d_model),
        image_pos=torch.randn(4, 1, d_model),
        src_pos=torch.randn(4, 1, d_model),
        memory_image_pos=torch.randn(4, 1, d_model),
        memory_pos=torch.randn(4, 1, d_model),
    )

    assert output["memory"].shape == (4, 1, d_model)
    assert output["pos_embed"].shape == (4, 1, d_model)
    assert "layers.0.self_attn_q_proj.weight" in encoder.state_dict()


def test_detector_blocks_do_not_import_the_official_sam3_package() -> None:
    """Standalone model files never import the upstream runtime package."""
    module_root = Path(__file__).parents[2] / "src" / "sam3_api" / "model" / "core"
    import_pattern = re.compile(r"^(?:from|import) sam3(?:\.|\s)", re.MULTILINE)

    for module_name in ("encoder.py", "decoder.py", "geometry.py", "segmentation.py"):
        assert import_pattern.search((module_root / module_name).read_text()) is None
