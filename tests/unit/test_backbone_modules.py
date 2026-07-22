"""Small CPU smoke tests for the reconstructed SAM 3 visual/language backbone."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from sam3_api.model.core.data import NestedTensor
from sam3_api.model.core.position_encoding import PositionEmbeddingSine
from sam3_api.model.necks import Sam3DualViTDetNeck, Sam3TriViTDetNeck
from sam3_api.model.text_encoder import VETextEncoder
from sam3_api.model.vision import ViT
from sam3_api.model.vl_backbone import SAM3VLBackbone, SAM3VLBackboneTri


class _TinyTrunk(nn.Module):
    """A one-level FPN trunk that makes neck/combiner tests inexpensive."""

    channel_list: list[int] = [8]

    def forward(self, tensor_list: Tensor | NestedTensor) -> list[Tensor | NestedTensor]:
        """Return the supplied tensor as its only feature level."""
        if isinstance(tensor_list, NestedTensor):
            return [tensor_list]
        return [tensor_list]


def _fake_tokenizer(texts: Sequence[str], *, context_length: int) -> Tensor:
    """Return a deterministic BOS/text/EOT/padding layout for text smoke tests."""
    tokens = torch.zeros((len(texts), context_length), dtype=torch.long)
    tokens[:, 0] = 49406
    tokens[:, 1] = 49407
    return tokens


def _tiny_text_encoder() -> VETextEncoder:
    """Build a minimal VE text encoder with the native parameter hierarchy."""
    encoder = VETextEncoder(
        d_model=8,
        tokenizer=_fake_tokenizer,
        width=16,
        heads=4,
        layers=1,
        context_length=4,
        use_act_checkpoint=False,
    )
    with torch.no_grad():
        encoder.encoder.positional_embedding.zero_()
    return encoder


def test_vit_small_forward_preserves_native_state_layout() -> None:
    """A small ViT uses the checkpoint-compatible names and emits a spatial feature map."""
    model = ViT(
        img_size=16,
        patch_size=4,
        embed_dim=16,
        depth=1,
        num_heads=4,
        mlp_ratio=2.0,
        rel_pos_blocks=(),
        window_size=2,
        global_att_blocks=(0,),
        use_rope=True,
        rope_pt_size=2,
        use_interp_rope=True,
        pretrain_img_size=16,
        pretrain_use_cls_token=True,
        retain_cls_token=False,
        use_act_checkpoint=False,
    ).eval()
    state_keys = set(model.state_dict())

    assert {
        "patch_embed.proj.weight",
        "pos_embed",
        "blocks.0.attn.qkv.weight",
        "blocks.0.attn.proj.weight",
        "blocks.0.attn.freqs_cis",
        "blocks.0.mlp.fc1.weight",
        "blocks.0.mlp.fc2.weight",
    } <= state_keys
    assert "class_embedding" not in state_keys

    image = torch.randn(1, 3, 16, 16)
    mask = torch.zeros(1, 16, 16, dtype=torch.bool)
    mask[:, -1, -1] = True
    with torch.inference_mode():
        outputs = model(NestedTensor(image, mask))

    assert len(outputs) == 1
    assert isinstance(outputs[0], NestedTensor)
    assert outputs[0].tensors.shape == (1, 16, 4, 4)
    assert outputs[0].mask is not None
    assert outputs[0].mask.shape == (1, 4, 4)


def test_dual_neck_and_text_encoder_emit_expected_shapes_and_names() -> None:
    """The two independently weighted FPNs and VE text output use SAM 3 conventions."""
    neck = Sam3DualViTDetNeck(
        trunk=_TinyTrunk(),
        position_encoding=PositionEmbeddingSine(num_pos_feats=8),
        d_model=8,
        add_sam2_neck=True,
    ).eval()
    with torch.inference_mode():
        sam3_features, sam3_positions, sam2_features, sam2_positions = neck(torch.randn(1, 8, 4, 4))

    assert [feature.shape for feature in sam3_features] == [
        (1, 8, 16, 16),
        (1, 8, 8, 8),
        (1, 8, 4, 4),
        (1, 8, 2, 2),
    ]
    assert [position.shape for position in sam3_positions] == [
        feature.shape for feature in sam3_features
    ]
    assert sam2_features is not None
    assert sam2_positions is not None
    assert [feature.shape for feature in sam2_features] == [
        feature.shape for feature in sam3_features
    ]
    neck_keys = set(neck.state_dict())
    assert {
        "convs.0.dconv_2x2_0.weight",
        "convs.0.dconv_2x2_1.weight",
        "convs.3.conv_3x3.weight",
        "sam2_convs.0.conv_1x1.weight",
    } <= neck_keys

    text_encoder = _tiny_text_encoder().eval()
    with torch.inference_mode():
        text_mask, text_memory, text_embeds = text_encoder(["a red object"], device="cpu")

    assert text_mask.shape == (1, 4)
    assert text_mask.tolist() == [[False, False, True, True]]
    assert text_memory.shape == (4, 1, 8)
    assert text_embeds.shape == (4, 1, 16)
    text_keys = set(text_encoder.state_dict())
    assert {
        "encoder.token_embedding.weight",
        "encoder.positional_embedding",
        "encoder.transformer.resblocks.0.attn.in_proj_weight",
        "encoder.transformer.resblocks.0.mlp.c_fc.weight",
        "resizer.weight",
    } <= text_keys


def test_vl_combiners_keep_dual_and_tri_head_output_contracts() -> None:
    """Dual and tri wrappers present FPN/text features under detector-facing keys."""
    position_encoding = PositionEmbeddingSine(num_pos_feats=8)
    dual = Sam3DualViTDetNeck(
        trunk=_TinyTrunk(),
        position_encoding=position_encoding,
        d_model=8,
        scale_factors=(1.0, 0.5),
        add_sam2_neck=True,
    )
    backbone = SAM3VLBackbone(dual, _tiny_text_encoder(), scalp=1).eval()
    with torch.inference_mode():
        output = backbone(
            torch.randn(1, 8, 4, 4),
            captions=["foreground"],
            additional_text=["background"],
        )

    assert output["vision_features"].shape == (1, 8, 4, 4)
    assert len(output["backbone_fpn"]) == 1
    assert output["sam2_backbone_out"] is not None
    assert output["language_features"].shape == (4, 1, 8)
    assert output["additional_text_features"].shape == (4, 1, 8)

    tri = Sam3TriViTDetNeck(
        trunk=_TinyTrunk(),
        position_encoding=position_encoding,
        d_model=8,
        scale_factors=(1.0,),
    )
    tri_backbone = SAM3VLBackboneTri(tri, _tiny_text_encoder()).eval()
    with torch.inference_mode():
        tri_output = tri_backbone.forward_image(torch.randn(1, 8, 4, 4))

    assert tri_output["vision_features"].shape == (1, 8, 4, 4)
    assert tri_output["interactive"]["vision_features"].shape == (1, 8, 4, 4)
    assert tri_output["sam2_backbone_out"]["vision_features"].shape == (1, 8, 4, 4)
