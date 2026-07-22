"""Parity-focused unit tests for vendored SAM 3 mathematical primitives."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import nn

from sam3_api.model.core import box_ops
from sam3_api.model.core.model_misc import DotProductScoring, MultiheadAttention
from sam3_api.model.core.ops import addmm_act
from sam3_api.model.core.position_encoding import PositionEmbeddingSine
from sam3_api.model.core.rope import (
    apply_rotary_enc,
    apply_rotary_enc_real,
    compute_axial_cis,
)


def test_box_conversions_and_iou_match_expected_geometry() -> None:
    """Corner/center conversions and overlap values retain upstream conventions."""
    center_boxes = torch.tensor([[0.5, 0.5, 1.0, 0.5]])
    corners = box_ops.box_cxcywh_to_xyxy(center_boxes)

    assert torch.equal(corners, torch.tensor([[0.0, 0.25, 1.0, 0.75]]))
    assert torch.equal(box_ops.box_xyxy_to_cxcywh(corners), center_boxes)

    iou, union = box_ops.box_iou(
        torch.tensor([[[0.0, 0.0, 2.0, 2.0]]]),
        torch.tensor([[[1.0, 1.0, 3.0, 3.0]]]),
    )
    assert torch.allclose(iou, torch.tensor([[[1 / 7]]]))
    assert torch.equal(union, torch.tensor([[[7.0]]]))


def test_position_encoding_is_cached_without_changing_values() -> None:
    """A cached FPN encoding remains equal to the direct first calculation."""
    encoder = PositionEmbeddingSine(num_pos_feats=256, precompute_resolution=None)
    first = encoder(torch.zeros(1, 1, 3, 5))
    second = encoder(torch.zeros(2, 1, 3, 5))

    assert first.shape == (1, 256, 3, 5)
    assert second.shape == (2, 256, 3, 5)
    assert torch.equal(second[0], first[0])
    assert torch.equal(second[1], first[0])


def test_real_rotary_path_matches_complex_reference_path() -> None:
    """The einops-free real rotary formulation is numerically equivalent."""
    torch.manual_seed(3)
    query = torch.randn(2, 3, 4, 8)
    key = torch.randn(2, 3, 4, 8)
    frequencies = compute_axial_cis(dim=8, end_x=2, end_y=2)

    expected_query, expected_key = apply_rotary_enc(query, key, frequencies)
    actual_query, actual_key = apply_rotary_enc_real(
        query,
        key,
        frequencies.real,
        frequencies.imag,
    )

    assert torch.allclose(actual_query, expected_query)
    assert torch.allclose(actual_key, expected_key)


def test_custom_attention_matches_pytorch_attention() -> None:
    """The checkpoint-compatible attention layout computes standard SDPA output."""
    torch.manual_seed(7)
    attention = MultiheadAttention(embed_dim=8, num_heads=2, dropout=0.0, batch_first=True)
    reference = nn.MultiheadAttention(embed_dim=8, num_heads=2, dropout=0.0, batch_first=True)
    reference.load_state_dict(attention.state_dict())
    attention.eval()
    reference.eval()

    query = torch.randn(2, 3, 8)
    key = torch.randn(2, 4, 8)
    value = torch.randn(2, 4, 8)
    padding_mask = torch.tensor([[False, False, False, True], [False, False, True, True]])

    actual, actual_weights = attention(
        query,
        key,
        value,
        key_padding_mask=padding_mask,
        need_weights=False,
    )
    expected, expected_weights = reference(
        query,
        key,
        value,
        key_padding_mask=padding_mask,
        need_weights=False,
    )

    assert actual_weights is expected_weights is None
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-5)


def test_dot_product_scoring_pools_unmasked_tokens_and_clamps() -> None:
    """Prompt masking and score clamping retain detector head semantics."""
    scorer = DotProductScoring(d_model=2, d_proj=2, clamp_max_val=0.1)
    with torch.no_grad():
        scorer.prompt_proj.weight.copy_(torch.eye(2))
        scorer.prompt_proj.bias.zero_()
        scorer.hs_proj.weight.copy_(torch.eye(2))
        scorer.hs_proj.bias.zero_()
    hidden_states = torch.tensor([[[[10.0, 10.0]]]])
    prompt = torch.tensor([[[1.0, 1.0]], [[100.0, 100.0]]])
    prompt_mask = torch.tensor([[False, True]])

    score = scorer(hidden_states, prompt, prompt_mask)

    assert score.shape == (1, 1, 1, 1)
    assert torch.equal(score, torch.tensor([[[[0.1]]]]))


def test_inference_fused_linear_activation_has_pytorch_fallback_semantics() -> None:
    """The no-Triton fused helper returns the expected bfloat16 GELU result."""
    linear = nn.Linear(2, 2)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[1.0, -1.0], [0.5, 0.5]]))
        linear.bias.copy_(torch.tensor([0.0, 1.0]))
    inputs = torch.tensor([[2.0, 1.0]])

    with torch.inference_mode():
        actual = addmm_act(nn.GELU, linear, inputs)
        expected = functional.gelu(
            functional.linear(
                inputs.to(torch.bfloat16),
                linear.weight.to(torch.bfloat16),
                linear.bias.to(torch.bfloat16),
            )
        )

    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)
