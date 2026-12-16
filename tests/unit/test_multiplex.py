"""CPU regressions for the SAM 3.1 tracker layout and slot selection."""

import pytest
import torch

from sam3_api.model.checkpoint import CheckpointLoadError, split_multiplex_tracker
from sam3_api.model.interactive import InteractiveMaskOutput
from sam3_api.model.multiplex import MultiplexMaskDecoder, ObjectMasks, _pack


def test_tracker_split_rejects_unknown_or_incomplete_weights() -> None:
    """Do not silently load the original SAM 3 tracker or a partial 3.1 file."""
    with pytest.raises(CheckpointLoadError, match="unexpected SAM 3.1 tracker key"):
        split_multiplex_tracker({"sam_mask_decoder.weight": torch.ones(1)})
    with pytest.raises(CheckpointLoadError, match="309 propagation"):
        split_multiplex_tracker({"model.sam_mask_decoder.weight": torch.ones(1)})


def test_selection_keeps_best_token_and_suppresses_absent_objects() -> None:
    """Use raw logits for ranking and keep response confidences in range."""
    output = InteractiveMaskOutput(
        low_res_masks=torch.arange(6.0).reshape(2, 3, 1, 1),
        iou_predictions=torch.tensor([[0.0, 4.0, 3.0], [20.0, 21.0, 22.0]]),
        mask_tokens=torch.arange(6.0).reshape(2, 3, 1),
        object_score_logits=torch.tensor([[2.0], [-1.0]]),
    )
    selected = ObjectMasks.select(output)
    assert selected.tokens.flatten().tolist() == [1, 5]
    assert selected.logits.flatten().tolist() == [1, -1024]
    torch.testing.assert_close(selected.iou, torch.tensor([[4.0], [22.0]]).sigmoid())


def test_two_buckets_reuse_one_image_and_strip_padding() -> None:
    """A seventeenth object starts a second bucket with 15 empty slots."""
    values = _pack(torch.arange(1, 18))
    assert values.shape == (2, 16)
    assert values[1].tolist() == [17, *([0] * 15)]
    with torch.inference_mode():
        decoder = MultiplexMaskDecoder().eval()
        masks = decoder(
            torch.zeros(2, 256, 2, 2),
            torch.zeros(1, 256, 2, 2),
            (torch.zeros(1, 256, 8, 8), torch.zeros(1, 256, 4, 4)),
            torch.zeros(2, 16, 256),
            17,
        )
    assert masks.logits.shape == (17, 1, 8, 8)
    assert masks.tokens.shape == (17, 256)
    assert masks.scores.shape == (17, 1)
