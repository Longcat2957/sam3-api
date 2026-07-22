"""Known-token parity tests for SAM 3's native CLIP BPE text path."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from sam3_api.model.tokenizer import NativeClipBpeTokenizer


def _project_root() -> Path:
    """Return the source root independently of pytest's current directory."""
    return Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def tokenizer() -> NativeClipBpeTokenizer:
    """Load only the local, small BPE tokenizer assets for parity coverage."""
    asset_directory = _project_root() / "huggingface_facebook_sam3"
    if not asset_directory.is_dir():
        pytest.skip("local SAM 3 tokenizer assets are not present in this source checkout")
    return NativeClipBpeTokenizer.from_model_directory(asset_directory)


@pytest.mark.parametrize(
    ("text", "expected_ids"),
    [
        ("cat", [2368]),
        ("a dog", [320, 1929]),
        ("red car", [736, 1615]),
        ("person", [2533]),
    ],
)
def test_known_prompt_ids_match_pinned_native_clip_vocabulary(
    tokenizer: NativeClipBpeTokenizer, text: str, expected_ids: list[int]
) -> None:
    """Common SAM 3 prompt words retain the checkpoint's exact CLIP IDs."""
    assert tokenizer.encode(text) == expected_ids


def test_batching_adds_native_bos_eos_and_zero_padding(tokenizer: NativeClipBpeTokenizer) -> None:
    """Native SAM 3 padding remains zero for its downstream attention mask."""
    actual = tokenizer(["cat", "a dog"], context_length=6)

    assert actual.dtype is torch.long
    assert actual.tolist() == [
        [49406, 2368, 49407, 0, 0, 0],
        [49406, 320, 1929, 49407, 0, 0],
    ]
    assert tokenizer.bos_token_id == 49406
    assert tokenizer.eos_token_id == 49407
    assert tokenizer.pad_token_id == 0


def test_truncation_keeps_eos_in_the_final_retained_position(
    tokenizer: NativeClipBpeTokenizer,
) -> None:
    """Long text follows the native tokenizer's truncate-then-replace-EOS rule."""
    actual = tokenizer("cat cat cat", context_length=4)

    assert actual.tolist() == [[49406, 2368, 2368, 49407]]


def test_huggingface_plaintext_merges_and_vocab_form_a_sam3_context(
    tokenizer: NativeClipBpeTokenizer,
) -> None:
    """The provided local assets produce the SAM 3 default 32-token shape."""
    actual = tokenizer("person")

    assert actual.shape == (1, 32)
    assert actual[0, :3].tolist() == [49406, 2533, 49407]
    assert actual[0, 3:].eq(0).all().item()
