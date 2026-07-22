# Adapted from facebookresearch/sam3 at commit
# 46957e47805eaa273f4aa7bbbd25a88bca9108ce, sam3/model/tokenizer_ve.py.
# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved.
# Adapted code remains subject to the SAM License distributed with this service.
"""Checkpoint-compatible, local CLIP byte-pair text tokenization for SAM 3.

SAM 3's text encoder expects the original CLIP vocabulary IDs, but its native
``SimpleTokenizer`` pads with token ID zero rather than Hugging Face CLIP's EOS
padding convention.  This module keeps that important model-facing behavior
while consuming the local ``merges.txt`` and ``vocab.json`` files bundled with
the approved model assets.  It performs no remote download and imports neither
the upstream ``sam3`` package nor Hugging Face tooling.
"""

from __future__ import annotations

import gzip
import html
import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Self, cast

import ftfy
import regex  # type: ignore[import-untyped]
import torch

DEFAULT_CONTEXT_LENGTH = 32
"""SAM 3 text-encoder sequence length from the pinned upstream architecture."""

_CLIP_MERGE_COUNT = 49_152 - 256 - 2
_CLIP_VOCABULARY_SIZE = 49_408
_NATIVE_PAD_TOKEN_ID = 0
_BOS_CANDIDATES = ("<|startoftext|>", "<start_of_text>")
_EOS_CANDIDATES = ("<|endoftext|>", "<end_of_text>")


class TokenizerAssetError(ValueError):
    """Raised when local CLIP BPE assets cannot satisfy the SAM 3 contract."""


@lru_cache(maxsize=1)
def bytes_to_unicode() -> dict[int, str]:
    """Build CLIP's reversible mapping from every byte to printable Unicode.

    Byte-level BPE operates on the mapped characters instead of raw control or
    whitespace bytes.  The mapping is shared by the vocabulary, BPE encoder,
    and decoder, so it is cached once per process.
    """
    byte_values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    unicode_values = byte_values[:]
    next_unicode = 0
    for byte_value in range(256):
        if byte_value not in byte_values:
            byte_values.append(byte_value)
            unicode_values.append(256 + next_unicode)
            next_unicode += 1
    return {
        byte_value: chr(unicode_value)
        for byte_value, unicode_value in zip(byte_values, unicode_values, strict=True)
    }


def _get_pairs(word: tuple[str, ...]) -> set[tuple[str, str]]:
    """Return adjacent symbol pairs in one mutable-stage BPE word."""
    if len(word) < 2:
        return set()
    return set(zip(word, word[1:], strict=False))


def _basic_clean(text: str) -> str:
    """Apply the upstream Unicode and double-HTML-unescape normalization."""
    return html.unescape(html.unescape(ftfy.fix_text(text))).strip()


def _clean_lower(text: str) -> str:
    """Match the SAM 3 tokenizer's default lower/whitespace cleaning mode."""
    cleaned = cast(str, regex.sub(r"\s+", " ", _basic_clean(text)))
    return cleaned.strip().lower()


class NativeClipBpeTokenizer:
    """Native SAM 3 tokenizer backed exclusively by local Hugging Face assets.

    Args:
        merges_path: Local CLIP ``merges.txt`` file.  Plain-text Hugging Face
            files and the upstream gzip form are both understood.
        vocabulary_path: Local CLIP ``vocab.json`` mapping token strings to IDs.
        context_length: Default fixed output length.  SAM 3 uses 32 tokens.

    The callable interface mirrors the upstream tokenizer: a string or a
    sequence of strings returns a CPU ``torch.long`` tensor of shape
    ``[batch, context_length]``.  Its zero padding is intentional because SAM
    3 derives the text attention mask with ``tokenized != 0``.
    """

    def __init__(
        self,
        merges_path: Path,
        vocabulary_path: Path,
        context_length: int = DEFAULT_CONTEXT_LENGTH,
    ) -> None:
        """Load local BPE rules and vocabulary without contacting a registry."""
        self._context_length = _validate_context_length(context_length)
        self._merges = _load_merges(merges_path)
        self._encoder = _load_vocabulary(vocabulary_path, self._merges)
        self._decoder = {token_id: token for token, token_id in self._encoder.items()}
        self._byte_encoder = bytes_to_unicode()
        self._byte_decoder = {value: key for key, value in self._byte_encoder.items()}
        self._bpe_ranks = {merge: rank for rank, merge in enumerate(self._merges)}

        self._bos_token, self._bos_token_id = _find_special_token(
            self._encoder, _BOS_CANDIDATES, "BOS"
        )
        self._eos_token, self._eos_token_id = _find_special_token(
            self._encoder, _EOS_CANDIDATES, "EOS"
        )
        expected_bos_id = _CLIP_VOCABULARY_SIZE - 2
        expected_eos_id = _CLIP_VOCABULARY_SIZE - 1
        if self._bos_token_id != expected_bos_id or self._eos_token_id != expected_eos_id:
            raise TokenizerAssetError(
                "CLIP special token IDs do not match the SAM 3 checkpoint contract "
                f"({expected_bos_id}/{expected_eos_id})"
            )

        escaped_special_tokens = "|".join(
            regex.escape(token) for token in (self._bos_token, self._eos_token)
        )
        self._pattern = regex.compile(
            escaped_special_tokens + r"|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+",
            regex.IGNORECASE,
        )
        self._cache = {
            self._bos_token: self._bos_token,
            self._eos_token: self._eos_token,
        }

    @classmethod
    def from_model_directory(
        cls, model_directory: Path, context_length: int = DEFAULT_CONTEXT_LENGTH
    ) -> Self:
        """Create a tokenizer from a local ``huggingface_facebook_sam3`` directory."""
        return cls(
            merges_path=model_directory / "merges.txt",
            vocabulary_path=model_directory / "vocab.json",
            context_length=context_length,
        )

    @property
    def context_length(self) -> int:
        """Return the default number of output tokens per text prompt."""
        return self._context_length

    @property
    def vocabulary_size(self) -> int:
        """Return the checkpoint-compatible CLIP vocabulary size."""
        return len(self._encoder)

    @property
    def bos_token_id(self) -> int:
        """Return the start-of-text token ID expected by SAM 3."""
        return self._bos_token_id

    @property
    def eos_token_id(self) -> int:
        """Return the end-of-text token ID expected by SAM 3."""
        return self._eos_token_id

    @property
    def pad_token_id(self) -> int:
        """Return native SAM 3 padding ID zero, not Hugging Face's EOS padding."""
        return _NATIVE_PAD_TOKEN_ID

    def encode(self, text: str) -> list[int]:
        """Encode one normalized prompt without adding BOS/EOS or padding.

        Args:
            text: Arbitrary user text to represent with CLIP BPE IDs.

        Returns:
            BPE token IDs before the SAM 3 sequence wrapper is added.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        token_ids: list[int] = []
        for token in self._pattern.findall(_clean_lower(text)):
            byte_encoded_token = "".join(
                self._byte_encoder[byte_value] for byte_value in token.encode("utf-8")
            )
            for bpe_token in self._bpe(byte_encoded_token).split(" "):
                try:
                    token_ids.append(self._encoder[bpe_token])
                except KeyError as error:
                    raise TokenizerAssetError(
                        "BPE output is absent from local vocabulary"
                    ) from error
        return token_ids

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode BPE IDs to text for diagnostics and tokenizer parity tests."""
        pieces: list[str] = []
        for token_id in token_ids:
            if type(token_id) is not int:
                raise TypeError("token IDs must be integers")
            try:
                pieces.append(self._decoder[token_id])
            except KeyError as error:
                raise TokenizerAssetError(f"unknown CLIP token ID: {token_id}") from error
        try:
            return (
                bytearray(self._byte_decoder[character] for character in "".join(pieces))
                .decode("utf-8", errors="replace")
                .replace("</w>", " ")
            )
        except KeyError as error:
            raise TokenizerAssetError("local vocabulary contains a non-CLIP token") from error

    def __call__(
        self, texts: str | Sequence[str], context_length: int | None = None
    ) -> torch.Tensor:
        """Return BOS/EOS-wrapped, zero-padded SAM 3 token tensors.

        Sequences longer than the selected context length are truncated and
        their final retained position is replaced with EOS, matching the pinned
        native upstream tokenizer.
        """
        effective_context_length = self._context_length
        if context_length is not None:
            effective_context_length = _validate_context_length(context_length)

        text_items = _coerce_text_batch(texts)
        result = torch.full(
            (len(text_items), effective_context_length),
            self.pad_token_id,
            dtype=torch.long,
        )
        for index, text in enumerate(text_items):
            sequence = [self.bos_token_id, *self.encode(text), self.eos_token_id]
            if len(sequence) > effective_context_length:
                sequence = sequence[:effective_context_length]
                sequence[-1] = self.eos_token_id
            result[index, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        return result

    def _bpe(self, token: str) -> str:
        """Merge one byte-encoded lexical token according to ranked CLIP rules."""
        cached = self._cache.get(token)
        if cached is not None:
            return cached

        word = (*token[:-1], token[-1] + "</w>")
        pairs = _get_pairs(word)
        if not pairs:
            result = token + "</w>"
            self._cache[token] = result
            return result

        while pairs:
            bigram = min(pairs, key=lambda pair: self._bpe_ranks.get(pair, float("inf")))
            if bigram not in self._bpe_ranks:
                break

            first, second = bigram
            merged: list[str] = []
            position = 0
            while position < len(word):
                try:
                    next_first = word.index(first, position)
                except ValueError:
                    merged.extend(word[position:])
                    break
                merged.extend(word[position:next_first])
                position = next_first
                if position < len(word) - 1 and word[position + 1] == second:
                    merged.append(first + second)
                    position += 2
                else:
                    merged.append(word[position])
                    position += 1
            word = tuple(merged)
            if len(word) == 1:
                break
            pairs = _get_pairs(word)

        result = " ".join(word)
        self._cache[token] = result
        return result


def _coerce_text_batch(texts: str | Sequence[str]) -> list[str]:
    """Convert the public text input shape into a checked concrete list."""
    if isinstance(texts, str):
        return [texts]
    if not isinstance(texts, Sequence):
        raise TypeError("texts must be a string or a sequence of strings")
    result = list(texts)
    if not all(isinstance(text, str) for text in result):
        raise TypeError("texts must contain only strings")
    return result


def _validate_context_length(context_length: int) -> int:
    """Reject invalid fixed-width tokenization requests before tensor allocation."""
    if type(context_length) is not int or context_length <= 0:
        raise ValueError("context_length must be a positive integer")
    return context_length


def _load_merges(path: Path) -> tuple[tuple[str, str], ...]:
    """Load exactly the CLIP merge prefix used by the SAM 3 native tokenizer."""
    raw_content = _read_bpe_text(path)
    lines = raw_content.splitlines()
    if not lines or "version" not in lines[0].lower():
        raise TokenizerAssetError(f"CLIP merges file is missing its version header: {path}")

    merge_lines = lines[1 : _CLIP_MERGE_COUNT + 1]
    if len(merge_lines) != _CLIP_MERGE_COUNT:
        raise TokenizerAssetError(
            f"CLIP merges file has {len(merge_lines)} rules; expected at least {_CLIP_MERGE_COUNT}"
        )

    merges: list[tuple[str, str]] = []
    for line_number, line in enumerate(merge_lines, start=2):
        parts = line.split()
        if len(parts) != 2:
            raise TokenizerAssetError(f"invalid CLIP merge rule at {path}:{line_number}")
        merges.append((parts[0], parts[1]))
    return tuple(merges)


def _read_bpe_text(path: Path) -> str:
    """Read local plain-text or gzip BPE rules with consistent error messages."""
    try:
        raw_content = path.read_bytes()
    except OSError as error:
        raise TokenizerAssetError(f"cannot read CLIP merges file: {path}") from error

    try:
        if raw_content.startswith(b"\x1f\x8b"):
            raw_content = gzip.decompress(raw_content)
        return raw_content.decode("utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise TokenizerAssetError(f"cannot decode CLIP merges file: {path}") from error


def _load_vocabulary(path: Path, merges: Sequence[tuple[str, str]]) -> dict[str, int]:
    """Load and cross-check the local CLIP vocabulary against BPE merge rules."""
    try:
        raw_vocabulary = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise TokenizerAssetError(f"cannot read CLIP vocabulary: {path}") from error
    except json.JSONDecodeError as error:
        raise TokenizerAssetError(f"invalid JSON in CLIP vocabulary: {path}") from error

    if not isinstance(raw_vocabulary, dict):
        raise TokenizerAssetError("CLIP vocabulary must be a JSON object")
    vocabulary: dict[str, int] = {}
    for token, token_id in raw_vocabulary.items():
        if not isinstance(token, str) or type(token_id) is not int or token_id < 0:
            raise TokenizerAssetError(
                "CLIP vocabulary must map strings to non-negative integer IDs"
            )
        vocabulary[token] = token_id

    if len(vocabulary) != _CLIP_VOCABULARY_SIZE:
        raise TokenizerAssetError(
            f"CLIP vocabulary has {len(vocabulary)} entries; expected {_CLIP_VOCABULARY_SIZE}"
        )
    expected_ids = set(range(_CLIP_VOCABULARY_SIZE))
    if set(vocabulary.values()) != expected_ids:
        raise TokenizerAssetError("CLIP vocabulary IDs must be contiguous from zero")

    expected_base_vocabulary = _build_base_vocabulary(merges)
    for token, expected_id in expected_base_vocabulary.items():
        if vocabulary.get(token) != expected_id:
            raise TokenizerAssetError("CLIP vocabulary does not match local BPE merge rules")
    return vocabulary


def _build_base_vocabulary(merges: Sequence[tuple[str, str]]) -> dict[str, int]:
    """Reconstruct CLIP's non-special vocabulary prefix from BPE rules."""
    byte_tokens = list(bytes_to_unicode().values())
    vocabulary_tokens = byte_tokens + [token + "</w>" for token in byte_tokens]
    vocabulary_tokens.extend("".join(merge) for merge in merges)
    expected_size = _CLIP_VOCABULARY_SIZE - 2
    if len(vocabulary_tokens) != expected_size or len(set(vocabulary_tokens)) != expected_size:
        raise TokenizerAssetError("CLIP merge rules cannot form the expected base vocabulary")
    return {token: token_id for token_id, token in enumerate(vocabulary_tokens)}


def _find_special_token(
    vocabulary: dict[str, int], candidates: Sequence[str], kind: str
) -> tuple[str, int]:
    """Find the compatible Hugging Face or native spelling of a special token."""
    for token in candidates:
        token_id = vocabulary.get(token)
        if token_id is not None:
            return token, token_id
    accepted = ", ".join(candidates)
    raise TokenizerAssetError(
        f"CLIP vocabulary is missing {kind} token; expected one of: {accepted}"
    )
