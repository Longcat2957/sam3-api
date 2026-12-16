"""Typed native SAM 3 architecture and model-build configuration.

The Hugging Face ``config.json`` describes a different Transformers wrapper and
is intentionally not used to construct this native checkpoint graph.  These
explicit values are the pinned official builder contract and make every
checkpoint-sensitive dimension visible in one small module.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from sam3_api.constants import DEFAULT_CHECKPOINT_FILENAME, DEFAULT_MODEL_DIRECTORY


@dataclass(frozen=True, slots=True)
class NativeSam3Architecture:
    """Fixed dimensions of the shared native SAM 3 detector.

    The fields correspond directly to constructors in the pinned reference
    ``model_builder.py``.  They are not user-tunable service settings: changing
    any value normally makes the checkpoint key shapes incompatible.
    """

    image_size: int = 1008
    patch_size: int = 14
    vision_width: int = 1024
    vision_depth: int = 32
    vision_heads: int = 16
    feature_width: int = 256
    text_width: int = 1024
    text_layers: int = 24
    text_heads: int = 16
    text_context_length: int = 32
    detector_encoder_layers: int = 6
    detector_decoder_layers: int = 6
    detector_queries: int = 200

    def __post_init__(self) -> None:
        """Assert basic divisibility constraints before allocating model modules."""
        integer_values = {
            "image_size": self.image_size,
            "patch_size": self.patch_size,
            "vision_width": self.vision_width,
            "vision_depth": self.vision_depth,
            "vision_heads": self.vision_heads,
            "feature_width": self.feature_width,
            "text_width": self.text_width,
            "text_layers": self.text_layers,
            "text_heads": self.text_heads,
            "text_context_length": self.text_context_length,
            "detector_encoder_layers": self.detector_encoder_layers,
            "detector_decoder_layers": self.detector_decoder_layers,
            "detector_queries": self.detector_queries,
        }
        if any(value <= 0 for value in integer_values.values()):
            raise ValueError("all native SAM 3 architecture dimensions must be positive")
        if self.image_size % self.patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        if self.vision_width % self.vision_heads or self.text_width % self.text_heads:
            raise ValueError("attention widths must divide evenly into their head counts")


DEFAULT_NATIVE_ARCHITECTURE = NativeSam3Architecture()
"""Detector dimensions shared by SAM 3 and SAM 3.1."""


@dataclass(frozen=True, slots=True)
class NativeModelLoadConfig:
    """Local-only options for building one native model graph in one worker.

    ``device`` defaults to CUDA because this service is intentionally a GPU
    microservice.  CPU is accepted only for shape/key audit tooling and small
    fake-model tests; it is not an advertised production execution profile.
    """

    model_directory: Path = DEFAULT_MODEL_DIRECTORY
    checkpoint_filename: str = DEFAULT_CHECKPOINT_FILENAME
    device: str = "cuda"
    enable_instance_interactivity: bool = False
    verify_asset_hashes: bool = True
    architecture: NativeSam3Architecture = DEFAULT_NATIVE_ARCHITECTURE

    def __post_init__(self) -> None:
        """Reject path traversal and unrecognized devices before touching assets."""
        if (
            not self.checkpoint_filename
            or Path(self.checkpoint_filename).name != self.checkpoint_filename
        ):
            raise ValueError("checkpoint_filename must be a single local file name")
        parsed_device = torch.device(self.device)
        if parsed_device.type not in {"cuda", "cpu"}:
            raise ValueError("native SAM 3 supports only cuda or cpu device strings")
        if parsed_device.type == "cuda" and parsed_device.index not in {None, 0}:
            raise ValueError("one service worker owns one GPU; only cuda or cuda:0 is supported")

    @property
    def multiplex(self) -> bool:
        """Select the SAM 3.1 tri-neck and joint video tracker together."""
        return self.checkpoint_filename == DEFAULT_CHECKPOINT_FILENAME

    @property
    def checkpoint_path(self) -> Path:
        """Return the local checkpoint path without opening or hashing it."""
        return self.model_directory / self.checkpoint_filename

    @property
    def torch_device(self) -> torch.device:
        """Return the validated PyTorch device used by model builders."""
        return torch.device(self.device)
