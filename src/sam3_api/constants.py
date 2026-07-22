"""Stable metadata and defaults shared by non-model layers."""

from __future__ import annotations

from pathlib import Path

PACKAGE_NAME = "sam3-api"
"""Distribution name used by CLI and runtime metadata."""

PACKAGE_VERSION = "0.1.0"
"""Project version while the API is in its first implementation milestone."""

UPSTREAM_SAM3_REVISION = "46957e47805eaa273f4aa7bbbd25a88bca9108ce"
"""Pinned upstream commit used as the implementation and parity reference."""

DEFAULT_MODEL_DIRECTORY = Path("huggingface_facebook_sam3")
"""Relative local directory containing user-provided SAM 3 model assets."""

DEFAULT_CHECKPOINT_FILENAME = "sam3.pt"
"""Native checkpoint selected for the v1 runtime image."""

ENVIRONMENT_PREFIX = "SAM3_"
"""Prefix reserved for service runtime configuration environment variables."""
