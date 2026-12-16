"""Stable metadata and defaults shared by non-model layers."""

from __future__ import annotations

from pathlib import Path

PACKAGE_NAME = "sam3-api"
"""Distribution name used by CLI and runtime metadata."""

PACKAGE_VERSION = "0.1.0"
"""Project version while the API is in its first implementation milestone."""

UPSTREAM_SAM3_REVISION = "a922b94a49a24e442a452361d1cc661bd969d2f4"
"""Pinned upstream commit used as the implementation and parity reference."""

DEFAULT_MODEL_DIRECTORY = Path("huggingface_facebook_sam3")
"""Relative local directory containing user-provided SAM 3 model assets."""

LEGACY_CHECKPOINT_FILENAME = "sam3.pt"
"""Explicit opt-in for local SAM 3.0 users."""

DEFAULT_CHECKPOINT_FILENAME = "sam3.1_multiplex.pt"
"""Native checkpoint selected for the v1 runtime image."""

ENVIRONMENT_PREFIX = "SAM3_"
"""Prefix reserved for service runtime configuration environment variables."""
