"""Small model lifecycle contract for adapters and test doubles."""

from __future__ import annotations

from typing import Protocol


class ModelLifecycle(Protocol):
    """Minimal lifecycle operations needed before inference contracts are added."""

    def warm_up(self) -> None:
        """Run a bounded startup check before the service becomes ready."""

    def close(self) -> None:
        """Release model-owned CPU/GPU resources during shutdown."""
