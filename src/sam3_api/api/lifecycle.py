"""Small injectable runtime state boundary for operational HTTP adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from sam3_api.runtime.state import RuntimeState


class RuntimeLifecycle(Protocol):
    """Expose the current readiness state without tying routes to model classes."""

    @property
    def runtime_state(self) -> RuntimeState:
        """Return the mutable process-local state used for readiness decisions."""


@dataclass(slots=True)
class InMemoryRuntimeLifecycle:
    """Default no-model lifecycle and convenient deterministic API test double.

    A future model loader can implement :class:`RuntimeLifecycle` and update
    its ``RuntimeState`` after checkpoint validation, CUDA initialization, and
    warm-up.  This default intentionally remains ``STARTING`` at import time.
    """

    runtime_state: RuntimeState = field(default_factory=RuntimeState)
