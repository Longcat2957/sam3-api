"""Use the image adapter and lifecycle that already serve the REST routes."""

from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from sam3_api.api.contracts import ImagePromptRequest, ImageSegmentationResult
from sam3_api.application.native_lifecycle import NativeImageApiServiceProxy, NativeRuntimeLifecycle
from sam3_api.constants import UPSTREAM_SAM3_REVISION
from sam3_api.errors import Sam3ApiError


@dataclass(frozen=True)
class ImageBackend:
    """Share the worker's admission limits, sessions and model without a second HTTP hop."""

    service: NativeImageApiServiceProxy
    lifecycle: NativeRuntimeLifecycle

    def status(self) -> dict[str, Any]:
        """Expose readiness and limits without starting inference."""
        config = self.lifecycle.config
        state = self.lifecycle.runtime_state
        return {
            "ready": state.accepts_new_requests,
            "mode": config.service_mode.value,
            "readiness": state.readiness.value,
            "checkpoint": config.checkpoint_filename,
            "revision": UPSTREAM_SAM3_REVISION,
            "max_bytes": config.max_upload_bytes,
            "max_pixels": config.max_image_pixels,
        }

    def predict(self, image: bytes, prompt: dict[str, Any]) -> ImageSegmentationResult:
        """Apply the same validation as a one-shot REST prompt."""
        return self.service.segment(image, ImagePromptRequest.model_validate(prompt))

    def concepts(
        self, image: bytes, labels: list[str], threshold: float
    ) -> list[ImageSegmentationResult]:
        """Reuse one image embedding for all classes and always release the session."""
        prompts = [
            ImagePromptRequest(mode="concept", text=label, confidence_threshold=threshold)
            for label in labels
        ]
        if len(prompts) == 1:
            return [self.service.segment(image, prompts[0])]
        session = self.service.create_session(image)
        try:
            return [self.service.predict_session(session.session_id, prompt) for prompt in prompts]
        finally:
            # A worker recovery may already have invalidated the session.
            with suppress(Sam3ApiError):
                self.service.delete_session(session.session_id)
