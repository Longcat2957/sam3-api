"""Send only image bytes and prompts from a project to the inference API."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx2

from sam3_api.api.contracts import (
    ImagePromptRequest,
    ImageSegmentationResult,
    ImageSegmentationsResponse,
    ImageSessionResponse,
    RuntimeResponse,
)
from sam3_api.errors import ErrorCode, Sam3ApiError

if TYPE_CHECKING:
    from sam3_api.application.native_lifecycle import NativeImageApiServiceProxy


@dataclass(frozen=True)
class ImageBackend:
    """Use the public image routes with one connection pool per client."""

    http: httpx2.Client

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx2.Response:
        try:
            response = self.http.request(method, path, **kwargs)
        except httpx2.HTTPError as exc:
            raise Sam3ApiError(
                ErrorCode.MODEL_UNAVAILABLE, f"Cannot reach SAM3 at {self.http.base_url}: {exc}"
            ) from exc
        if response.is_success:
            return response
        # Only per-image validation errors should be skipped in a batch. Abort on
        # service failures so they cannot produce a silently incomplete dataset.
        status = response.status_code
        code = ErrorCode.INVALID_REQUEST if status in (413, 422) else ErrorCode.MODEL_UNAVAILABLE
        message = f"SAM3 returned HTTP {status} for {path}"
        with suppress(ValueError, AttributeError):
            body = response.json()
            error = body.get("error", body.get("detail"))
            if error and error.get("message"):
                message = str(error["message"])
                if "code" in error:
                    code = ErrorCode(error["code"])
        raise Sam3ApiError(code, message)

    def status(self) -> dict[str, Any]:
        """Use server limits and model revision for local admission and caching."""
        profile = RuntimeResponse.model_validate_json(self._request("GET", "/v1/runtime").content)
        return {
            "ready": profile.readiness == "ready" and "image" in profile.capabilities,
            "mode": profile.service_mode.value,
            "readiness": profile.readiness.value,
            "checkpoint": profile.model.checkpoint_filename,
            "revision": profile.code_revision,
            "max_bytes": profile.limits.max_upload_bytes,
            "max_pixels": profile.limits.max_image_pixels,
        }

    def segment(self, image: bytes, request: ImagePromptRequest) -> ImageSegmentationResult:
        """Upload a single prompt without exposing a local path in multipart metadata."""
        response = self._request(
            "POST",
            "/v1/images/segmentations",
            files={"image": ("image", image, "application/octet-stream")},
            data={"request_json": request.model_dump_json(exclude_none=True)},
        )
        return ImageSegmentationsResponse.model_validate_json(response.content).items[0]

    def create_session(self, image: bytes) -> ImageSessionResponse:
        """Upload the source once for multiple prompts."""
        response = self._request(
            "POST",
            "/v1/images/sessions",
            files={"image": ("image", image, "application/octet-stream")},
        )
        return ImageSessionResponse.model_validate_json(response.content)

    def predict_session(
        self, session_id: int, request: ImagePromptRequest
    ) -> ImageSegmentationResult:
        """Request one class from the cached embedding."""
        response = self._request(
            "POST",
            f"/v1/images/sessions/{session_id}/prompts",
            json=request.model_dump(mode="json", exclude_none=True),
        )
        return ImageSegmentationResult.model_validate_json(response.content)

    def delete_session(self, session_id: int) -> None:
        """Release the remote embedding even when one of the prompts fails."""
        self._request("DELETE", f"/v1/images/sessions/{session_id}")

    def predict(self, image: bytes, prompt: dict[str, Any]) -> ImageSegmentationResult:
        """Apply the same validation as a one-shot REST prompt."""
        return self.segment(image, ImagePromptRequest.model_validate(prompt))

    def concepts(
        self, image: bytes, labels: list[str], threshold: float
    ) -> list[ImageSegmentationResult]:
        """Send one text prompt per label."""
        return segment_concepts(self, image, labels, threshold)


def segment_concepts(
    service: NativeImageApiServiceProxy | ImageBackend,
    image: bytes,
    labels: list[str],
    threshold: float,
) -> list[ImageSegmentationResult]:
    """Reuse an embedding across classes on either side of the HTTP boundary."""
    prompts = [
        ImagePromptRequest(mode="concept", text=label, confidence_threshold=threshold)
        for label in labels
    ]
    if len(prompts) == 1:
        return [service.segment(image, prompts[0])]
    session = service.create_session(image)
    try:
        return [service.predict_session(session.session_id, prompt) for prompt in prompts]
    finally:
        with suppress(Sam3ApiError):
            service.delete_session(session.session_id)
