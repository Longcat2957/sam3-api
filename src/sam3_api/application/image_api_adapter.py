"""Conversion between FastAPI image contracts and the transport-neutral service.

The HTTP router remains model-free, while this small adapter makes one loaded
``ImageApplicationService`` structurally satisfy its protocol.  Keeping the
conversion here avoids leaking Pydantic request types into model/session code.
"""

from __future__ import annotations

from sam3_api.api.contracts import (
    CocoCompressedRleResponse,
    ImagePromptRequest,
    ImageSegmentationCandidateResponse,
    ImageSegmentationResult,
    ImageSessionResponse,
)
from sam3_api.application.image_service import (
    ImageApplicationService,
    ImagePromptInput,
    ImageSegmentation,
    ImageSessionSummary,
    PreviousMaskInput,
)
from sam3_api.serialization.rle import CocoCompressedRle


class ImageApiAdapter:
    """Expose a loaded image service through the public API router protocol."""

    def __init__(self, service: ImageApplicationService) -> None:
        """Retain exactly one process-local image service instance."""
        self._service = service

    @property
    def max_upload_bytes(self) -> int:
        """Expose the service's bounded stream-read limit to the multipart router."""
        return self._service.max_upload_bytes

    def segment(self, image_bytes: bytes, request: ImagePromptRequest) -> ImageSegmentationResult:
        """Run one stateless image request after converting its public prompt fields."""
        return _to_api_segmentation(self._service.segment(image_bytes, _to_prompt_input(request)))

    def create_session(self, image_bytes: bytes) -> ImageSessionResponse:
        """Create a numeric cached-image session and map its public metadata."""
        return _to_api_session(self._service.create_session(image_bytes))

    def predict_session(
        self,
        session_id: int,
        request: ImagePromptRequest,
    ) -> ImageSegmentationResult:
        """Apply a new public prompt to an already cached image session."""
        return _to_api_segmentation(
            self._service.predict_session(session_id, _to_prompt_input(request))
        )

    def get_session(self, session_id: int) -> ImageSessionResponse:
        """Return public metadata for one active numeric session."""
        return _to_api_session(self._service.get_session(session_id))

    def delete_session(self, session_id: int) -> None:
        """Delete a session; the route deliberately returns an empty 204 body."""
        _ = self._service.delete_session(session_id)


def _to_prompt_input(request: ImagePromptRequest) -> ImagePromptInput:
    """Convert public prompt shapes without leaking Pydantic into application code."""
    previous_mask = None
    if request.previous_mask is not None:
        rle = request.previous_mask.rle
        previous_mask = PreviousMaskInput(
            candidate_id=request.previous_mask.candidate_id,
            rle=(CocoCompressedRle(size=rle.size, counts=rle.counts) if rle is not None else None),
        )
    return ImagePromptInput(
        text=request.text,
        force_interactive=request.mode == "interactive",
        positive_boxes_xyxy=tuple(box.xyxy for box in request.positive_boxes),
        negative_boxes_xyxy=tuple(box.xyxy for box in request.negative_boxes),
        points_xy_label=tuple((point.x, point.y, point.label) for point in request.points),
        previous_mask=previous_mask,
        multimask_output=request.multimask_output,
        confidence_threshold=request.confidence_threshold,
    )


def _to_api_segmentation(result: ImageSegmentation) -> ImageSegmentationResult:
    """Map RLE-backed model output to the immutable Pydantic response schema."""
    return ImageSegmentationResult(
        original_width=result.width,
        original_height=result.height,
        candidates=tuple(
            ImageSegmentationCandidateResponse(
                score=candidate.score,
                box_xyxy=candidate.box_xyxy,
                mask=CocoCompressedRleResponse(
                    size=candidate.mask.size,
                    counts=candidate.mask.counts,
                ),
                candidate_id=candidate.candidate_id,
            )
            for candidate in result.candidates
        ),
    )


def _to_api_session(summary: ImageSessionSummary) -> ImageSessionResponse:
    """Map process-local numeric session information to documented UTC metadata."""
    return ImageSessionResponse(
        session_id=summary.session_id,
        original_width=summary.width,
        original_height=summary.height,
        created_at=summary.created_at,
        expires_at=summary.expires_at,
    )
