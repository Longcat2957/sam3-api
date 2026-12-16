"""Stateless HTTP MCP inference for hosts that provide the image payload."""

from __future__ import annotations

import base64
import binascii
from typing import Any

from mcp.server import MCPServer

from sam3_api.api.contracts import ImagePromptRequest
from sam3_api.application.native_lifecycle import NativeImageApiServiceProxy, NativeRuntimeLifecycle
from sam3_api.constants import UPSTREAM_SAM3_REVISION
from sam3_api.labeling.backend import segment_concepts
from sam3_api.mcp_tools import ToolServer, run_tool

INSTRUCTIONS = (
    "Check sam3_status first. The host supplies image_base64 from the original file. "
    "Never ask a model to transcribe image bytes. Use sam3_segment for English labels "
    "or sam3_refine for pixel points or a box. Save returned masks on the client. "
    "For local paths, previews and folder exports use sam3-label mcp on the client."
)


def _decode_image(encoded: str, limit: int) -> bytes:
    if len(encoded) > 4 * ((limit + 2) // 3):
        raise ValueError(f"Image exceeds {limit} bytes")
    try:
        image = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Supply image_base64 as plain base64 image data") from exc
    if not image or len(image) > limit:
        raise ValueError(f"Expected 1..{limit} bytes of image data")
    return image


def make_inference_server(
    service: NativeImageApiServiceProxy, lifecycle: NativeRuntimeLifecycle
) -> MCPServer:
    """Expose image-in, prediction-out tools with no access to project files."""
    server = ToolServer("sam3", instructions=INSTRUCTIONS, log_level="WARNING")

    @server.tool()
    async def sam3_status() -> dict[str, Any]:
        """Check image readiness and upload limits. Example {}."""
        config = lifecycle.config
        state = lifecycle.runtime_state
        return {
            "ready": state.accepts_new_requests,
            "mode": config.service_mode.value,
            "readiness": state.readiness.value,
            "checkpoint": config.checkpoint_filename,
            "revision": UPSTREAM_SAM3_REVISION,
            "max_bytes": config.max_upload_bytes,
            "max_pixels": config.max_image_pixels,
        }

    def segment(encoded: str, labels: list[str], threshold: float) -> dict[str, Any]:
        if not labels or len(set(labels)) != len(labels):
            raise ValueError("Use a nonempty list of unique class names")
        image = _decode_image(encoded, service.max_upload_bytes)
        predictions = segment_concepts(service, image, labels, threshold)
        return {
            "items": [
                {"label": label, **prediction.model_dump(mode="json", exclude_none=True)}
                for label, prediction in zip(labels, predictions, strict=True)
            ]
        }

    @server.tool()
    async def sam3_segment(
        image_base64: str, labels: list[str], threshold: float = 0.5
    ) -> dict[str, Any]:
        """Return boxes, scores and COCO RLE by class. Host fills in image bytes.

        Example {"image_base64":"...","labels":["person","car"]}.
        """
        return await run_tool(segment, image_base64, labels, threshold)

    def refine(
        encoded: str, box: tuple[int, ...], points: tuple[tuple[int, ...], ...]
    ) -> dict[str, Any]:
        if not (box or points) or any(len(point) != 3 for point in points):
            raise ValueError("Provide box [x1,y1,x2,y2] or points [[x,y,1]]")
        image = _decode_image(encoded, service.max_upload_bytes)
        result = service.segment(
            image,
            ImagePromptRequest.model_validate(
                {
                    "mode": "interactive",
                    "multimask_output": False,
                    "positive_boxes": [{"xyxy": box}] if box else [],
                    "points": [dict(x=x, y=y, label=v) for x, y, v in points],
                }
            ),
        )
        return result.model_dump(mode="json", exclude_none=True)

    @server.tool()
    async def sam3_refine(
        image_base64: str,
        box: tuple[int, ...] = (),
        points: tuple[tuple[int, ...], ...] = (),
    ) -> dict[str, Any]:
        """Return a mask by box or points in original pixels. 1 includes, 0 excludes.

        Example {"image_base64":"...","points":[[42,30,1]]}.
        """
        return await run_tool(refine, image_base64, box, points)

    return server
