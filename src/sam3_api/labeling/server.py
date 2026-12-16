"""Project-local stdio MCP tools. Only inference crosses the network."""

from __future__ import annotations

from typing import Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver import Image

from sam3_api.mcp_tools import ToolServer, run_tool

from .labeler import Labeler

INSTRUCTIONS = (
    "Use sam3_status first. Paths are relative to this project. Results stay in sam3-output/. "
    "Use sam3_segment for one image with full English class names. "
    "For boxes or clicks use sam3_refine in original pixels. "
    "Try sam3_batch with limit 5 before a full run (limit 0). "
    "Check sam3_visualize for misses and duplicates if you can view images. "
    "Try tile_size 1024 for small objects. Copy result IDs exactly into sam3_export. "
    "Prefer COCO for masks. Report empty and failed counts. Scores alone cannot verify quality."
)


def make_server(labeler: Labeler) -> MCPServer:
    """Expose typed tools, keeping file access and HTTP configuration outside prompts."""
    server = ToolServer("sam3", instructions=INSTRUCTIONS, log_level="WARNING")

    @server.tool()
    async def sam3_status(folder: str = "") -> dict[str, Any]:
        """Check readiness. To count images and see sample paths use {"folder":"."}."""
        return await run_tool(labeler.status, folder)

    @server.tool()
    async def sam3_segment(
        image: str, labels: list[str], threshold: float = 0.5, tile_size: int = 0
    ) -> dict[str, Any]:
        """Segment one image by text only. For any box or point use sam3_refine.

        Example {"image":"a.jpg","labels":["white dog","cat"]}. Keep full names.
        Default whole image (tile_size 0), threshold 0.5.
        """
        return await run_tool(labeler.segment, image, labels, threshold, tile_size)

    @server.tool()
    async def sam3_refine(
        image: str,
        label: str,
        box: tuple[int, ...] = (),
        points: tuple[tuple[int, ...], ...] = (),
        previous: str = "",
        object_id: int = 1,
    ) -> dict[str, Any]:
        """Segment one object by box [x1,y1,x2,y2] or points [[x,y,1]] (0 excludes).

        Example {"image":"a.jpg","label":"dog","points":[[42,30,1]]}.
        Use original pixels. For edits include previous im- ID and 1-based object_id.
        """
        return await run_tool(
            labeler.refine, image, label, list(map(list, points)), list(box), previous, object_id
        )

    @server.tool(structured_output=False)
    async def sam3_visualize(result: str) -> Image:
        """Preview numbered masks as JPEG. Example {"result":"im-..."} using a real im- ID."""
        path = await run_tool(labeler.preview, result)
        return Image(path=path)

    @server.tool()
    async def sam3_batch(
        folder: str, labels: list[str], threshold: float = 0.5, tile_size: int = 0, limit: int = 0
    ) -> dict[str, Any]:
        """Label a folder recursively. Use limit 5 for a sample or 0 for all.

        Example {"folder":"images","labels":["car"],"limit":5}. Repeat to reuse
        finished images. Returns a batch- ID.
        """
        return await run_tool(labeler.batch, folder, labels, threshold, tile_size, limit)

    @server.tool()
    async def sam3_export(
        result: str,
        format: Literal["coco", "yolo_detection", "yolo_segmentation"] = "coco",
        edits: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Export an im- or batch- ID. Use yolo_detection for boxes.

        Example {"result":"batch-...","format":"coco"} using a real ID.
        Use coco for masks or yolo_segmentation for polygons. edits takes refined im- IDs.
        """
        return await run_tool(labeler.export, result, format, edits)

    return server
