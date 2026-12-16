"""MCP tool definitions and workflow instructions for the image worker."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver import Context, Image
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, InputRequiredResult, Tool
from PIL.Image import DecompressionBombError

from sam3_api.errors import Sam3ApiError

from .labeler import Labeler

INSTRUCTIONS = (
    "Use sam3_status first. Paths are relative to the mounted dataset. "
    "Use sam3_segment for one image with full English class names. "
    "For boxes or clicks use sam3_refine in original pixels. "
    "Try sam3_batch with limit 5 before a full run (limit 0). "
    "Check sam3_visualize for misses and duplicates if you can view images. "
    "Try tile_size 1024 for small objects. Copy result IDs exactly into sam3_export. "
    "Prefer COCO for masks. Report empty and failed counts. Scores alone cannot verify quality."
)


async def _run[T](operation: Callable[..., T], *args: Any) -> T:
    try:
        return await asyncio.to_thread(operation, *args)
    except (ValueError, OSError, Sam3ApiError, DecompressionBombError) as exc:
        raise ToolError(str(exc)[:240]) from exc


class _LabelingServer(MCPServer):
    """Reject misspelled options before they silently select defaults like limit=0."""

    async def list_tools(self) -> list[Tool]:
        """Declare the same closed set of arguments to MCP and function callers."""
        tools = await super().list_tools()
        for tool in tools:
            tool.input_schema["additionalProperties"] = False
        return tools

    async def call_tool(
        self, name: str, arguments: dict[str, Any], context: Context | None = None
    ) -> CallToolResult | InputRequiredResult:
        """Check extra keys before the SDK parses the declared parameters."""
        for tool in await self.list_tools():
            if tool.name == name:
                fields = tool.input_schema["properties"]
                if arguments.keys() - fields.keys():
                    raise ToolError(f"Use only these arguments for {name}: {', '.join(fields)}")
                break
        return await super().call_tool(name, arguments, context)


def make_server(labeler: Labeler) -> MCPServer:
    """Expose typed tools, keeping file access and HTTP configuration outside prompts."""
    server = _LabelingServer("sam3", instructions=INSTRUCTIONS, log_level="WARNING")

    @server.tool()
    async def sam3_status(folder: str = "") -> dict[str, Any]:
        """Check readiness. To count images and see sample paths use {"folder":"."}."""
        return await _run(labeler.status, folder)

    @server.tool()
    async def sam3_segment(
        image: str, labels: list[str], threshold: float = 0.5, tile_size: int = 0
    ) -> dict[str, Any]:
        """Segment one image by text only. For any box or point use sam3_refine.

        Example {"image":"a.jpg","labels":["white dog","cat"]}. Keep full names.
        Default whole image (tile_size 0), threshold 0.5.
        """
        return await _run(labeler.segment, image, labels, threshold, tile_size)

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
        return await _run(
            labeler.refine, image, label, list(map(list, points)), list(box), previous, object_id
        )

    @server.tool(structured_output=False)
    async def sam3_visualize(result: str) -> Image:
        """Preview numbered masks as JPEG. Example {"result":"im-..."} using a real im- ID."""
        path = await _run(labeler.preview, result)
        return Image(path=path)

    @server.tool()
    async def sam3_batch(
        folder: str, labels: list[str], threshold: float = 0.5, tile_size: int = 0, limit: int = 0
    ) -> dict[str, Any]:
        """Label a folder recursively. Use limit 5 for a sample or 0 for all.

        Example {"folder":"images","labels":["car"],"limit":5}. Repeat to reuse
        finished images. Returns a batch- ID.
        """
        return await _run(labeler.batch, folder, labels, threshold, tile_size, limit)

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
        return await _run(labeler.export, result, format, edits)

    return server
