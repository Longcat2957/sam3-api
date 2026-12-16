"""Common argument and error handling for the two MCP transports."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, InputRequiredResult, Tool
from PIL.Image import DecompressionBombError

from sam3_api.errors import Sam3ApiError


async def run_tool[T](operation: Callable[..., T], *args: Any) -> T:
    """Keep blocking inference and local file work off the transport event loop."""
    try:
        return await asyncio.to_thread(operation, *args)
    except (ValueError, OSError, Sam3ApiError, DecompressionBombError) as exc:
        raise ToolError(str(exc)[:240]) from exc


class ToolServer(MCPServer):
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
