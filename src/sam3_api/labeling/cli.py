"""Run project-local labeling tools as a CLI or a stdio MCP server."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import httpx2
from mcp.server import MCPServer
from mcp.types import CallToolResult, TextContent

from .backend import ImageBackend
from .labeler import Labeler
from .server import make_server


async def _invoke(server: MCPServer, action: str, args: str) -> object:
    params = json.loads(args)
    if not isinstance(params, dict):
        raise ValueError("Arguments must be one JSON object")
    if action == "tools":
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                },
            }
            for tool in await server.list_tools()
        ]
    name = "sam3_" + action.removeprefix("sam3_")
    result = await server.call_tool(name, params)
    if not isinstance(result, CallToolResult):
        raise ValueError("Incomplete tool result")
    if result.is_error:
        text = next((item.text for item in result.content if isinstance(item, TextContent)), "")
        raise ValueError(text or "Tool failed")
    if name == "sam3_visualize":
        return {"preview": f"sam3-output/{params['result']}.jpg"}
    return result.structured_content


def main() -> None:
    """Resolve files in the current project and use the configured inference service."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", help="mcp (stdio), tools, status, segment, refine, visualize, batch or export"
    )
    parser.add_argument("args", nargs="?", default="{}", help="JSON object of tool arguments")
    parser.add_argument("--url", default=os.getenv("SAM3_API_URL", "http://127.0.0.1:8000"))
    args = parser.parse_args()
    try:
        with httpx2.Client(base_url=args.url, trust_env=False, timeout=120) as http:
            server = make_server(Labeler(Path.cwd(), ImageBackend(http)))
            if args.action == "mcp":
                server.run(transport="stdio")
            else:
                data = asyncio.run(_invoke(server, args.action, args.args))
                print(json.dumps(data, ensure_ascii=False))
    except Exception as exc:
        print(json.dumps({"error": str(exc)[:300]}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1) from exc
