"""Call the running image worker's HTTP MCP tools from inside the container."""

import argparse
import asyncio
import json
import sys

from mcp import Client
from mcp.types import TextContent


async def _invoke(action: str, args: str) -> object:
    params = json.loads(args)
    if not isinstance(params, dict):
        raise ValueError("Arguments must be one JSON object")
    async with Client("http://127.0.0.1:8000/mcp") as client:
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
                for tool in (await client.list_tools()).tools
            ]
        name = "sam3_" + action.removeprefix("sam3_")
        result = await client.call_tool(name, params)
    # Raise tool failures outside the HTTP transport task group.
    if result.is_error:
        text = next((item.text for item in result.content if isinstance(item, TextContent)), "")
        raise ValueError(text or "Tool failed")
    if name == "sam3_visualize":
        return {"preview": f"sam3-output/{params['result']}.jpg"}
    return result.structured_content


def main() -> None:
    """Offer a JSON command for clients without direct MCP support."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", help="tools, status, segment, refine, visualize, batch or export")
    parser.add_argument("args", nargs="?", default="{}", help="JSON object of tool arguments")
    args = parser.parse_args()
    try:
        print(json.dumps(asyncio.run(_invoke(args.action, args.args)), ensure_ascii=False))
    except Exception as exc:
        while isinstance(exc, ExceptionGroup) and len(exc.exceptions) == 1:
            exc = exc.exceptions[0]
        print(json.dumps({"error": str(exc)[:300]}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1) from exc
