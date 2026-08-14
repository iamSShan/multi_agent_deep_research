from typing import Any
from fastmcp import Client
from ..config import get_settings


async def call_mcp_tool(
    tool_name: str,
    arguments: dict[str, Any],
) -> Any:
    """
    Call a tool exposed by the FastMCP research server.
    Architecture:

        LangGraph Worker
              |
              v
          MCP Client
              |
              v
          FastMCP Server
              |
              v
             Tool
    """

    settings = get_settings()
    # FastMCP's Client handles the MCP protocol details for us.
    async with Client(settings.mcp_server_url) as client:
        result = await client.call_tool(
            tool_name,
            arguments,
        )

        return result
