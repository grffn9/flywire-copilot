"""stdio wrapper: the transport for local programmatic setups"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP


def run_stdio(mcp: FastMCP) -> None:
    mcp.run(transport="stdio")
