"""Registration module for all prompt definitions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cave_mcp.prompts import reproducibility, scope_clarification

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP


def register(mcp: FastMCP) -> None:
    scope_clarification.register(mcp)
    reproducibility.register(mcp)
