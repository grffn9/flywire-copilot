"""Registers resources for the application."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cave_mcp.resources import (
    connections_state,
    dataset_capabilities,
    field_map,
    filter_defaults,
    schema_reference,
    version_state,
)

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from cave_mcp.services.app_context import AppContext


def register(mcp: FastMCP, app: AppContext) -> None:
    dataset_capabilities.register(mcp, app)
    schema_reference.register(mcp, app)
    version_state.register(mcp, app)
    field_map.register(mcp, app)
    filter_defaults.register(mcp, app)
    connections_state.register(mcp, app)
