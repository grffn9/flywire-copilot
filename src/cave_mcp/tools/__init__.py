"""Module handling tool registration across the application."""

from __future__ import annotations

from typing import TYPE_CHECKING

# The annotation lookup module is named to prevent collisions with Python's __future__ annotations feature.
from cave_mcp.tools import (
    annotation_lookup,
    connectivity,
    datasets,
    entities,
    export,
    ids,
    links,
    neurotransmitters,
    summary,
    traversal,
)

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from cave_mcp.services.app_context import AppContext

# Tools are registered and exposed to the client in the following sequence.
_MODULES = (
    entities,
    connectivity,
    traversal,
    annotation_lookup,
    datasets,
    ids,
    links,
    neurotransmitters,
    summary,
    export,
)


def register(mcp: FastMCP, app: AppContext) -> None:
    for module in _MODULES:
        module.register(mcp, app)
