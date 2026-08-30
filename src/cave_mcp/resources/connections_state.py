"""Indicates if the local fast path for populations is available."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from cave_mcp.services.app_context import AppContext


def register(mcp: FastMCP, app: AppContext) -> None:
    @mcp.resource("cave://connections")
    async def connections() -> str:
        """Status of the optional local connections mirror: whether population
        get_partners queries are answered locally (fast) or from CAVE (minutes),
        which materialization snapshot the local copy holds, and how to install
        it if it is missing."""
        # Only accesses lightweight metadata rather than large edge data, ensuring the query remains fast for agents.
        status: dict[str, Any] = dict(app.connections.status())
        available = app.connections.is_available()
        status["population_queries"] = (
            "answered locally in well under a second when the snapshot matches the "
            "resolved materialization"
            if available
            else "gathered from CAVE in ~30 chunked synapse queries; a whole cell type is "
            "on the order of ten minutes and may exceed the client's timeout"
        )
        status["notes"] = [
            "get_partners(source=...) selects the source: 'auto' (default) prefers the "
            "mirror when it matches, 'cave' forces CAVE, 'connections' forces the mirror.",
            "The mirror is a snapshot of ONE materialization and is skipped whenever the "
            "query resolves to a different one - filters_applied.source names what ran.",
            "The export is a DISTINCT upstream product, not a thresholded view of the "
            "synapse table: restricted to the proofread neuron set, aggregated by a "
            "pipeline that does not reconcile with recomputing from synapses by any "
            "threshold. The two sources agree on the strongest partner types and "
            "reorder below them; neither is a more precise version of the other.",
            "Its `nt` filter matches a per-edge consensus label rather than the "
            "per-synapse argmax the CAVE path uses.",
        ]
        if not available:
            status["how_to_enable"] = (
                "The server operator runs `cave-mcp-connections` in a terminal "
                "(one-time, ~280MB). It cannot be enabled from a tool call."
            )
        return json.dumps(status, indent=2, default=str)
