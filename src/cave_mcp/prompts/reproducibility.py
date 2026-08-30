"""Defines reporting requirements for ensuring reproducibility."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP


def register(mcp: FastMCP) -> None:
    @mcp.prompt(title="Report a result reproducibly")
    def reproducibility_report() -> str:
        """Use when presenting any result the user might cite or reuse: states
        the four version axes and all filters alongside the numbers."""
        return """When you present a connectome result the user might cite, always include:

1. The four version axes from the response's `versions` block:
   - materialization version (and its timestamp)
   - segmentation source
   - synapse table name
   - annotation source and its version (mirror fetch date / hash)
2. Every filter from `filters_applied` (min_synapses, cleft-score threshold,
   direction, facet filters) and the `excluded` counts.
3. For any root ID, whether it was checked as current (resolve_ids), and if it
   was stale, BOTH the pinned and the current ID.

Never mix results obtained at different materialization versions in one
analysis without saying so explicitly - that is the documented published
failure this server exists to prevent. If the user re-runs the analysis later,
this block is what makes the numbers reproducible."""
