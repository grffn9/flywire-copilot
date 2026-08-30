"""get_neuron_summary - a cheap orientation call so agents stop opening
with heavy queries."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cave_mcp.errors import UpstreamError, tool_guard
from cave_mcp.models import ok_response
from cave_mcp.services.annotations_mirror import split_annotations
from cave_mcp.services.backend import to_thread
from cave_mcp.services.identifiers import parse_root_ids

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from cave_mcp.services.app_context import AppContext

_SUMMARY_COLUMNS = (
    "cell_type",
    "hemibrain_type",
    "super_class",
    "cell_class",
    "flow",
    "side",
    "nerve",
    "top_nt",
    "status",
    "soma_x",
    "soma_y",
    "soma_z",
    "pos_x",
    "pos_y",
    "pos_z",
)


def _degree(
    app: AppContext, rid: int, materialization_version: int, notes: list[str]
) -> dict[str, Any] | None:
    """Retrieves in/out degree from the connections mirror; returns None with an explanation
    if unavailable.

    This lookup is fast since it uses a local grouping on the exported data rather than querying
    CAVE synapses live. It provides immediate confirmation of whether a neuron has connections
    within the volume.
    """
    conn = app.connections
    if not conn.is_available():
        notes.append(
            "connectivity_degree unavailable: the connections mirror is not "
            "set up (run cave-mcp-connections). It needs no live synapse "
            "query once installed."
        )
        return None
    snapshot = conn.snapshot_version()
    if snapshot != materialization_version:
        notes.append(
            f"connectivity_degree omitted: the connections mirror is "
            f"v{snapshot} but this query resolved to "
            f"v{materialization_version}; the two must not be mixed."
        )
        return None
    return {**conn.degree(rid), "source": "connections_mirror", "min_synapses": 1}


def register(mcp: FastMCP, app: AppContext) -> None:
    @mcp.tool()
    @tool_guard
    async def get_neuron_summary(root_id: str, dataset: str) -> dict[str, Any]:
        """Cheap one-neuron orientation: identity annotations, soma position,
        liveness of the root ID, and in/out degree when the connections mirror is
        installed (a local lookup, never a live synapse query). Open with this
        before reaching for heavier connectivity tools. `connectivity_degree` is
        null with a note when no mirror is present. Root ID is a decimal
        string."""
        rid = parse_root_ids([root_id])[0]
        key, cfg = app.dataset(dataset)
        mirror = app.require_mirror(key, cfg)

        def work() -> dict[str, Any]:
            stamp = app.stamp(key, cfg)
            notes: list[str] = []
            is_latest: bool | None = None
            try:
                is_latest = app.backend.is_latest_roots(cfg.datastack, [rid])[0]
            except UpstreamError:
                notes.append("Liveness check unavailable (chunked graph unreachable).")
            rows = mirror.lookup_roots([rid])
            summary: dict[str, Any] = {}
            gaps: list[str] = []
            if rows.empty:
                notes.append(
                    "Root not present in the annotation mirror - unannotated or "
                    "stale; run resolve_ids for the staleness half."
                )
            else:
                summary, gaps = split_annotations(rows.iloc[0], _SUMMARY_COLUMNS)
            degree = _degree(app, rid, stamp.materialization_version, notes)
            return ok_response(
                dataset=key,
                versions=stamp.as_dict(),
                result={
                    "root_id": str(rid),
                    "is_latest_root": is_latest,
                    "summary": summary,
                    "connectivity_degree": degree,
                    "coverage_gaps": gaps,
                    "next_steps": "get_partners for connectivity; get_annotations for the "
                    "full annotation record; make_neuroglancer_link to look "
                    "at it.",
                },
                notes=notes,
            )

        return await to_thread(work)
