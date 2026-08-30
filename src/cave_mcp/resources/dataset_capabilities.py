"""Matrix defining dataset capabilities."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from cave_mcp.services.app_context import AppContext

_NEEDS_ANNOTATIONS = ("resolve_entity", "find_neurons", "get_neuron_summary", "get_annotations")
_NEEDS_CONNECTIVITY = (
    "get_partners",
    "traverse_connectivity",
    "find_paths",
    "get_subgraph",
    "get_neurotransmitters",
)


def _tool_support(has_annotations: bool, has_connectivity: bool) -> dict[str, Any]:
    """Determines supported tools based on dataset features. This is computed dynamically to stay synchronized with actual tool functionality."""
    available: list[str] = ["make_neuroglancer_link"]
    partial: dict[str, str] = {}
    unavailable: dict[str, str] = {}

    for tool in _NEEDS_ANNOTATIONS:
        if has_annotations:
            available.append(tool)
        else:
            unavailable[tool] = "needs an annotation source (annotation_source='none')"
    for tool in _NEEDS_CONNECTIVITY:
        if has_connectivity:
            available.append(tool)
        else:
            unavailable[tool] = "needs a synapse table (synapse_table=null)"

    # The resolve_ids function is universally available, though certain inputs require specific data sources.
    accepted = (
        ["ids"] + (["points"] if has_connectivity else []) + (["names"] if has_annotations else [])
    )
    if len(accepted) == 3:
        available.append("resolve_ids")
    else:
        partial["resolve_ids"] = (
            f"accepts {accepted} only - 'points' needs a synapse table, 'names' needs "
            "an annotation source"
        )

    # The export_table tool operates differently depending on the available data source.
    modes = (["include='annotations'"] if has_annotations else []) + (
        ["include='edges'"] if has_connectivity else []
    )
    if len(modes) == 2:
        available.append("export_table")
    elif modes:
        partial["export_table"] = f"{modes[0]} only"
    else:
        unavailable["export_table"] = "needs annotations or a synapse table"

    # The compare_datasets tool is always executable. If a dataset lacks annotations, it provides a translated query without a count (acting as a boundary instead of a zero).
    if has_annotations:
        available.append("compare_datasets")
    else:
        partial["compare_datasets"] = (
            "callable, but this dataset returns status 'unavailable' with a null "
            "matched_count - it cannot be one side of a count comparison"
        )

    return {"available": sorted(available), "partial": partial, "unavailable": unavailable}


def register(mcp: FastMCP, app: AppContext) -> None:
    @mcp.resource("cave://datasets")
    def datasets() -> str:
        """Which datasets this server knows, their aliases, and exactly which
        tools each one can back. Read this BEFORE choosing a dataset argument:
        a dataset being listed does not mean every tool works against it, and
        this is the only way to find out without spending a call on a refusal."""
        entries: dict[str, Any] = {}
        for key, cfg in app.settings.datasets.items():
            has_annotations = cfg.annotation_source == "mirror"
            has_connectivity = cfg.synapse_table is not None
            entries[key] = {
                "datastack": cfg.datastack,
                "aliases": list(cfg.aliases),
                "vocabulary_family": cfg.family,
                "capabilities": {
                    "annotations": {
                        "wired": has_annotations,
                        "source": cfg.annotation_source,
                    },
                    "connectivity": {
                        "wired": has_connectivity,
                        "synapse_table": cfg.synapse_table,
                    },
                    "identifiers_and_versions": {
                        "wired": True,
                        "source": "live CAVE (chunked graph + materialization)",
                    },
                },
                "tools": _tool_support(has_annotations, has_connectivity),
            }
        return json.dumps(
            {
                "datasets": entries,
                "summary": {
                    "with_annotations": sorted(
                        k for k, v in entries.items() if v["capabilities"]["annotations"]["wired"]
                    ),
                    "with_connectivity": sorted(
                        k for k, v in entries.items() if v["capabilities"]["connectivity"]["wired"]
                    ),
                },
                "notes": [
                    "Only the annotations are served from a local cache. Connections, ID "
                    "staleness, version resolution and Neuroglancer links are live CAVE "
                    "calls, and `dataset` is what routes them to a datastack.",
                    "`dataset` stays explicit on every call rather than becoming session "
                    "state: a per-call argument cannot drift mid-conversation, and every "
                    "response's `versions` block is derived from it, so no result can be "
                    "attributed to the wrong dataset.",
                    "A dataset with a capability marked wired=false refuses the relevant "
                    "tools with a stated reason; it never silently answers from another "
                    "dataset.",
                ],
            },
            indent=2,
        )
