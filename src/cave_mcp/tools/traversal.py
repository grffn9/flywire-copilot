"""traverse_connectivity, find_paths, get_subgraph.

All three share the traversal core in services.traversal_core.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import networkx as nx
import pandas as pd

from cave_mcp.errors import InputError, RefusalError, tool_guard
from cave_mcp.models import defaulted, empty_response, ok_response
from cave_mcp.services.backend import to_thread
from cave_mcp.services.identifiers import format_root_ids, parse_root_ids
from cave_mcp.services.tables import check_format, export_note, write_table
from cave_mcp.services.traversal_core import HopFilterSpec, normalize_direction

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from cave_mcp.services.app_context import AppContext


# Limits for the response per hop. These are extracted as constants to ensure
# consistency between returned lists and to make them easily searchable.
_UNIDENTIFIED_IDS_PER_HOP = 50
_TOP_EDGES_PER_HOP = 25

# Explicit schema for traversal export. We define this explicitly because
# an empty traversal would otherwise generate a DataFrame without columns,
# leading to a headerless file and subsequent pandas read errors.
_TRAVERSAL_EXPORT_COLUMNS = ("hop", "root_id", "unidentified")


def _parse_hop_filters(raw: list[dict[str, str]] | None) -> list[HopFilterSpec] | None:
    if raw is None:
        return None
    specs: list[HopFilterSpec] = []
    for i, item in enumerate(raw):
        if "field" not in item or "value" not in item:
            raise InputError(
                f"hop_filters[{i}] must be an object with 'field' and 'value' keys.",
                suggestions=[
                    'Example: [{"field": "super_class", "value": "descending"}] '
                    "applies at hop 1; add one entry per hop."
                ],
            )
        specs.append(HopFilterSpec(field=item["field"], value=item["value"]))
    return specs


def register(mcp: FastMCP, app: AppContext) -> None:
    @mcp.tool()
    @tool_guard
    async def traverse_connectivity(
        seed_ids: list[str],
        dataset: str,
        depth: int = 2,
        direction: str = "outgoing",
        min_synapses: int | None = None,
        hop_filters: list[dict[str, str]] | None = None,
        acknowledge_cost: bool = False,
        limit: int = 200,
        export: bool = False,
        format: str = "csv",
    ) -> dict[str, Any]:
        """Walk the connectome outward from a seed set, hop by hop. Returns the
        neuron set at EACH hop (not only the terminal set), the filters applied
        per hop, and which new neurons carry no annotation. hop_filters is an
        optional list of {"field","value"} objects applied at hop 1, 2, ... to
        keep only matching partners. Beyond the server's hop budget the walk
        pauses and reports a projected cost; re-call with acknowledge_cost=true
        to proceed. `limit` caps the neuron IDs listed per hop (counts stay exact);
        over it the status is "ok_truncated". Set export=true to write every
        neuron reached, tagged by hop, to a file instead. Root IDs are decimal
        strings."""
        # Remove duplicate seeds to prevent them from inflating the frontier size
        # and causing redundant synapse queries.
        seeds = list(dict.fromkeys(parse_root_ids(seed_ids)))
        key, cfg = app.dataset(dataset)
        min_syn = app.min_synapses(min_synapses)
        specs = _parse_hop_filters(hop_filters)
        lim = app.result_limit(limit)
        # Normalize the direction immediately so that subsequent reports reflect the
        # canonical direction rather than the user's alias.
        d = normalize_direction(direction)
        if export:
            check_format(format)

        def work() -> dict[str, Any]:
            stamp = app.stamp(key, cfg)
            res = app.engine.traverse(
                cfg,
                stamp.materialization_version,
                seeds,
                depth,
                d,
                min_syn,
                specs,
                acknowledge_cost,
            )
            hops_out: list[dict[str, Any]] = []
            for hop in res.hops:
                edges = hop.edges
                hops_out.append(
                    {
                        "hop": hop.hop,
                        "frontier_in_size": hop.frontier_in_size,
                        "new_neurons": format_root_ids(hop.new_roots[:lim]),
                        "new_neuron_count": len(hop.new_roots),
                        "unidentified_count": len(hop.unidentified_roots),
                        "unidentified_neurons": format_root_ids(
                            hop.unidentified_roots[:_UNIDENTIFIED_IDS_PER_HOP]
                        ),
                        "annotation_filter": hop.annotation_filter,
                        "filters_applied": hop.filters_applied,
                        "excluded": hop.excluded,
                        "edge_count": len(edges),
                        "top_edges": [
                            {"pre": str(int(p)), "post": str(int(q)), "syn_count": int(w)}
                            for p, q, w in edges.head(_TOP_EDGES_PER_HOP).itertuples(index=False)
                        ],
                    }
                )
            result = {
                "hops": hops_out,
                "total_neurons_reached": len(res.visited) - len(seeds),
                "stopped": res.stopped,
            }
            filters = {
                "depth": depth,
                "direction": d,
                "min_synapses": min_syn,
                "defaulted": defaulted(min_synapses=min_synapses is None),
            }
            listed = sum(len(h["new_neurons"]) for h in hops_out)
            reached = sum(h["new_neuron_count"] for h in hops_out)

            if export and hops_out:
                unident = {r for hop in res.hops for r in hop.unidentified_roots}
                flat = pd.DataFrame(
                    [
                        {"hop": hop.hop, "root_id": str(r), "unidentified": r in unident}
                        for hop in res.hops
                        for r in hop.new_roots
                    ],
                    columns=list(_TRAVERSAL_EXPORT_COLUMNS),
                )
                path = write_table(app.settings, flat, kind="traversal", format=format)
                result["export"] = {
                    "path": str(path),
                    "rows": len(flat),
                    "columns": [str(c) for c in flat.columns],
                }
                for hop_out in hops_out:
                    hop_out.pop("new_neurons", None)
                return ok_response(
                    dataset=key,
                    versions=stamp.as_dict(),
                    result=result,
                    filters_applied={**filters, "limit": None, "export": True},
                    notes=[
                        export_note(),
                        "Every neuron reached was written, tagged by hop; the per-hop "
                        "ID lists are omitted from this response because the file has "
                        "them all.",
                    ]
                    + (
                        []
                        if len(flat)
                        else [
                            "The traversal reached no new neurons, so the file has its "
                            "header row and no data. That is the traversal's real "
                            "result, not a failed write - see result.hops for the "
                            "per-hop counts and result.stopped."
                        ]
                    ),
                )
            if not hops_out:
                return empty_response(
                    dataset=key,
                    versions=stamp.as_dict(),
                    message="The traversal executed no hops.",
                    query_echo={"seed_ids": seed_ids, "dataset": dataset, **filters},
                    suggestions=(res.stopped or {}).get(
                        "suggestions",
                        [
                            "Check the seeds with resolve_ids; a stale root has no synapses.",
                        ],
                    ),
                    filters_applied=filters,
                    result=result,
                )
            return ok_response(
                dataset=key,
                versions=stamp.as_dict(),
                result=result,
                filters_applied={**filters, "limit": lim},
                notes=(
                    ["Traversal stopped early - see result.stopped for why and how to continue."]
                    if res.stopped
                    else []
                ),
                truncated=(
                    {
                        "returned": listed,
                        "total": reached,
                        "selection_order": "per hop, the first `limit` IDs in traversal order "
                        "- NOT ranked; per-hop counts stay exact",
                        "next_step": f"Re-run with export=true to write all {reached} reached "
                        "neurons to a file, tagged by hop.",
                        "next_call": {
                            "tool": "traverse_connectivity",
                            "arguments": {
                                "seed_ids": seed_ids,
                                "dataset": dataset,
                                "depth": depth,
                                "direction": d,
                                "min_synapses": min_syn,
                                "acknowledge_cost": acknowledge_cost,
                                "export": True,
                            },
                        },
                    }
                    if listed < reached
                    else None
                ),
            )

        return await to_thread(work)

    @mcp.tool()
    @tool_guard
    async def find_paths(
        source_ids: list[str],
        target_ids: list[str],
        dataset: str,
        max_hops: int = 3,
        min_synapses: int | None = None,
        max_paths: int = 5,
    ) -> dict[str, Any]:
        """Find synaptic paths from a source population to a target population
        (bidirectional frontier search). Returns ranked paths with per-edge
        synapse counts, the search strategy, and the hop ceiling applied, so the
        result is reproducible. "No path under these thresholds" is a positive
        result with the thresholds restated - not a bare empty set."""
        # Ensure unique IDs so that response populations and engine budgets reflect
        # distinct neurons rather than duplicated inputs.
        sources = list(dict.fromkeys(parse_root_ids(source_ids)))
        targets = list(dict.fromkeys(parse_root_ids(target_ids)))
        key, cfg = app.dataset(dataset)
        min_syn = app.min_synapses(min_synapses)
        # Enforce limits on the response size to cap both the output and the internal workload.
        # Without this, path reconstruction could lead to unbounded processing and excessive data.
        max_p = app.result_limit(max_paths)

        def work() -> dict[str, Any]:
            stamp = app.stamp(key, cfg)
            out = app.engine.find_paths(
                cfg,
                stamp.materialization_version,
                sources,
                targets,
                max_hops,
                min_syn,
                max_p,
            )
            filters = {
                "max_hops": max_hops,
                "min_synapses": min_syn,
                "max_paths": max_p,
                "defaulted": defaulted(min_synapses=min_synapses is None),
            }
            if not out["paths"] and out["stopped"]:
                # The search gave up, so "no path" would be a false negative.
                raise RefusalError(
                    f"The path search stopped after {out['hops_used']} hop(s), before it "
                    "finished: the next set of neurons to expand is over the server's limit. "
                    "This does NOT mean there is no path.",
                    suggestions=[
                        "Use smaller source or target populations.",
                        f"Raise min_synapses (currently {min_syn}) to shrink each hop.",
                    ],
                    details={"stopped": out["stopped"], "hops_used": out["hops_used"], **filters},
                )
            if not out["paths"]:
                return empty_response(
                    dataset=key,
                    versions=stamp.as_dict(),
                    message=(
                        f"No path found from {len(sources)} source(s) to {len(targets)} "
                        f"target(s) within {max_hops} hops at >= {min_syn} synapses per "
                        "edge. This is a positive finding under these thresholds."
                    ),
                    query_echo={
                        "source_ids": source_ids,
                        "target_ids": target_ids,
                        "dataset": dataset,
                        **filters,
                    },
                    suggestions=[
                        f"Lower min_synapses (currently {min_syn}) to admit weaker edges.",
                        f"Raise max_hops (currently {max_hops}).",
                        "Verify both populations' IDs are current via resolve_ids.",
                    ],
                    filters_applied=filters,
                    result={
                        "strategy": out["strategy"],
                        "hops_used": out["hops_used"],
                        "stopped": out["stopped"],
                    },
                )
            return ok_response(
                dataset=key,
                versions=stamp.as_dict(),
                result=out,
                filters_applied=filters,
                notes=(
                    [
                        f"Showing {len(out['paths'])} paths, but the searches met at "
                        f"{out['meet_count']} neurons, so more paths exist. Raise max_paths "
                        f"(currently {max_p}) to see more."
                    ]
                    if out["meet_count"] > len(out["paths"])
                    else []
                ),
            )

        return await to_thread(work)

    @mcp.tool()
    @tool_guard
    async def get_subgraph(
        root_ids: list[str],
        dataset: str,
        depth: int = 0,
        min_synapses: int | None = None,
        direction: str = "outgoing",
    ) -> dict[str, Any]:
        """Induced connectivity subgraph over a neuron set, returned as a graph
        object (nodes, weighted edges, and graph statistics) rather than a table
        to re-assemble. depth=0 (the default) induces over exactly the given set;
        depth>=1 first expands the set by traversal in `direction`, then induces.
        Edge weights are synapse counts after default cleaning."""
        ids = parse_root_ids(root_ids)
        key, cfg = app.dataset(dataset)
        min_syn = app.min_synapses(min_synapses)
        # Validate the direction parameter early. If deferred to the engine, an invalid direction
        # might be ignored when depth is 0, incorrectly appearing in filters_applied.
        d = normalize_direction(direction)
        if depth < 0:
            raise InputError(
                f"depth must be >= 0 (got {depth}).",
                suggestions=[
                    "Use depth=0 to induce over exactly the given neurons, "
                    "or depth>=1 to expand by traversal first."
                ],
            )

        def work() -> dict[str, Any]:
            stamp = app.stamp(key, cfg)
            notes: list[str] = []
            nodes = list(dict.fromkeys(ids))
            if depth > 0:
                res = app.engine.traverse(
                    cfg,
                    stamp.materialization_version,
                    nodes,
                    depth,
                    d,
                    min_syn,
                    None,
                    False,
                )
                nodes = sorted(res.visited)
                if res.stopped:
                    notes.append(f"Expansion stopped early: {res.stopped}")
            agg = app.engine.induced_edges(cfg, stamp.materialization_version, nodes, min_syn)

            g = nx.DiGraph()
            g.add_nodes_from(int(n) for n in nodes)
            for pre, post, w in agg.edges.itertuples(index=False):
                g.add_edge(int(pre), int(post), weight=int(w))
            cap = app.settings.max_result_limit
            edge_rows = [
                {"pre": str(int(p)), "post": str(int(q)), "syn_count": int(w)}
                for p, q, w in agg.edges.head(cap).itertuples(index=False)
            ]
            edges_total = len(agg.edges)
            result = {
                "nodes": format_root_ids(nodes),
                "node_count": g.number_of_nodes(),
                "edge_count": g.number_of_edges(),
                "edges": edge_rows,
                "stats": {
                    "density": round(nx.density(g), 6) if g.number_of_nodes() > 1 else 0.0,
                    "weakly_connected_components": nx.number_weakly_connected_components(g)
                    if g.number_of_nodes()
                    else 0,
                    "total_synapses_in_graph": int(agg.edges["syn_count"].sum())
                    if len(agg.edges)
                    else 0,
                },
            }
            return ok_response(
                dataset=key,
                versions=stamp.as_dict(),
                result=result,
                filters_applied={
                    **agg.filters_applied,
                    "depth": depth,
                    "direction": d,
                    "defaulted": defaulted(min_synapses=min_synapses is None),
                },
                excluded=agg.excluded,
                notes=notes,
                truncated=(
                    {
                        "returned": cap,
                        "total": edges_total,
                        "selection_order": "ranked by synapse count; result.stats are "
                        "computed on the FULL graph, not the slice",
                        "next_step": "Re-run export_table with include='edges' and "
                        "these root_ids to write every edge to a file.",
                        "next_call": {
                            "tool": "export_table",
                            "arguments": {
                                "dataset": dataset,
                                "root_ids": format_root_ids(nodes),
                                "include": "edges",
                                "min_synapses": min_syn,
                            },
                        },
                    }
                    if edges_total > cap
                    else None
                ),
            )

        return await to_thread(work)
