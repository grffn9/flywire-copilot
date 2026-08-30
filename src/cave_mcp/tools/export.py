"""Module to export neuron populations and connections to local files."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from cave_mcp.errors import InputError, tool_guard
from cave_mcp.models import defaulted, empty_response, ok_response
from cave_mcp.services.backend import to_thread
from cave_mcp.services.identifiers import parse_root_ids
from cave_mcp.services.selection import select_by_facets
from cave_mcp.services.tables import (
    check_format,
    column_profile,
    export_note,
    frame_to_records,
    preview_note,
    write_table,
)

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from cave_mcp.services.app_context import AppContext


def register(mcp: FastMCP, app: AppContext) -> None:
    @mcp.tool()
    @tool_guard
    async def export_table(
        dataset: str,
        root_ids: list[str] | None = None,
        facets: dict[str, str] | None = None,
        regex: bool = False,
        format: str = "csv",
        include: str = "annotations",
        min_synapses: int | None = None,
    ) -> dict[str, Any]:
        """Export a neuron population to a file on the server host AND return the
        rows inline. Name the population EITHER by `root_ids` (decimal strings) OR
        by `facets` - the same selection find_neurons takes, e.g.
        {"super_class": "descending", "side": "left"} - so a selection larger
        than find_neurons' display limit can be exported whole without passing
        every ID back through the conversation. include='annotations' writes one
        row per neuron with all mirror annotation columns (coverage gaps as empty
        cells, never dropped rows); include='edges' writes the induced
        connectivity edge list at min_synapses. format: 'csv' or 'parquet'.
        result.column_profile reports per-column fill counts (and min/max for
        measured columns) over the whole table, so coverage gaps and value
        ranges are readable without opening the file.
        The file always lands on the server host (result.path) and is the citable
        artifact, but because that path is unreachable from a containerized or
        remote client, the rows also come back inline: result.data holds the whole
        table when it is at most export_inline_max_rows, otherwise result.preview
        holds the head and the envelope goes ok_truncated with the file named as
        the full set. A selection matching no neuron returns status "ok_empty" and
        writes nothing - a zero-row file is indistinguishable from a real
        population that happens to be empty."""
        if bool(root_ids) == bool(facets):
            raise InputError(
                "Provide exactly one of root_ids or facets.",
                suggestions=[
                    'By ID: {"root_ids": ["720575940624402173"], "dataset": "fafb"}',
                    'By selection: {"facets": {"super_class": "descending"}, "dataset": "fafb"}',
                ],
            )
        ids = parse_root_ids(root_ids) if root_ids else None
        key, cfg = app.dataset(dataset)
        check_format(format)
        if include not in ("annotations", "edges"):
            raise InputError(
                f"Unknown include '{include}'.", suggestions=["Use 'annotations' or 'edges'."]
            )
        min_syn = app.min_synapses(min_synapses)

        def work() -> dict[str, Any]:
            stamp = app.stamp(key, cfg)
            # Record caller-specified filters, excluding min_synapses for annotation exports where it has no effect.
            filters: dict[str, Any] = {
                "include": include,
                "format": format,
                "defaulted": defaulted(min_synapses=include == "edges" and min_synapses is None),
            }

            sel = None
            if ids is not None:
                # Remove duplicate IDs while preserving order to maintain one row per neuron.
                node_ids = list(dict.fromkeys(ids))
                filters["selection"] = {"root_ids": len(node_ids)}
            else:
                sel = select_by_facets(
                    app.require_mirror(key, cfg),
                    facets or {},
                    regex,
                    app.settings.fuzzy_score_cutoff,
                )
                # Avoid exporting empty selections to prevent confusing empty files or unbounded CAVE queries.
                if sel.is_empty:
                    message, suggestions = sel.empty_reason("there is nothing to export")
                    return empty_response(
                        dataset=key,
                        versions=stamp.as_dict(),
                        message=message,
                        query_echo={"dataset": dataset, "facets": facets, "regex": regex},
                        suggestions=suggestions,
                        filters_applied=filters,
                        result=sel.empty_result(),
                    )
                node_ids = sel.root_ids()
                filters["selection"] = sel.echo(regex)

            # Place population metrics in result and filtering metrics in the standard excluded field.
            coverage: dict[str, Any] = {}
            excluded: dict[str, int] | None = None
            if include == "annotations":
                mirror = app.require_mirror(key, cfg)
                if sel is not None:
                    df = sel.selected()
                else:
                    mirror_rows = mirror.lookup_roots(node_ids)
                    df = pd.DataFrame({"root_id": node_ids}).merge(
                        mirror_rows, on="root_id", how="left"
                    )
                missing = int(df.drop(columns=["root_id"]).isna().all(axis=1).sum())
                coverage["neurons_with_no_annotations"] = missing
            else:
                agg = app.engine.induced_edges(
                    cfg, stamp.materialization_version, node_ids, min_syn
                )
                df = agg.edges.rename(columns={"pre": "pre_root_id", "post": "post_root_id"})
                filters.update(agg.filters_applied)
                excluded = agg.excluded

            path = write_table(app.settings, df, kind=include, format=format)
            rows = len(df)
            result: dict[str, Any] = {
                "path": str(path),
                "rows": rows,
                "columns": [str(c) for c in df.columns],
                # Provide metrics for the full table regardless of inline preview limits.
                "column_profile": column_profile(df),
                **coverage,
            }
            # Return rows inline to support remote clients, falling back to a preview and truncated response for large tables.
            cap = app.settings.export_inline_max_rows
            notes = [export_note()]
            truncated = None
            if rows <= cap:
                result["data"] = frame_to_records(df)
            else:
                result["preview"] = frame_to_records(df, limit=cap)
                notes.append(preview_note(cap, rows))
                truncated = {"returned": cap, "total": rows, "everything_in": str(path)}
            return ok_response(
                dataset=key,
                versions=stamp.as_dict(),
                result=result,
                filters_applied=filters,
                excluded=excluded,
                notes=notes,
                truncated=truncated,
            )

        return await to_thread(work)
