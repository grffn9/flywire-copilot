"""Tools for identifying terms and finding neurons by annotations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cave_mcp.errors import InputError, tool_guard
from cave_mcp.models import empty_response, ok_response
from cave_mcp.services.backend import to_thread
from cave_mcp.services.identifiers import format_root_ids
from cave_mcp.services.selection import search_mirror, select_by_facets

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from cave_mcp.services.app_context import AppContext

# List of valid facet parameters supported by find_neurons.
_FACET_PARAMETERS = (
    "type",
    "side",
    "super_class",
    "cell_class",
    "cell_sub_class",
    "nerve",
    "flow",
    "hemilineage",
    "morphology_group",
    "top_nt",
)


def register(mcp: FastMCP, app: AppContext) -> None:
    @mcp.tool()
    @tool_guard
    async def resolve_entity(
        term: str,
        dataset: str,
        scope: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Resolve a free-text biological term (cell type, class, lineage, region
        word...) to concrete annotation (field, value, live_count) candidates,
        ranked by match quality with the matched tier named. Never returns a bare
        empty set: on no exact match it returns near-misses with counts.
        Use this BEFORE find_neurons when unsure of the exact vocabulary.
        `scope` optionally restricts the search to one annotation field.
        `limit` shapes the response only: over it the status is "ok_truncated"
        with the true candidate count, never a claim that nothing matched."""
        key, cfg = app.dataset(dataset)
        mirror = app.require_mirror(key, cfg)
        # Enforce valid limit to prevent incorrect empty candidate reports.
        lim = app.result_limit(limit)

        def work() -> dict[str, Any]:
            stamp = app.stamp(key, cfg)
            found = search_mirror(mirror, term, scope, app.settings.fuzzy_score_cutoff, lim)
            source_note = (
                "Counts come from the local mirror of flyconnectome/flywire_annotations "
                f"(annotation version: {stamp.annotation_version}), not a live CAVE query. "
                "Community labels are not in this mirror."
            )
            if found.missed:
                return empty_response(
                    dataset=key,
                    versions=stamp.as_dict(),
                    message=f"No annotation value resembles '{term}' "
                    f"(fuzzy cutoff {app.settings.fuzzy_score_cutoff}).",
                    query_echo={"term": term, "scope": scope, "dataset": dataset},
                    suggestions=[
                        "Try a shorter fragment of the name (e.g. 'DN' instead of 'DNp99x').",
                        f"Browse the facet vocabulary via find_neurons fields: "
                        f"{mirror.facet_columns()}",
                        "The term may be a driver line or LM identifier - those are outside "
                        "CAVE's identifier space (known server boundary).",
                    ],
                )
            return ok_response(
                dataset=key,
                versions=stamp.as_dict(),
                result={
                    "candidates": found.candidates,
                    "total_candidates": found.total,
                    "returned": len(found.candidates),
                },
                filters_applied={"term": term, "scope": scope, "limit": lim},
                notes=[source_note],
                truncated=(
                    {
                        "returned": len(found.candidates),
                        "total": found.total,
                        "selection_order": "ranked by match quality then live count, so the "
                        "returned slice is the closest matches",
                        "next_step": f"Re-run with a higher limit to see all {found.total} "
                        "candidates, or narrow `term`/`scope`.",
                        # The suggested limit is one the server will honour: naming a
                        # value above max_result_limit would be silently clamped and
                        # the follow-up call would come back truncated again.
                        "next_call": {
                            "tool": "resolve_entity",
                            "arguments": {
                                "term": term,
                                "dataset": dataset,
                                "scope": scope,
                                "limit": app.result_limit(found.total),
                            },
                        },
                    }
                    if found.total > len(found.candidates)
                    else None
                ),
            )

        return await to_thread(work)

    @mcp.tool()
    @tool_guard
    async def find_neurons(
        dataset: str,
        type: str | None = None,
        side: str | None = None,
        super_class: str | None = None,
        cell_class: str | None = None,
        cell_sub_class: str | None = None,
        nerve: str | None = None,
        flow: str | None = None,
        hemilineage: str | None = None,
        morphology_group: str | None = None,
        top_nt: str | None = None,
        regex: bool = False,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Select neurons by annotation facets (anchor selection). `type` matches
        across cell_type AND hemibrain_type; `hemilineage` matches both the
        ito_lee and hartenstein schemes; set regex=true to treat values as regular
        expressions. Returns root IDs (as strings) plus which column matched each
        facet, the total count, and annotation coverage gaps in the selection.
        A selection that matches no neuron is status "ok_empty", never a plain
        empty list: if a VALUE matched nothing you get ranked near-misses, and if
        every facet matched but their combination does not exist you get each
        facet's own count so you can see which one to relax.
        A selection larger than `limit` returns status "ok_truncated" plus a
        `truncated` block carrying the exact total and the export_table call that
        writes the WHOLE selection to a file; the returned slice is mirror file
        order, so never analyse it as a sample."""
        key, cfg = app.dataset(dataset)
        mirror = app.require_mirror(key, cfg)

        values = {
            "type": type,
            "side": side,
            "super_class": super_class,
            "cell_class": cell_class,
            "cell_sub_class": cell_sub_class,
            "nerve": nerve,
            "flow": flow,
            "hemilineage": hemilineage,
            "morphology_group": morphology_group,
            "top_nt": top_nt,
        }
        requested = {k: v for k, v in values.items() if v is not None}
        if not requested:
            raise InputError(
                "No selection facet provided.",
                suggestions=[f"Pass at least one of: {', '.join(_FACET_PARAMETERS)}."],
            )
        lim = app.result_limit(limit)

        def work() -> dict[str, Any]:
            stamp = app.stamp(key, cfg)
            sel = select_by_facets(mirror, requested, regex, app.settings.fuzzy_score_cutoff)
            if sel.is_empty:
                message, suggestions = sel.empty_reason("the selection is empty")
                return empty_response(
                    dataset=key,
                    versions=stamp.as_dict(),
                    message=message,
                    query_echo={"dataset": dataset, "facets": sel.normalized, "regex": regex},
                    suggestions=suggestions,
                    filters_applied={"facets": sel.normalized, "regex": regex},
                    result=sel.empty_result(),
                )
            selected = sel.selected()
            total = len(selected)
            roots = format_root_ids(int(r) for r in selected["root_id"].head(lim))
            null_counts = selected[mirror.facet_columns()].isna().sum()
            coverage_gaps = {str(c): int(n) for c, n in null_counts.items() if n > 0}
            return ok_response(
                dataset=key,
                versions=stamp.as_dict(),
                result={
                    "root_ids": roots,
                    "total_matched": total,
                    "returned": len(roots),
                    "matched_facets": sel.matched_facets,
                    "annotation_coverage_gaps_in_selection": coverage_gaps,
                },
                filters_applied={"facets": sel.normalized, "regex": regex, "limit": lim},
                truncated=(
                    {
                        "returned": len(roots),
                        "total": total,
                        "selection_order": "annotation mirror file order - NOT ranked, so "
                        "the returned slice is not a defensible sample",
                        "next_step": "Re-run export_table with the same facets to write all "
                        f"{total} rows to a file; it takes the selection, not "
                        "a root ID list, so nothing is lost to this limit.",
                        "next_call": {
                            "tool": "export_table",
                            "arguments": {
                                "dataset": dataset,
                                "facets": sel.normalized,
                                "regex": regex,
                            },
                        },
                    }
                    if total > lim
                    else None
                ),
            )

        return await to_thread(work)
