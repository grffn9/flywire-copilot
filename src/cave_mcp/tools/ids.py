"""Comprehensive identifier resolution, validity checking, and naming fallback."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeVar

from cave_mcp.errors import InputError, UpstreamError, tool_guard
from cave_mcp.models import ok_response
from cave_mcp.services.backend import to_thread
from cave_mcp.services.identifiers import parse_point, parse_root_ids, suspicious_ids
from cave_mcp.services.points import resolve_point_to_root
from cave_mcp.services.selection import search_mirror

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from cave_mcp.services.app_context import AppContext

# The established fallback sequence for naming: hemibrain type, cell type, then morphology label (supertype).
_NAME_TIERS = ("hemibrain_type", "cell_type", "supertype")

_CANDIDATES_PER_TIER = 3
_CANDIDATES_PER_NAME = 5

_T = TypeVar("_T")


def _padded(values: list[_T], length: int, filler: _T) -> list[_T]:
    """Returns a list of the specified length by padding with the filler or truncating."""
    if len(values) == length:
        return values
    return [*values[:length], *([filler] * max(0, length - len(values)))]


def register(mcp: FastMCP, app: AppContext) -> None:
    @mcp.tool()
    @tool_guard
    async def resolve_ids(
        dataset: str,
        ids: list[str] | None = None,
        points: list[str] | None = None,
        names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Validate and forward-map identifiers. `ids`: root IDs as decimal
        strings - each is checked for format, float64-corruption signature
        (trailing zeros), and staleness; stale IDs return BOTH the pinned ID and
        the suggested current ID(s). `points`: "x,y,z" strings resolved to root
        IDs (stated heuristic). `names`: resolved through the hemibrain-type ->
        cell-type -> morphology-label fallback, reporting which tier matched.
        Only this tool, get_neuron_summary and get_annotations check staleness;
        call it before connectivity tools when an ID may be old, because they
        report a stale ID as having no partners."""
        if not ids and not points and not names:
            raise InputError(
                "Provide at least one of: ids, points, names.",
                suggestions=[
                    'Example: {"ids": ["720575940624402173"], "dataset": "flywire_fafb_public"}'
                ],
            )
        n_requested = len(ids or []) + len(points or []) + len(names or [])
        if n_requested > app.settings.max_identifiers:
            raise InputError(
                f"{n_requested} identifiers exceeds the per-call limit of "
                f"{app.settings.max_identifiers}. This tool returns one row per "
                "identifier, so a larger call produces a response the agent cannot "
                "read - and a partially-read validity report is worse than none.",
                suggestions=[
                    f"Split the request into batches of "
                    f"{app.settings.max_identifiers} identifiers or fewer.",
                    "If you only need the annotations for a large population and not "
                    "the staleness check, use export_table - it does not validate "
                    "IDs, so it is not a substitute for batching this call.",
                ],
                details={
                    "identifiers_requested": n_requested,
                    "max_identifiers": app.settings.max_identifiers,
                },
            )
        key, cfg = app.dataset(dataset)

        def work() -> dict[str, Any]:
            stamp = app.stamp(key, cfg)
            out: dict[str, Any] = {}
            notes: list[str] = []

            if ids:
                parsed = parse_root_ids(ids)
                sus = set(suspicious_ids(parsed))
                latest: list[bool | None]
                try:
                    latest = list(app.backend.is_latest_roots(cfg.datastack, parsed))
                except UpstreamError:
                    latest = []
                    notes.append("Staleness check unavailable (chunked graph unreachable).")
                try:
                    stamps = app.backend.get_root_timestamps(cfg.datastack, parsed)
                except UpstreamError:
                    stamps = []
                    # Inform the user when timestamps cannot be queried to differentiate from
                    # roots lacking timestamps.
                    notes.append(
                        "Creation timestamps unavailable (chunked graph "
                        "unreachable); created_at is null for every row."
                    )
                # Handle incomplete responses gracefully without raising an exception.
                if 0 < len(latest) < len(parsed) or 0 < len(stamps) < len(parsed):
                    notes.append(
                        "The chunked graph answered for only part of the batch; "
                        "the remaining rows report is_latest=null."
                    )
                latest = _padded(latest, len(parsed), None)
                stamps = _padded(stamps, len(parsed), "")
                rows: list[dict[str, Any]] = []
                for i, rid in enumerate(parsed):
                    row: dict[str, Any] = {
                        "id": str(rid),
                        "format_valid": True,
                        "is_latest": latest[i],
                        "created_at": stamps[i] or None,
                    }
                    if str(rid) in sus:
                        row["warning"] = (
                            "ID ends in three+ zeros - the signature of float64 rounding. "
                            "It was likely corrupted by a numeric JSON round-trip upstream; "
                            "recover the exact ID from its source."
                        )
                    if latest[i] is False:
                        try:
                            current = app.backend.suggest_latest_roots(cfg.datastack, rid)
                            row["current_ids"] = [str(c) for c in current]
                            row["note"] = (
                                "Stale: this root was edited after your snapshot. Both IDs "
                                "returned - cite the pinned one with its version, use the "
                                "current one for live queries."
                            )
                        except UpstreamError:
                            row["current_ids"] = None
                    rows.append(row)
                out["ids"] = rows

            if points:
                out["points"] = [
                    resolve_point_to_root(
                        app.settings, app.engine, cfg, stamp.materialization_version, parse_point(p)
                    )
                    for p in points
                ]

            if names:
                mirror = app.require_mirror(key, cfg)
                unavailable = [t for t in _NAME_TIERS if t not in mirror.df.columns]
                if unavailable:
                    notes.append(
                        f"Naming tiers with no column in this annotation source: "
                        f"{unavailable}. The fallback ran over the remaining tiers "
                        "only."
                    )
                name_rows = []
                for name in names:
                    matched_tier = None
                    candidates: list[dict[str, Any]] = []
                    for tier_col in _NAME_TIERS:
                        if tier_col in unavailable:
                            continue
                        found = search_mirror(
                            mirror,
                            name,
                            tier_col,
                            app.settings.fuzzy_score_cutoff,
                            _CANDIDATES_PER_TIER,
                        ).candidates
                        exact = [c for c in found if c["match_kind"] == "exact"]
                        if exact:
                            matched_tier = tier_col
                            candidates = exact
                            break
                        candidates.extend(found)
                    name_rows.append(
                        {
                            "name": name,
                            "matched_tier": matched_tier,
                            "fallback_order": list(_NAME_TIERS),
                            "tiers_unavailable": unavailable,
                            "candidates": candidates[:_CANDIDATES_PER_NAME],
                            "note": None
                            if matched_tier
                            else ("No exact match at any tier; candidates are near-misses."),
                        }
                    )
                out["names"] = name_rows

            return ok_response(dataset=key, versions=stamp.as_dict(), result=out, notes=notes)

        return await to_thread(work)
