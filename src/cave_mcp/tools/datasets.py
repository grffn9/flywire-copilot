"""Module to run query comparisons across different datasets."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from cave_mcp.config import DatasetConfig
from cave_mcp.errors import CaveMcpError, InputError, tool_guard
from cave_mcp.models import ok_response
from cave_mcp.services.backend import to_thread
from cave_mcp.services.crosswalk import load_field_map, map_query
from cave_mcp.services.nt_vocab import canonical_nt_value

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from cave_mcp.services.app_context import AppContext


def register(mcp: FastMCP, app: AppContext) -> None:
    @mcp.tool()
    @tool_guard
    async def compare_datasets(
        facets: dict[str, str],
        datasets: list[str],
    ) -> dict[str, Any]:
        """Run one faceted neuron-selection query across two or more datasets and
        return a difference report. Facets use FlyWire vocabulary (e.g.
        {"super_class": "descending"}); they are translated per dataset via the
        field/value crosswalk and EVERY mapping applied is reported. Also reports
        which side of the comparison is CAVE-mediated. This covers
        correspondence-building for CAVE-hosted datasets, not template
        registration or non-CAVE datasets (known scope boundary)."""
        if len(datasets) < 2:
            raise InputError(
                "compare_datasets needs at least two datasets.",
                suggestions=[f"Known datasets: {sorted(app.settings.datasets)}"],
            )
        if not facets:
            raise InputError(
                "facets is empty.",
                suggestions=['Example: {"super_class": "descending"}'],
            )
        _reject_duplicate_datasets(app, datasets)

        def work() -> dict[str, Any]:
            field_map = load_field_map()
            entries: dict[str, Any] = {}
            counts: dict[str, int | None] = {}
            for name in datasets:
                try:
                    key, cfg = app.dataset(name)
                    mapped, report = map_query(facets, cfg.family, field_map)
                    entry: dict[str, Any] = {
                        "dataset": key,
                        "vocabulary_family": cfg.family,
                        "mapped_query": mapped,
                        "mappings_applied": report,
                        "cave_mediated": True,
                    }
                    if cfg.annotation_source == "mirror":
                        stamp = app.stamp(key, cfg)
                        entry["versions"] = stamp.as_dict()
                        count, unbacked, unmatched = _count_matches(app, key, cfg, mapped)
                        entry["matched_count"] = count
                        entry["status"] = "ok" if count is not None else "unavailable"
                        if unbacked:
                            # A translated field with no column here would score
                            # zero and read as a real biological difference.
                            entry["reason"] = (
                                f"Fields with no column in this dataset's annotation "
                                f"source: {unbacked}. A count would be a false zero, so "
                                "none is reported."
                            )
                        elif unmatched:
                            entry["warning"] = (
                                f"No neuron in this dataset has {unmatched}, so the zero may "
                                "only mean a misspelled value. Check it with resolve_entity."
                            )
                    else:
                        entry["status"] = "unavailable"
                        entry["reason"] = (
                            "No annotation source is wired for this dataset in this server "
                            "version; the translated query is shown so it can be run "
                            "elsewhere. This is a capability boundary, not an empty result."
                        )
                        entry["matched_count"] = None
                    entries[key] = entry
                    counts[key] = entry["matched_count"]
                except CaveMcpError as exc:
                    entries[name] = {"status": "error", **exc.payload()["error"]}
                    counts[name] = None

            resolved = {k: v for k, v in counts.items() if v is not None}
            difference: dict[str, Any] = {"counts": counts}
            if len(resolved) >= 2:
                vals = list(resolved.values())
                difference["max_abs_difference"] = max(vals) - min(vals)
            comparable = [k for k, v in counts.items() if v is not None]
            return ok_response(
                dataset=",".join(entries.keys()),
                versions=None,
                result={
                    "per_dataset": entries,
                    "difference_report": difference,
                    "comparable_datasets": comparable,
                },
                filters_applied={"facets": facets},
                notes=[
                    "Counts are only comparable between datasets with status 'ok'. "
                    "Field/value translations are listed per dataset in "
                    "mappings_applied - review them before citing the comparison.",
                ],
            )

        return await to_thread(work)


def _reject_duplicate_datasets(app: AppContext, datasets: list[str]) -> None:
    """Ensures datasets to compare resolve to distinct targets, preventing self-comparison through aliases."""
    seen: dict[str, list[str]] = {}
    for name in datasets:
        try:
            key, _ = app.dataset(name)
        except CaveMcpError:
            continue
        seen.setdefault(key, []).append(name)
    duplicated = {k: v for k, v in seen.items() if len(v) > 1}
    if duplicated:
        raise InputError(
            f"These dataset names refer to the same dataset: {duplicated}. "
            "Comparing a dataset with itself cannot show a difference.",
            suggestions=[
                f"Name two DIFFERENT datasets; known: {sorted(app.settings.datasets)}.",
                "Aliases resolve to a canonical dataset - see the cave://datasets "
                "resource for which alias belongs to which.",
            ],
            details={"duplicate_datasets": duplicated},
        )


def _count_matches(
    app: AppContext, key: str, cfg: DatasetConfig, mapped: dict[str, str]
) -> tuple[int | None, list[str], dict[str, str]]:
    """(count, fields with no column, values no neuron has). The count is None when a field has
    no column, so that never reads as a real zero."""
    df = app.require_mirror(key, cfg).df
    unbacked = [f for f in mapped if f not in df.columns]
    if unbacked:
        return None, unbacked, {}
    mask = pd.Series(True, index=df.index)
    unmatched: dict[str, str] = {}
    for field, value in mapped.items():
        wanted = canonical_nt_value(value) if field == "top_nt" else value
        matches = (df[field].astype("string").str.lower() == wanted.lower()).fillna(False)
        if not matches.any():
            unmatched[field] = value
        mask &= matches
    return int(mask.sum()), [], unmatched
