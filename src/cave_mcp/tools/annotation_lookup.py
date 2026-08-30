"""Module for fetching and reporting neuron annotations, including coverage gaps."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from cave_mcp.config import DatasetConfig
from cave_mcp.errors import UpstreamError, tool_guard
from cave_mcp.models import ok_response
from cave_mcp.services.annotations_mirror import AnnotationMirror, split_annotations
from cave_mcp.services.backend import to_thread
from cave_mcp.services.identifiers import classify_identifier
from cave_mcp.services.points import resolve_point_to_root
from cave_mcp.services.selection import search_mirror

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from cave_mcp.services.app_context import AppContext

# Max number of alternative candidates to propose if a name is provided instead of an ID.
_NAME_CANDIDATES = 8


def _resolve_segment_id(
    app: AppContext,
    cfg: DatasetConfig,
    mirror: AnnotationMirror,
    segment_id: int,
    identifier: str,
    notes: list[str],
) -> tuple[int, pd.DataFrame]:
    """Resolves a numeric identifier to its root ID and associated mirror rows, checking if it might be a supervoxel if missing from the mirror."""
    rows = mirror.lookup_roots([segment_id])
    if not rows.empty:
        return segment_id, rows
    try:
        roots = app.backend.get_roots(cfg.datastack, [segment_id])
    except UpstreamError:
        notes.append("Could not check the supervoxel interpretation (chunked graph unreachable).")
        return segment_id, rows
    if roots and roots[0] not in (0, segment_id):
        notes.append(f"Interpreted {identifier} as a SUPERVOXEL id; its root is {roots[0]}.")
        return roots[0], mirror.lookup_roots([roots[0]])
    return segment_id, rows


def register(mcp: FastMCP, app: AppContext) -> None:
    @mcp.tool()
    @tool_guard
    async def get_annotations(identifier: str, dataset: str) -> dict[str, Any]:
        """All annotations for one neuron. The identifier is polymorphic: a root
        ID (decimal string), a supervoxel ID, an xyz point "x,y,z", or a cell
        type name. Fields with no annotation are listed as coverage_gaps rather
        than dropped. The annotation version is reported separately from the
        materialization version."""
        kind, parsed = classify_identifier(identifier)
        key, cfg = app.dataset(dataset)
        mirror = app.require_mirror(key, cfg)

        def work() -> dict[str, Any]:
            stamp = app.stamp(key, cfg)
            notes: list[str] = []

            if kind == "name":
                candidates = search_mirror(
                    mirror, parsed, None, app.settings.fuzzy_score_cutoff, _NAME_CANDIDATES
                ).candidates
                return ok_response(
                    dataset=key,
                    versions=stamp.as_dict(),
                    result={
                        "identifier_kind": "name",
                        "resolution_candidates": candidates,
                    },
                    notes=[
                        "The identifier is a name, not an ID. Pick a candidate and use "
                        "find_neurons to get root IDs, then call get_annotations on one."
                    ],
                )

            # Determine the root ID and fetch mirror rows based on the identifier type.
            if kind == "point":
                resolved = resolve_point_to_root(
                    app.settings, app.engine, cfg, stamp.materialization_version, parsed
                )
                notes.append(f"Point resolution method: {resolved['method']}")
                if resolved.get("resolved_root_id") is None:
                    return ok_response(
                        dataset=key,
                        versions=stamp.as_dict(),
                        result={"identifier_kind": "point", **resolved},
                        notes=notes,
                    )
                root_id = int(resolved["resolved_root_id"])
                rows = mirror.lookup_roots([root_id])
            else:
                root_id, rows = _resolve_segment_id(
                    app, cfg, mirror, int(parsed), identifier, notes
                )

            is_latest: bool | None = None
            try:
                is_latest = app.backend.is_latest_roots(cfg.datastack, [root_id])[0]
            except UpstreamError:
                notes.append("Liveness check unavailable (chunked graph unreachable).")

            if rows.empty:
                return ok_response(
                    dataset=key,
                    versions=stamp.as_dict(),
                    result={
                        "identifier_kind": kind,
                        "root_id": str(root_id),
                        "annotations": {},
                        "coverage_gaps": ["<entire neuron: not present in the annotation mirror>"],
                        "is_latest_root": is_latest,
                    },
                    notes=[
                        *notes,
                        "This root carries NO annotations in the mirror - it exists but "
                        "is unannotated (or the ID is stale / from another "
                        "materialization). Run resolve_ids to check staleness. Do not "
                        "treat it as absent from the dataset.",
                    ],
                )

            annotations, gaps = split_annotations(rows.iloc[0], rows.columns)
            return ok_response(
                dataset=key,
                versions=stamp.as_dict(),
                result={
                    "identifier_kind": kind,
                    "root_id": str(root_id),
                    "annotations": annotations,
                    "coverage_gaps": gaps,
                    "is_latest_root": is_latest,
                },
                notes=notes,
            )

        return await to_thread(work)
