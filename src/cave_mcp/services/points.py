"""xyz-point -> root ID resolution."""

from __future__ import annotations

from collections import Counter
from typing import Any

from cave_mcp.config import DatasetConfig, Settings
from cave_mcp.services.traversal_core import TraversalEngine


def resolve_point_to_root(
    settings: Settings,
    engine: TraversalEngine,
    cfg: DatasetConfig,
    version: int,
    point: list[float],
) -> dict[str, Any]:
    hw = settings.point_lookup_halfwidth
    x, y, z = point
    bbox = [[x - hw, y - hw, z - hw], [x + hw, y + hw, z + hw]]
    syn = engine.raw_synapses(cfg, version, bounding_box=bbox)
    method = (
        f"modal root ID among synapse partners within a +/-{hw}-unit box around the point "
        "(units are the synapse table's coordinate units); heuristic, not an exact "
        "supervoxel lookup - pass a supervoxel ID for exactness"
    )
    if syn.empty:
        return {
            "point": point,
            "resolved_root_id": None,
            "method": method,
            "note": "No synapses found in the search box; the point may be outside "
            "neuropil or in unsegmented space.",
        }
    counts: Counter[int] = Counter()
    for col in ("pre_pt_root_id", "post_pt_root_id"):
        if col in syn.columns:
            counts.update(int(v) for v in syn[col] if int(v) != 0)
    if not counts:
        return {
            "point": point,
            "resolved_root_id": None,
            "method": method,
            "note": "Only background (id 0) found near the point.",
        }
    top, n = counts.most_common(1)[0]
    return {
        "point": point,
        "resolved_root_id": str(top),
        "support_synapses": n,
        "method": method,
    }
