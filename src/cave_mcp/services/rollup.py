"""Annotation roll-up: a partner edge list -> per-cell-type totals."""

from __future__ import annotations

from typing import Any

import pandas as pd

from cave_mcp.errors import InputError
from cave_mcp.services.annotations_mirror import (
    FACET_ALIASES,
    TYPE_COLUMNS,
    AnnotationMirror,
    resolve_facet,
)

# Represents partners absent from the annotation mirror. Preserved to ensure
# accurate reflection of unlabelled segment traffic in connection rankings.
UNANNOTATED = "(unannotated)"

# 'type' is a virtual column that merges 'cell_type' and 'hemibrain_type' to ensure
# mutually exclusive grouping. (Unlike selection, where a neuron can match multiple
# labels, grouping requires each neuron to fall into a single category).
COALESCED_TYPE = "type"

_EDGE_COLUMNS = ("partner", "seed", "syn_count")


def resolve_group_by(mirror: AnnotationMirror, name: str) -> str:
    """Maps a public group_by identifier to the corresponding annotation column or COALESCED_TYPE."""
    key = name.strip().lower()
    if key == COALESCED_TYPE:
        return COALESCED_TYPE
    columns = mirror.facet_columns()
    col = resolve_facet(key)
    if col not in columns:
        # We explicitly list aliases as accepted options so agents can easily
        # map them from search fields (e.g., morphology_group).
        aliases = [a for a, backing in FACET_ALIASES.items() if backing in columns]
        raise InputError(
            f"Cannot group partners by '{name}'.",
            suggestions=[
                f"Known grouping fields: {[COALESCED_TYPE, *columns]}",
                f"Also accepted, as aliases: {aliases}"
                if aliases
                else "No facet aliases are available for this annotation source.",
                "'type' coalesces cell_type then hemibrain_type so each neuron falls "
                "in exactly one group; 'cell_type' uses that column alone.",
            ],
        )
    return col


def group_labels(mirror: AnnotationMirror, partner_ids: list[int], group_by: str) -> pd.Series:
    """Maps root IDs to their group labels, returned as a pandas Series.

    Roots missing from the mirror are omitted, while present but unlabelled
    roots are mapped to NA. Both cases resolve to UNANNOTATED later, but are
    tracked separately for coverage metrics.
    """
    rows = mirror.lookup_roots(partner_ids)
    if group_by == COALESCED_TYPE:
        cols = [c for c in TYPE_COLUMNS if c in rows.columns]
        if not cols:
            raise InputError(
                f"The annotation mirror carries none of {list(TYPE_COLUMNS)}, so "
                "group_by='type' cannot be applied.",
                suggestions=[f"Group by one of: {mirror.facet_columns()}"],
            )
        label = rows[cols[0]].astype("string")
        for c in cols[1:]:
            label = label.fillna(rows[c].astype("string"))
    else:
        label = rows[group_by].astype("string")
    out = pd.Series(label.to_numpy(), index=pd.Index(rows["root_id"].to_numpy()), dtype="string")
    return out[~out.index.duplicated(keep="first")]


def rollup(
    edges: pd.DataFrame,
    labels: pd.Series,
    *,
    n_seed_neurons: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Aggregates edge rows into ranked groups based on total synapses.

    Returns a tuple of (groups, totals). Groups include dual normalizations to
    distinguish between average synapses across the entire seed population versus
    only the seeds that actually form connections.
    """
    missing = [c for c in _EDGE_COLUMNS if c not in edges.columns]
    if missing:
        raise ValueError(f"rollup needs columns {_EDGE_COLUMNS}; missing {missing}")

    df = edges.loc[:, list(_EDGE_COLUMNS)].copy()
    mapped = df["partner"].map(labels)
    in_mirror = df["partner"].isin(labels.index)
    df["group"] = mapped.astype(object).where(mapped.notna(), UNANNOTATED)

    grouped = (
        df.groupby("group", sort=False)
        .agg(
            total_synapses=("syn_count", "sum"),
            n_partner_cells=("partner", "nunique"),
            n_seed_cells_connected=("seed", "nunique"),
            n_edges=("syn_count", "size"),
        )
        .reset_index()
    )
    total_syn = int(grouped["total_synapses"].sum())

    groups: list[dict[str, Any]] = []
    for row in grouped.to_dict("records"):
        total = int(row["total_synapses"])
        connected = int(row["n_seed_cells_connected"])
        partner_cells = int(row["n_partner_cells"])
        # With incoming edge frames already grouped by pre/post, n_edges precisely
        # reflects the observed pair count, bounded by possible_pairs.
        observed_pairs = int(row["n_edges"])
        possible_pairs = partner_cells * connected
        groups.append(
            {
                "group": str(row["group"]),
                "total_synapses": total,
                "n_partner_cells": partner_cells,
                "n_seed_cells_connected": connected,
                "n_edges": observed_pairs,
                "possible_pairs": possible_pairs,
                # The explicit verdict of connection saturation. Explicitly comparing
                # observed vs possible pairs clarifies connectivity density better than
                # presenting raw counts alone.
                "pair_pattern": "complete" if observed_pairs == possible_pairs else "partial",
                "mean_syn_per_seed_cell": round(total / n_seed_neurons, 2)
                if n_seed_neurons
                else 0.0,
                "mean_syn_per_connected_seed_cell": round(total / connected, 2)
                if connected
                else 0.0,
                "pct_of_direction_synapses": round(100.0 * total / total_syn, 2)
                if total_syn
                else 0.0,
            }
        )
    groups.sort(key=lambda g: (-g["total_synapses"], g["group"]))

    unannotated = next((g["total_synapses"] for g in groups if g["group"] == UNANNOTATED), 0)
    totals = {
        "groups": len(groups),
        "synapses": total_syn,
        "partner_cells": int(df["partner"].nunique()),
        "seed_cells_connected": int(df["seed"].nunique()),
        "unannotated_synapses": int(unannotated),
        "unannotated_pct": round(100.0 * unannotated / total_syn, 2) if total_syn else 0.0,
        "partner_cells_absent_from_mirror": int(df.loc[~in_mirror, "partner"].nunique()),
        "partner_cells_in_mirror_without_label": int(
            df.loc[in_mirror & mapped.isna(), "partner"].nunique()
        ),
    }
    return groups, totals


def normalization_note(group_by: str, n_seed_neurons: int) -> str:
    field = "cell_type coalesced with hemibrain_type" if group_by == COALESCED_TYPE else group_by
    return (
        f"Grouped by {field} over {n_seed_neurons} seed neurons. total_synapses is the "
        f"summed count across the whole seed population; mean_syn_per_seed_cell divides "
        f"by all {n_seed_neurons} seeds, mean_syn_per_connected_seed_cell only by the "
        f"seeds that actually connect. Quote which one you used."
    )


def unthresholded_note(*, auto: bool) -> str:
    """Provides a warning note when roll-ups are executed with min_synapses=1.

    Ensures users are aware that counts will deviate from the standard 5+ threshold
    convention used in Codex and FlyWire literature.
    """
    lead = (
        "min_synapses defaulted to 1 because this is an annotation-level roll-up"
        if auto
        else "min_synapses=1"
    )
    return (
        f"{lead}, so group totals are UNTHRESHOLDED: they include neuron pairs below "
        "the 5-synapse cut that FlyWire and Codex use to define a 'connection', and "
        "will therefore run higher than the figure Codex shows for the same query. "
        "How much higher is a property of THIS query's per-pair distribution, not a "
        "conversion factor: it was measured at ~25% for Mi1 inputs on v783, which is "
        "one datapoint. Re-run at min_synapses=5 to see the gap for the query in "
        "hand rather than scaling this one. Comparing across SOURCES is a different "
        "question - a CAVE recomputation can land either side of a mirror total at "
        "any threshold. That cut is a precision filter on per-PAIR claims and biases "
        "type-level sums against wide-field partners, which is why it is not applied "
        "here. Pass min_synapses=5 for Codex-comparable numbers."
    )


def threshold_bias_note(min_synapses: int) -> str:
    return (
        f"min_synapses={min_synapses} was applied per neuron PAIR before grouping. A "
        "columnar partner contributing a few synapses to each of many cells is real "
        "type-level connectivity that this threshold removes: for an unbiased roll-up "
        "pass min_synapses=1 and threshold the group totals instead."
    )
