"""Truncation guard and counted-exclusion edge aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from cave_mcp.config import Settings
from cave_mcp.errors import TruncationError, UpstreamError

# Failsafe values for a manually elevated row_cap.
# If the operator increases row_cap beyond server-enforced limits, these round
# numbers serve as a heuristic to detect silent upstream truncation.
_SUSPICIOUS_ROW_COUNTS = (500_000, 1_000_000)

# The two columns every synapse frame must carry to be aggregable into edges.
PRE_COLUMN = "pre_pt_root_id"
POST_COLUMN = "post_pt_root_id"
# The materialization engine's per-row primary key.
SYNAPSE_ID_COLUMN = "id"

EDGE_COLUMNS = ("pre", "post", "syn_count")


def empty_edges() -> pd.DataFrame:
    """Returns an empty DataFrame structured with correct edge columns and dtypes, preventing unwanted type coercion when concatenated."""
    return pd.DataFrame({c: pd.Series(dtype="int64") for c in EDGE_COLUMNS})


def empty_synapses() -> pd.DataFrame:
    """Creates a zero-row dataframe representing an empty synapse result.

    Includes expected ID columns to ensure downstream operations, like `aggregate_edges`,
    treat it as a valid empty response rather than a schema anomaly.
    """
    return pd.DataFrame(
        {c: pd.Series(dtype="int64") for c in (SYNAPSE_ID_COLUMN, PRE_COLUMN, POST_COLUMN)}
    )


def dedupe_synapses(df: pd.DataFrame) -> pd.DataFrame:
    """Removes duplicate rows that arise from querying both pre and post sides of the same seeds.

    Deduplication relies exclusively on the synapse ID column to avoid unhashable type errors
    with position array columns. If no ID column is present, the dataframe is returned as-is.
    """
    if SYNAPSE_ID_COLUMN not in df.columns:
        return df
    return df[~df[SYNAPSE_ID_COLUMN].duplicated()]


def check_truncation(df: pd.DataFrame, settings: Settings, context: str) -> None:
    n = len(df)
    if n >= settings.row_cap or n in _SUSPICIOUS_ROW_COUNTS:
        raise TruncationError(
            f"Query for {context} returned {n} rows, at/above the server row cap "
            f"({settings.row_cap}). The result would be silently incomplete and synapse "
            "rows return in random order, so paging cannot recover the remainder.",
            suggestions=[
                "Raise min_synapses to cut weak edges before aggregation.",
                "Restrict the seed population (fewer root IDs per call).",
                "Reduce traversal depth, or add a per-hop annotation filter.",
            ],
            details={"rows_returned": n, "row_cap": settings.row_cap},
        )


@dataclass
class EdgeAggregation:
    """Aggregated edges plus the exclusion report."""

    edges: pd.DataFrame  # columns: pre, post, syn_count
    filters_applied: dict[str, Any]
    excluded: dict[str, int]


def aggregate_edges(
    syn: pd.DataFrame,
    settings: Settings,
    *,
    min_synapses: int,
    cleft_threshold: int | None = None,
) -> EdgeAggregation:
    """Aggregates individual synapses into per-edge structures, applying standard filters.

    Explicitly tracks counts for excluded items:
      - low cleft scores
      - autapses
      - background segments (ID 0)
      - edges below the min_synapses threshold
    """
    if cleft_threshold is None:
        cleft_threshold = settings.cleft_score_threshold

    df = syn
    excluded: dict[str, int] = {}
    filters: dict[str, Any] = {
        "min_synapses": min_synapses,
        "autapses_removed": True,
        "background_id_0_removed": True,
    }

    missing = [c for c in (PRE_COLUMN, POST_COLUMN) if c not in df.columns]
    if missing:
        # Empty frames denote zero hits. Frames containing rows but lacking ID columns
        # indicate an unexpected schema change and raise an error.
        if not df.empty:
            raise UpstreamError(
                f"Synapse frame carries {len(df)} rows but is missing {missing} "
                f"(columns: {list(df.columns)[:20]}).",
                suggestions=[
                    "The synapse table schema may have changed upstream; "
                    "read the cave://{dataset}/tables resource."
                ],
            )
        filters["cleft_score_threshold"] = cleft_threshold
        excluded.update(
            {
                "synapses_cleft_score_low": 0,
                "synapses_autapse": 0,
                "synapses_background_id_0": 0,
                "edges_below_min_synapses": 0,
            }
        )
        return EdgeAggregation(edges=empty_edges(), filters_applied=filters, excluded=excluded)

    if "cleft_score" in df.columns:
        keep = df["cleft_score"] > cleft_threshold
        excluded["synapses_cleft_score_low"] = int((~keep).sum())
        filters["cleft_score_threshold"] = cleft_threshold
        df = df[keep]
    elif df.empty:
        # For an empty dataframe without a cleft_score column, assume the threshold was applied
        # conceptually, keeping metrics consistent regardless of empty result chunks.
        filters["cleft_score_threshold"] = cleft_threshold
    else:
        # If the dataframe has rows but lacks a cleft_score column, indicate
        # that filtering was impossible.
        filters["cleft_score_threshold"] = None

    autapse = df[PRE_COLUMN] == df[POST_COLUMN]
    excluded["synapses_autapse"] = int(autapse.sum())
    df = df[~autapse]

    background = (df[PRE_COLUMN] == 0) | (df[POST_COLUMN] == 0)
    excluded["synapses_background_id_0"] = int(background.sum())
    df = df[~background]

    if df.empty:
        excluded["edges_below_min_synapses"] = 0
        return EdgeAggregation(edges=empty_edges(), filters_applied=filters, excluded=excluded)

    edges = (
        df.groupby([PRE_COLUMN, POST_COLUMN], as_index=False)
        .size()
        .rename(columns={PRE_COLUMN: "pre", POST_COLUMN: "post", "size": "syn_count"})
    )
    weak = edges["syn_count"] < min_synapses
    excluded["edges_below_min_synapses"] = int(weak.sum())
    edges = edges[~weak].sort_values("syn_count", ascending=False).reset_index(drop=True)

    return EdgeAggregation(edges=edges, filters_applied=filters, excluded=excluded)
