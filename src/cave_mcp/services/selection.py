"""Annotation-mirror search and faceted selection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from rapidfuzz import fuzz, process

from cave_mcp.errors import InputError
from cave_mcp.services.annotations_mirror import (
    FACET_ALIASES,
    TYPE_COLUMNS,
    AnnotationMirror,
    resolve_facet,
)
from cave_mcp.services.nt_vocab import canonical_nt_value

# Describes matched columns in user-facing feedback, differentiating authoritative
# nomenclature (like hemibrain types) from temporary morphology labels.
_TIER_BY_COLUMN = {
    "hemibrain_type": "hemibrain type",
    "cell_type": "cell type",
    "supertype": "temporary/morphology label",
}
_DEFAULT_TIER = "classification facet"

# Specifies facets that evaluate across multiple columns for selection purposes,
# in contrast to coalesced grouping.
_HEMILINEAGE_COLUMNS = ("ito_lee_hemilineage", "hartenstein_hemilineage")

# Defined match quality scores ensuring exact matches > substring matches > fuzzy matches.
_EXACT_QUALITY = 100.0
_SUBSTRING_QUALITY = 85.0
_MAX_FUZZY_QUALITY = 84.0

_FUZZY_MATCHES_PER_COLUMN = 5
_CANDIDATES_ON_FACET_MISS = 8


def _tier(column: str) -> str:
    return _TIER_BY_COLUMN.get(column, _DEFAULT_TIER)


@dataclass(frozen=True)
class MirrorSearch:
    """Encapsulates the results of a ranked vocabulary search.

    `total` is distinct from the displayed `candidates` length. This prevents
    display limits from misrepresenting the data existence (e.g., an exact hit
    being falsely reported as missing due to a limit of 0).
    """

    candidates: list[dict[str, Any]]
    total: int

    @property
    def missed(self) -> bool:
        """True if the search yielded zero total matches regardless of display limit."""
        return self.total == 0


def search_mirror(
    mirror: AnnotationMirror, term: str, scope: str | None, cutoff: int, limit: int
) -> MirrorSearch:
    """Searches for `term` across facet columns, ranking exact > substring > fuzzy matches.

    The search can be constrained by `scope`. No matches results in an empty
    result rather than an exception, delegating response handling to the caller.
    """
    needle = term.strip().lower()
    columns = mirror.facet_columns()
    if scope:
        resolved = resolve_facet(scope)
        if resolved not in columns:
            raise InputError(
                f"Unknown scope '{scope}'.",
                suggestions=[
                    f"Known facet columns: {columns}",
                    f"Facet aliases accepted here: {FACET_ALIASES}",
                ],
            )
        columns = [resolved]

    candidates: dict[tuple[str, str], dict[str, Any]] = {}

    def add(col: str, value: str, count: int, quality: float, kind: str) -> None:
        key = (col, value)
        if key not in candidates or candidates[key]["match_quality"] < quality:
            candidates[key] = {
                "field": col,
                "value": value,
                "live_count": count,
                "match_quality": round(quality, 1),
                "match_kind": kind,
                "tier": _tier(col),
            }

    for col in columns:
        lowered = mirror.value_index(col)
        if needle in lowered:
            value, count = lowered[needle]
            add(col, value, count, _EXACT_QUALITY, "exact")
        for low, (value, count) in lowered.items():
            if needle != low and needle in low:
                add(col, value, count, _SUBSTRING_QUALITY, "substring")
        matches = process.extract(
            needle,
            list(lowered),
            scorer=fuzz.WRatio,
            limit=_FUZZY_MATCHES_PER_COLUMN,
            score_cutoff=cutoff,
        )
        for low, score, _ in matches:
            value, count = lowered[low]
            add(col, value, count, min(float(score), _MAX_FUZZY_QUALITY), "fuzzy")

    ranked = sorted(
        candidates.values(),
        key=lambda x: (-x["match_quality"], -x["live_count"]),
    )
    # Prevent negative bounds from slicing from the end of the ranked list.
    return MirrorSearch(candidates=ranked[: max(limit, 0)], total=len(ranked))


@dataclass
class FacetSelection:
    """Represents a faceted selection from the annotation mirror.

    Used consistently across tools to encapsulate identified populations, bypassing
    the need to exchange full root ID lists in conversations.
    """

    frame: pd.DataFrame | None  # None when one facet matched nothing
    normalized: dict[str, str]
    matched_facets: dict[str, dict[str, int]] = field(default_factory=dict)
    failed_facet: str | None = None
    failed_value: str | None = None
    failed_columns: list[str] = field(default_factory=list)
    candidates: list[dict[str, Any]] = field(default_factory=list)

    @property
    def missed(self) -> bool:
        """Indicates if any provided facet value yielded zero matches."""
        return self.frame is None

    @property
    def is_empty(self) -> bool:
        """Evaluates whether the final selection contains any neurons.

        This covers both vocabulary misses and disjoint intersection sets.
        """
        return self.frame is None or self.frame.empty

    def root_ids(self) -> list[int]:
        """Returns a list of the selected root IDs, or an empty list if there's no selection."""
        if self.frame is None:
            return []
        return [int(r) for r in self.frame["root_id"]]

    def selected(self) -> pd.DataFrame:
        """Retrieves the DataFrame of selected rows; raises if empty."""
        if self.frame is None:
            raise ValueError("selection matched nothing - check `is_empty` first")
        return self.frame

    def echo(self, regex: bool) -> dict[str, Any]:
        """Generates a summary of the selection criteria and counts."""
        return {
            "facets": self.normalized,
            "regex": regex,
            "matched": 0 if self.frame is None else len(self.frame),
        }

    def miss_message(self, consequence: str) -> str:
        """Formats a message detailing a missing facet and its consequence on the operation."""
        return (
            f"Facet {self.failed_facet}='{self.failed_value}' matched no neuron "
            f"(columns searched: {self.failed_columns}), so {consequence}."
        )

    def empty_reason(self, consequence: str) -> tuple[str, list[str]]:
        """Generates feedback for an empty result set based on the type of failure.

        Provides vocabulary suggestions for unrecognized terms or context
        for disjoint conjunctions where no data aligns.
        """
        if self.missed:
            return self.miss_message(consequence), MISS_SUGGESTIONS
        # Only reachable with two or more facets: a single facet reaches this
        # object at all only by matching at least one row.
        return (
            f"Every facet matched neurons on its own, but no neuron carries all of "
            f"{self.normalized} at once, so {consequence}.",
            EMPTY_CONJUNCTION_SUGGESTIONS,
        )

    def empty_result(self) -> dict[str, Any]:
        """Constructs a detailed result dictionary tailored to the type of empty response."""
        if self.missed:
            return {"candidates": self.candidates}
        return {"matched_facets_before_intersection": self.matched_facets}


MISS_SUGGESTIONS = [
    "Pick one of the near-miss candidates in result.candidates and re-run.",
    "Or call resolve_entity first to settle the vocabulary.",
]

EMPTY_CONJUNCTION_SUGGESTIONS = [
    "Drop one facet and re-run; result.matched_facets_before_intersection shows "
    "how many neurons each facet matched on its own.",
    "A laterality or side facet is the usual culprit - some types exist on one side only.",
    "If every facet is right, this is a real finding: no neuron in this dataset "
    "carries that combination at this annotation version.",
]


def _facet_columns(mirror_columns: set[str], facet: str) -> list[str]:
    if facet == "type":
        return [c for c in TYPE_COLUMNS if c in mirror_columns]
    if facet == "hemilineage":
        return [c for c in _HEMILINEAGE_COLUMNS if c in mirror_columns]
    col = resolve_facet(facet)
    return [col] if col in mirror_columns else []


def _match_column(series: pd.Series, value: str, regex: bool) -> pd.Series:
    text = series.astype("string")
    if not regex:
        return (text.str.lower() == value.lower()).fillna(False)
    try:
        return text.str.contains(value, case=False, na=False, regex=True)
    except Exception as exc:  # re.error, and pandas' wrappers around it
        raise InputError(
            f"'{value}' is not a valid regular expression: {exc}",
            suggestions=[
                "Escape the regex metacharacters, or drop regex=true for a "
                "literal, case-insensitive match.",
            ],
        ) from exc


def select_by_facets(
    mirror: AnnotationMirror,
    requested: dict[str, str],
    regex: bool,
    fuzzy_cutoff: int,
) -> FacetSelection:
    """Applies a logical AND across requested facets. A miss in any single facet yields a None frame."""
    df = mirror.df
    columns = set(df.columns)
    normalized = dict(requested)
    if "top_nt" in normalized and not regex:
        # Either NT vocabulary is accepted; the mirror stores the long form.
        normalized["top_nt"] = canonical_nt_value(normalized["top_nt"])

    mask = pd.Series(True, index=df.index)
    matched_facets: dict[str, dict[str, int]] = {}
    for facet, value in normalized.items():
        cols = _facet_columns(columns, facet)
        if not cols:
            raise InputError(
                f"Facet '{facet}' has no backing column in the annotation mirror.",
                suggestions=[f"Available facets: {mirror.facet_columns()}"],
            )
        facet_mask = pd.Series(False, index=df.index)
        per_col: dict[str, int] = {}
        for col in cols:
            col_mask = _match_column(df[col], value, regex)
            n = int(col_mask.sum())
            if n:
                per_col[col] = n
            facet_mask |= col_mask
        if not per_col:
            return FacetSelection(
                frame=None,
                normalized=normalized,
                matched_facets=matched_facets,
                failed_facet=facet,
                failed_value=value,
                failed_columns=cols,
                candidates=search_mirror(
                    mirror, value, None, fuzzy_cutoff, _CANDIDATES_ON_FACET_MISS
                ).candidates,
            )
        matched_facets[facet] = per_col
        mask &= facet_mask
    return FacetSelection(frame=df[mask], normalized=normalized, matched_facets=matched_facets)
