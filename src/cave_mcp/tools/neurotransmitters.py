"""get_neurotransmitters."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from cave_mcp.errors import InputError, UpstreamError, tool_guard
from cave_mcp.models import empty_response, ok_response
from cave_mcp.services.backend import to_thread
from cave_mcp.services.guards import POST_COLUMN, PRE_COLUMN
from cave_mcp.services.identifiers import parse_root_ids
from cave_mcp.services.nt_vocab import NT_COLUMNS

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from cave_mcp.services.app_context import AppContext

_RULES = {
    "majority": (
        "per-synapse argmax over NT probability columns, restricted to synapses with "
        "cleft_score above the threshold, then per-neuron majority vote (default)"
    ),
    "avg_confidence": (
        "per-neuron mean of each NT probability column over synapses above the cleft "
        "threshold, then argmax of the means (fafbseg-style)"
    ),
}


def _call_for_neuron(
    root_id: int, rows: pd.DataFrame | None, nt_columns: list[str], rule: str
) -> dict[str, Any]:
    """Computes a single neurotransmitter prediction from a neuron's output synapses.

    Neurons lacking valid synapses above the threshold are kept in the results with
    top_nt=None along with a reason. This ensures we differentiate between neurons
    that were queried but had no results, versus those that weren't queried.
    """
    if rows is None or rows.empty:
        return {
            "root_id": str(root_id),
            "top_nt": None,
            "n_synapses_used": 0,
            "note": "no output synapses above threshold",
        }
    # Remove synapses lacking neurotransmitter predictions prior to taking the argmax.
    # This prevents NaN issues in newer pandas versions and avoids skewing the denominator.
    probabilities = rows[nt_columns].astype(float)
    probabilities = probabilities[probabilities.notna().any(axis=1)]
    n = len(probabilities)
    unpredicted = len(rows) - n
    if n == 0:
        return {
            "root_id": str(root_id),
            "top_nt": None,
            "n_synapses_used": 0,
            "synapses_without_nt_prediction": unpredicted,
            "note": "output synapses exist above threshold but none carries a "
            "neurotransmitter prediction",
        }

    row: dict[str, Any] = {"root_id": str(root_id), "n_synapses_used": n}
    if unpredicted:
        row["synapses_without_nt_prediction"] = unpredicted
    if rule == "majority":
        votes = probabilities.idxmax(axis=1).value_counts()
        row["top_nt"] = str(votes.index[0])
        row["majority_fraction"] = round(float(votes.iloc[0]) / n, 4)
        row["votes"] = {str(k): int(v) for k, v in votes.items()}
        return row
    means = probabilities.mean()
    row["top_nt"] = str(means.idxmax())
    row["mean_confidence"] = round(float(means.max()), 4)
    # Exclude transmitters that don't have valid values instead of outputting NaN,
    # ensuring the resulting JSON is strictly valid.
    row["mean_by_nt"] = {str(k): round(float(v), 4) for k, v in means.items() if pd.notna(v)}
    return row


def register(mcp: FastMCP, app: AppContext) -> None:
    @mcp.tool()
    @tool_guard
    async def get_neurotransmitters(
        root_ids: list[str],
        dataset: str,
        rule: str = "majority",
    ) -> dict[str, Any]:
        """Aggregate per-synapse neurotransmitter predictions into a per-neuron
        call, for the OUTPUT synapses of each neuron (NT is a presynaptic
        property). rule: 'majority' (default) or 'avg_confidence'. The exact
        aggregation rule is always restated in the response; different published
        libraries use different rules and get different answers from the same
        table. Root IDs are decimal strings."""
        # Filter out duplicate IDs to avoid generating redundant rows in the output
        # and needlessly consuming the response budget.
        ids = list(dict.fromkeys(parse_root_ids(root_ids)))
        key, cfg = app.dataset(dataset)
        if rule not in _RULES:
            raise InputError(
                f"Unknown rule '{rule}'.",
                suggestions=[f"Known rules: {dict(_RULES)}"],
            )

        def work() -> dict[str, Any]:
            stamp = app.stamp(key, cfg)
            syn = app.engine.raw_synapses(cfg, stamp.materialization_version, pre_ids=ids)
            present = [c for c in NT_COLUMNS if c in syn.columns]
            # Queries with no hits might return an empty dataframe without columns.
            # This indicates the neurons lack output synapses rather than implying
            # a schema issue, so it's handled as an empty response later.
            if not present and not syn.empty:
                raise InputError(
                    f"Synapse table '{cfg.synapse_table}' carries no NT probability "
                    "columns, so no aggregation rule can be applied.",
                    suggestions=[
                        "Use a dataset whose synapse table includes NT "
                        "predictions (flywire_fafb_public: synapses_nt_v1)."
                    ],
                )
            if not syn.empty and PRE_COLUMN not in syn.columns:
                # Ensure the ID column is present. If it's missing from a populated dataframe,
                # the upstream schema has likely changed.
                raise UpstreamError(
                    f"Synapse frame carries {len(syn)} rows but no '{PRE_COLUMN}' "
                    f"column (columns: {list(syn.columns)[:20]}).",
                    suggestions=[
                        "The synapse table schema may have changed upstream; "
                        "read the cave://{dataset}/tables resource."
                    ],
                )
            thr = app.settings.cleft_score_threshold
            excluded: dict[str, int] = {}
            if "cleft_score" in syn.columns:
                keep = syn["cleft_score"] > thr
                excluded["synapses_cleft_score_low"] = int((~keep).sum())
                syn = syn[keep]
            if PRE_COLUMN in syn.columns and POST_COLUMN in syn.columns:
                autapse = syn[PRE_COLUMN] == syn[POST_COLUMN]
                excluded["synapses_autapse"] = int(autapse.sum())
                syn = syn[~autapse]
                background = syn[POST_COLUMN] == 0
                excluded["synapses_background_id_0"] = int(background.sum())
                syn = syn[~background]

            filters = {
                "cleft_score_threshold": thr,
                "autapses_removed": True,
                "background_id_0_removed": True,
                "rule": rule,
                "rule_statement": _RULES[rule],
            }
            # Process the dataframe in a single pass grouped by presynaptic ID to avoid quadratic
            # scaling. We convert the groupby key to a string before casting to int to handle
            # heterogeneous types.
            # The PRE_COLUMN check prevents errors on empty frames resulting from zero-hit queries.
            by_neuron: dict[int, pd.DataFrame] = (
                {int(str(rid)): rows for rid, rows in syn.groupby(PRE_COLUMN)}
                if PRE_COLUMN in syn.columns
                else {}
            )
            per_neuron = [_call_for_neuron(rid, by_neuron.get(rid), present, rule) for rid in ids]

            if all(p["top_nt"] is None for p in per_neuron):
                return empty_response(
                    dataset=key,
                    versions=stamp.as_dict(),
                    message="None of the neurons had output synapses left after the default filters.",
                    query_echo={"root_ids": root_ids, "dataset": dataset, "rule": rule},
                    suggestions=[
                        "Check the IDs with resolve_ids (stale roots have no synapses).",
                        "These may be purely postsynaptic elements at this threshold.",
                    ],
                    filters_applied=filters,
                )
            return ok_response(
                dataset=key,
                versions=stamp.as_dict(),
                result={"neurons": per_neuron},
                filters_applied=filters,
                excluded=excluded,
            )

        return await to_thread(work)
