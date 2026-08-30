"""Default values for filters and aggregations."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from cave_mcp.services.app_context import AppContext


def register(mcp: FastMCP, app: AppContext) -> None:
    @mcp.resource("cave://filter-defaults")
    def filter_defaults() -> str:
        """What this server's default filters drop and why - makes every
        exclusion report auditable. Read this before interpreting synapse or
        partner counts."""
        s = app.settings
        return json.dumps(
            {
                "synapse_cleaning": {
                    "cleft_score_threshold": s.cleft_score_threshold,
                    "drops": [
                        f"synapses with cleft_score <= {s.cleft_score_threshold}",
                        "autapses (pre == post)",
                        "background segment id 0",
                    ],
                    "provenance": "the filtered=True / clean=True semantics that "
                    "fafbseg, Codex and natverse converged on",
                },
                "edge_threshold": {
                    "default_min_synapses": s.default_min_synapses,
                    "default_min_synapses_when_grouped": 1,
                    "note": "applied to aggregated edges, not raw synapse rows; every tool "
                    "reports the count of edges it removed",
                    "why_the_default_depends_on_grouping": "the threshold applies per neuron PAIR, BEFORE "
                    "get_partners(group_by=...) rolls partners up to cell types. The 5+ "
                    "convention is a precision filter on the per-pair claim 'A connects "
                    "to B', where a 1-2 synapse pair is dominated by detection and "
                    "segmentation error. A type-level total is not that claim - it is a "
                    "sum over thousands of pairs - and filtering pairs before the sum "
                    "removes a structurally biased subset, because the cut lands near "
                    "the mode of the per-pair distribution for wide-field neurons "
                    "(v783 Mi1 inputs: C3 loses 83% of its synapses to the cut and Tm3 "
                    "75%, while columnar L1 loses 0.2%)",
                    "evidence": "treating the two optic lobes as replicates and scoring mean "
                    "|left-right| / mean across partner types (lower = more "
                    "reproducible), min_synapses=1 beat min_synapses=5 in 15 of "
                    "15 direction x seed-type comparisons across central brain, "
                    "optic lobe, visual projection and sensory populations; Mi1 "
                    "inputs 0.144 vs 0.392, KCg-m outputs 0.179 vs 0.471. Both "
                    "hemispheres come from one brain and one segmentation pass, "
                    "so this shows the sub-5 mass is structural, not that every "
                    "sub-5 synapse is real",
                    "codex_comparability": "grouped totals at the default of 1 run higher "
                    "than Codex reports for the same query, by an "
                    "amount set by that query's per-pair distribution "
                    "rather than a fixed factor (~25% for Mi1 inputs "
                    "on v783 is one measurement, not a conversion "
                    "rate), and every such response says so; pass "
                    "min_synapses=5 to reproduce Codex. A CAVE "
                    "recomputation is a different product, not a "
                    "re-cut of this one, and can land either side of "
                    "a mirror total at any threshold",
                },
                "population_rollup": {
                    "seed_chunk": s.partner_seed_chunk,
                    "chunk_retries": s.partner_chunk_retries,
                    "cost_ack_threshold_seeds": s.partner_cost_ack_seeds,
                    "max_seeds": s.max_partner_seeds,
                    "note": "get_partners queries a facet-named seed population in chunks; a "
                    "chunk over the row cap is halved and retried, a transient CAVE "
                    "5xx is retried with backoff, and result.cost reports both",
                    "unannotated_group": "partners with no label on the grouping field are "
                    "reported as their own group, never dropped",
                },
                "neurotransmitter_aggregation": {
                    "default_rule": "majority",
                    "rules": {
                        "majority": "per-synapse argmax, then per-neuron majority vote over "
                        "synapses above the cleft threshold",
                        "avg_confidence": "per-neuron mean of each NT probability column, "
                        "then argmax (fafbseg-style)",
                    },
                    "provenance": "two published libraries use two different rules on "
                    "the same table; this server always states which rule "
                    "produced a result",
                },
                "row_cap": {
                    "value": s.row_cap,
                    "behavior": "hitting the cap is a hard error with narrowing suggestions; "
                    "offset paging is never used because synapse rows return in "
                    "random order",
                },
                "traversal_budgets": {
                    "hop_budget": s.hop_budget,
                    "hop_ceiling": s.hop_ceiling,
                    "max_frontier": s.max_frontier,
                    "max_induced_nodes": s.max_induced_nodes,
                },
                "annotation_mirror": {
                    "source": s.mirror_url,
                    "note": "hierarchical annotations are served from a local mirror of "
                    "flyconnectome/flywire_annotations, version-stamped separately "
                    "from materialization",
                },
            },
            indent=2,
        )
