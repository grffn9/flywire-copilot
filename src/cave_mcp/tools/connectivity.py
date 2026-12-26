"""Module for retrieving and aggregating synaptic partners."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pandas as pd

from cave_mcp.errors import CaveMcpError, InputError, RefusalError, tool_guard
from cave_mcp.models import defaulted, empty_response, ok_response
from cave_mcp.services.annotations_mirror import json_scalar
from cave_mcp.services.backend import to_thread
from cave_mcp.services.identifiers import parse_root_ids
from cave_mcp.services.nt_vocab import NT_COLUMNS, canonical_nt_column, known_nt_terms
from cave_mcp.services.rollup import (
    group_labels,
    normalization_note,
    resolve_group_by,
    rollup,
    threshold_bias_note,
    unthresholded_note,
)
from cave_mcp.services.selection import FacetSelection, select_by_facets
from cave_mcp.services.tables import check_format, export_note, write_table
from cave_mcp.services.traversal_core import normalize_direction

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from cave_mcp.config import DatasetConfig
    from cave_mcp.services.annotations_mirror import AnnotationMirror
    from cave_mcp.services.app_context import AppContext
    from cave_mcp.services.versions import VersionStamp

_ANNOTATION_COLUMNS = ("cell_type", "hemibrain_type", "super_class", "side")

# "input and output" reads inputs first; the engine's pass order is unrelated.
_PRESENTATION_ORDER = ("incoming", "outgoing")

# Number of rows to show inline with an export to preserve the answer context.
_EXPORT_PREVIEW_ROWS = 10
_EXPORT_PREVIEW_GROUPS = 5


def register(mcp: FastMCP, app: AppContext) -> None:
    @mcp.tool()
    @tool_guard
    async def get_partners(
        dataset: str,
        root_ids: list[str] | None = None,
        facets: dict[str, str] | None = None,
        regex: bool = False,
        direction: str = "both",
        group_by: str | None = None,
        min_synapses: int | None = None,
        neuropil: str | None = None,
        nt: str | None = None,
        proofread_only: bool = False,
        acknowledge_cost: bool = False,
        source: str = "auto",
        limit: int = 50,
        export: bool = False,
        format: str = "csv",
    ) -> dict[str, Any]:
        """Direct synaptic partners of one neuron, a list of neurons, or a whole
        annotated population. Name the seed EITHER by `root_ids` (decimal
        STRINGS - 18-digit IDs are corrupted by JSON numbers) OR by `facets`, the
        same selection find_neurons takes, e.g. {"type": "Mi1"} or
        {"super_class": "descending", "side": "left"}; a facet seed is queried in
        chunks, so a cell type of any size can be asked for directly.
        direction: 'outgoing' (seed presynaptic / downstream), 'incoming'
        (upstream), or 'both'.

        `group_by` rolls the partners up to an annotation field - 'type'
        (cell_type coalesced with hemibrain_type), 'cell_type', 'hemibrain_type',
        'super_class', 'cell_class', 'side', ... - which is what a cell-type
        question actually asks. Groups are ranked by total synapses within each
        direction, `limit` applies PER direction (so limit=5 gives the top five
        inputs and the top five outputs), and every group reports total synapses,
        partner cell count, both per-seed-cell means so the normalization is
        never implied, and `possible_pairs` / `pair_pattern` ("complete" only
        when every connected seed reaches every partner in the group) so an
        all-to-all claim is read off the response, not inferred from it.
        Partners the mirror does not annotate are reported as their own group,
        never dropped. Without group_by you get the per-neuron
        partner list, ranked by synapse count.

        Results are cleaned by default (autapses, background id 0, low cleft
        score dropped - every exclusion is counted). min_synapses is applied per
        neuron PAIR, so its default follows the aggregation level: 5 for a
        per-pair partner list (the FlyWire/Codex "connection" convention), 1
        when `group_by` is set, because thresholding pairs before summing them
        into types biases against wide-field partners and measurably degrades
        the answer (see cave://filter-defaults). Pass min_synapses explicitly to
        override either default - notably min_synapses=5 with group_by for
        Codex-comparable group totals. `filters_applied.defaulted` names the
        parameters that came from the server rather than the call, so a value
        is never cited as a decision it was not. Over `limit` the
        status is "ok_truncated"; set export=true to write EVERY row (partners,
        or groups when grouping) to a file instead of raising limit.

        `source` selects where the edges come from: 'auto' (default) uses the
        local connections mirror when this server has one ingested AND its
        snapshot matches the resolved materialization, otherwise CAVE; 'cave'
        forces the chunked synapse gather; 'connections' forces the mirror and
        errors if it cannot serve the query. The mirror turns a population-sized
        question from minutes into well under a second, and every response
        reports which source answered it in `filters_applied.source`."""
        if bool(root_ids) == bool(facets):
            raise InputError(
                "Provide exactly one of root_ids or facets.",
                suggestions=[
                    'By ID: {"root_ids": ["720575940624402173"], "dataset": "fafb"}',
                    'By population: {"facets": {"type": "Mi1"}, "dataset": "fafb", '
                    '"group_by": "cell_type", "limit": 5}',
                ],
            )
        ids = parse_root_ids(root_ids) if root_ids else None
        d = normalize_direction(direction)
        requested_source = _normalize_source(source)
        key, cfg = app.dataset(dataset)
        min_syn = app.min_synapses(min_synapses, grouped=bool(group_by))
        lim = app.result_limit(limit)
        if export:
            check_format(format)
        nt_col = canonical_nt_column(nt) if nt is not None else None
        if nt is not None and nt_col is None:
            raise InputError(
                f"Unknown neurotransmitter '{nt}'.",
                suggestions=[
                    f"Accepted spellings (synapse-table columns and "
                    f"annotation values): {known_nt_terms()}"
                ],
            )
        # Facet seeds and group_by require the mirror, whereas plain ID queries do not.
        mirror = app.require_mirror(key, cfg) if (facets or group_by) else None

        def work() -> dict[str, Any]:
            # Everything from here on may touch the mirror, whose first access
            # downloads and parses the annotation file. That must never run on
            # the event loop, so nothing above this line may read mirror.df.
            group_col = resolve_group_by(mirror, group_by) if (group_by and mirror) else None
            stamp = app.stamp(key, cfg)
            notes: list[str] = []

            seeds, selection, empty_selection = _resolve_seeds(app, key, cfg, ids, facets, regex)
            if empty_selection is not None:
                # The seed population is empty, so there is nothing to take
                # partners OF. Reported here rather than downstream: an empty
                # seed reaches the "no partners survived the filters" path
                # below, whose advice (lower min_synapses, check for stale IDs)
                # is about connectivity and cannot fix a selection.
                message, suggestions = empty_selection.empty_reason(
                    "there is no seed population to take partners of"
                )
                return empty_response(
                    dataset=key,
                    versions=stamp.as_dict(),
                    message=message,
                    query_echo={"dataset": dataset, "facets": facets, "regex": regex},
                    suggestions=suggestions,
                    result=empty_selection.empty_result(),
                )
            resolved_source, fallback_reason = _resolve_source(
                app,
                requested_source,
                materialization_version=stamp.materialization_version,
                neuropil=neuropil,
                nt_col=nt_col,
            )
            if fallback_reason is not None:
                notes.append(
                    f"Answered from CAVE rather than the local connections "
                    f"mirror because {fallback_reason}."
                )

            if resolved_source == _SOURCE_CONNECTIONS:
                notes.append(_connections_provenance_note(app))
                passes = app.connections.partner_passes(
                    seeds, d, min_syn, neuropil=neuropil, nt_column=nt_col
                )
            else:
                # The cost guard is a CAVE-path guard: it bounds the number of
                # synapse queries a call will issue, and the mirror issues none.
                _cost_guard(
                    app,
                    seeds,
                    d,
                    acknowledge_cost,
                    dataset,
                    root_ids,
                    selection,
                    {
                        "group_by": group_by,
                        "min_synapses": min_synapses,
                        "neuropil": neuropil,
                        "nt": nt,
                        "proofread_only": proofread_only or None,
                        "source": _SOURCE_CAVE,
                    },
                )
                passes = app.engine.partner_edges(
                    cfg,
                    stamp.materialization_version,
                    seeds,
                    d,
                    min_syn,
                    row_filter=_row_filter(cfg, neuropil, nt, nt_col),
                )
            partners = _partner_frame(passes.passes, set(seeds))

            excluded = dict(passes.excluded)
            if proofread_only:
                partners, removed = _apply_proofread_filter(app, key, cfg, partners)
                excluded["partners_not_in_proofread_mirror"] = removed
                notes.append(
                    "proofread_only is a proxy: partners present in the "
                    "flyconnectome annotation mirror (proofread set)."
                )

            filters = dict(passes.filters_applied)
            filters.update(
                {
                    "direction": d,
                    "neuropil": neuropil,
                    "nt": nt_col,
                    "proofread_only": proofread_only,
                    "selection": selection,
                    "group_by": group_col,
                    "source": resolved_source,
                    # Which of these values the CALLER picked. Both
                    # defaults move the numbers - min_synapses sets the
                    # threshold, source picks between two products that
                    # do not reconcile - and read back identically to
                    # deliberate arguments, so an answer citing
                    # "unthresholded, from the mirror" as a decision
                    # could not tell it had merely accepted them.
                    # source='auto' counts as defaulted whether it was
                    # passed or omitted: asking for 'auto' IS asking for
                    # the server's choice.
                    "defaulted": defaulted(
                        min_synapses=min_synapses is None, source=requested_source == _SOURCE_AUTO
                    ),
                }
            )
            versions = _versions(stamp, app, resolved_source)
            provenance = _provenance(resolved_source)

            if partners.empty:
                return empty_response(
                    dataset=key,
                    versions=versions,
                    message="No partners survived the filters.",
                    query_echo={
                        "root_ids": root_ids,
                        "facets": facets,
                        "dataset": dataset,
                        "direction": d,
                        "min_synapses": min_syn,
                        "neuropil": neuropil,
                        "nt": nt,
                        "proofread_only": proofread_only,
                        "group_by": group_by,
                    },
                    suggestions=[
                        f"Lower min_synapses (currently {min_syn}; try 1 to see everything "
                        "before cleaning).",
                        "Check the root IDs are current with resolve_ids - a stale ID has "
                        "no synapses at this materialization.",
                    ],
                    filters_applied=filters,
                )

            if group_col is not None and mirror is not None:
                if min_syn > 1:
                    notes.append(threshold_bias_note(min_syn))
                else:
                    notes.append(unthresholded_note(auto=min_synapses is None))
                notes.append(normalization_note(group_col, len(seeds)))
                return _grouped_response(
                    app,
                    key,
                    versions,
                    partners,
                    mirror,
                    group_col,
                    group_by or "",
                    seeds=seeds,
                    selection=selection,
                    root_ids=root_ids,
                    dataset=dataset,
                    direction=d,
                    min_syn=min_syn,
                    lim=lim,
                    export=export,
                    format=format,
                    filters=filters,
                    excluded=excluded,
                    notes=notes,
                    cost=passes.cost,
                    provenance=provenance,
                )
            return _partner_response(
                app,
                key,
                cfg,
                versions,
                partners,
                selection=selection,
                root_ids=root_ids,
                dataset=dataset,
                direction=d,
                min_syn=min_syn,
                lim=lim,
                export=export,
                format=format,
                filters=filters,
                excluded=excluded,
                notes=notes,
                cost=passes.cost,
                provenance=provenance,
            )

        return await to_thread(work)


# --- seed resolution ---------------------------------------------------------


def _resolve_seeds(
    app: AppContext,
    key: str,
    cfg: DatasetConfig,
    ids: list[int] | None,
    facets: dict[str, str] | None,
    regex: bool,
) -> tuple[list[int], dict[str, Any], FacetSelection | None]:
    """(seed ids, selection echo, the FacetSelection if it selected NO neuron).

    The third element is set both when a facet value matched nothing and when
    every facet matched but their conjunction is empty; either way there is no
    population to work from, and FacetSelection carries the right explanation
    for whichever it was.
    """
    if ids is not None:
        # Deduplicated, order preserved: the seed list is a population, and its
        # size is the denominator of every per-seed-cell mean in the roll-up.
        # A repeated ID would silently deflate those means (and double-query
        # its synapses).
        unique = list(dict.fromkeys(ids))
        return unique, {"root_ids": len(unique)}, None
    sel = select_by_facets(
        app.require_mirror(key, cfg), facets or {}, regex, app.settings.fuzzy_score_cutoff
    )
    if sel.is_empty:
        return [], sel.echo(regex), sel
    return sel.root_ids(), sel.echo(regex), None


# --- source selection --------------------------------------------------------


_SOURCE_AUTO = "auto"
_SOURCE_CAVE = "cave"
_SOURCE_CONNECTIONS = "connections"
_SOURCES = (_SOURCE_AUTO, _SOURCE_CAVE, _SOURCE_CONNECTIONS)


def _normalize_source(source: str) -> str:
    value = source.strip().lower()
    if value not in _SOURCES:
        raise InputError(
            f"Unknown source '{source}'.",
            suggestions=[
                "'auto' (default) prefers the local connections mirror when it matches "
                "the resolved materialization, else CAVE.",
                "'cave' forces the chunked synapse gather; 'connections' forces the local mirror.",
            ],
        )
    return value


def _resolve_source(
    app: AppContext,
    requested: str,
    *,
    materialization_version: int,
    neuropil: str | None,
    nt_col: str | None,
) -> tuple[str, str | None]:
    """(source that will answer, why the mirror was skipped).

    The second element is non-None only on an 'auto' fallback, and is surfaced
    as a note: an operator who has installed the export deserves to know which
    argument disqualified it rather than silently paying for CAVE.
    """
    if requested == _SOURCE_CAVE:
        return _SOURCE_CAVE, None
    blocker = app.connections.supports(
        materialization_version=materialization_version,
        neuropil=neuropil,
        nt_column=nt_col,
        cleft_threshold_overridden=app.cleft_threshold_overridden(),
    )
    if blocker is None and requested == _SOURCE_AUTO:
        try:
            _ = app.connections.edges  # an unreadable cache must not fail a query CAVE can answer
        except CaveMcpError as exc:
            blocker = f"the connections cache could not be read ({exc.message})"
    if blocker is None:
        return _SOURCE_CONNECTIONS, None
    if requested == _SOURCE_CONNECTIONS:
        raise RefusalError(
            f"source='connections' was requested, but {blocker}.",
            suggestions=[
                "Re-run with source='cave' (or 'auto') to gather from CAVE instead.",
                "Run `cave-mcp-connections` to install or re-stamp the export.",
            ],
            details={"connections_mirror": app.connections.status()},
        )
    return _SOURCE_CAVE, blocker


def _connections_provenance_note(app: AppContext) -> str:
    """Stated on every mirror-served answer: this is a DIFFERENT upstream
    product, not a thresholded view of the synapse table, and the two paths' NT
    filters are not the same filter.

    The two sources are not reconcilable by moving a threshold. Measured v783
    vs v783 (2026-08-29): cleft `>50` vs `>=50` moves 9 synapses in a 2,546-row
    sample, but 44 of 44 export-only pairs on a 3-seed probe have ZERO CAVE
    synapses at any cleft score, from partners that are valid current v783 roots
    wired heavily elsewhere. Shared pairs disagree in both directions (66 up,
    56 down). At population scale the two agree on the top 3 partner types per
    direction and reorder below that.
    """
    snapshot = app.connections.snapshot_version()
    return (
        f"Answered from the local connections mirror (Codex aggregated export, "
        f"snapshot v{snapshot}). This export is a distinct upstream product, NOT a "
        "filtered view of this datastack's synapse table: it is restricted to the "
        "proofread neuron set (so unlabelled fragments are absent entirely), and its "
        "counts come from an upstream synapse pipeline that does not reconcile with "
        "recomputing from synapses_nt_v1 by any threshold - measured, the two sources "
        "agree on the strongest partner types and reorder below them. An `nt` filter "
        "here also matches the export's per-edge consensus label rather than the "
        "per-synapse probability argmax the CAVE path uses. These counts are the right "
        "ones to cite against Codex; pass source='cave' to recompute from synapses "
        "instead, which answers a different question (it includes unproofread "
        "segments) rather than a more precise version of this one."
    )


def _provenance(resolved_source: str) -> dict[str, Any]:
    """A structured, machine-readable stamp of which edge source answered, so a
    count can never travel without it.

    Symmetric on purpose: the connections path already carries a prose caveat,
    but the cave path did not, which let synapse-table counts be quoted as if
    they were the Codex-citable numbers. `comparable_across_sources` is a
    constant False - the two products do not reconcile by any threshold (see
    `_connections_provenance_note`) - and each side names the OTHER series so a
    reader knows what these numbers are not.
    """
    if resolved_source == _SOURCE_CONNECTIONS:
        return {
            "source": _SOURCE_CONNECTIONS,
            "description": "Codex aggregated connections export (proofread set)",
            "comparable_across_sources": False,
            "caveat": "These are the Codex-citable counts; they will NOT match a "
            "recomputation from synapses_nt_v1 at any cleft threshold. Pass "
            "source='cave' for the synapse-table numbers (a different "
            "question - it includes unproofread segments).",
        }
    return {
        "source": _SOURCE_CAVE,
        "description": "recomputed from the live synapses_nt_v1 synapse table "
        "(includes unproofread segments)",
        "comparable_across_sources": False,
        "caveat": "These are recomputed from synapses and will NOT match the Codex "
        "aggregated export figures. Pass source='connections' for the "
        "Codex-citable counts.",
    }


def _versions(stamp: VersionStamp, app: AppContext, resolved_source: str) -> dict[str, Any]:
    """The four version axes, plus the connections snapshot when it did the work.

    A fifth axis appears only when it applies: an answer that never touched the
    mirror must not carry its version, or a reader cannot tell which file the
    number describes.
    """
    versions = stamp.as_dict()
    versions["edge_source"] = resolved_source
    if resolved_source == _SOURCE_CONNECTIONS:
        versions["connections_version"] = app.connections.version()
    return versions


def _cost_guard(
    app: AppContext,
    seeds: list[int],
    direction: str,
    acknowledge_cost: bool,
    dataset: str,
    root_ids: list[str] | None,
    selection: dict[str, Any],
    other_args: dict[str, Any],
) -> None:
    """A whole cell type is one call, but not a free one: past the threshold the
    projected query count is stated and has to be acknowledged (the same contract
    traverse_connectivity's hop budget uses)."""
    n = len(seeds)
    s = app.settings
    if n > s.max_partner_seeds:
        raise RefusalError(
            f"{n} seed neurons exceeds the {s.max_partner_seeds}-neuron ceiling for a "
            "single partner query.",
            suggestions=[
                "Narrow the selection (add side, or a more specific type).",
                "Or split the population and combine the exports yourself.",
            ],
            details={"seed_neurons": n, "max_partner_seeds": s.max_partner_seeds},
        )
    if n > s.partner_cost_ack_seeds and not acknowledge_cost:
        passes = 2 if direction == "both" else 1
        chunks = -(-n // s.partner_seed_chunk)
        queries = chunks * passes
        # Stated as a measured number so the cost can be sized before
        # acknowledging.
        minutes = queries * s.measured_seconds_per_chunk / 60
        raise RefusalError(
            f"{n} seed neurons is above the cost-acknowledgement threshold "
            f"({s.partner_cost_ack_seeds}). This will issue about {queries} "
            f"synapse queries against CAVE, one at a time - on the order of "
            f"{minutes:.0f} minute(s), which is longer than most MCP clients wait "
            "before timing out.",
            suggestions=[
                _fast_path_suggestion(app),
                "Or re-call with acknowledge_cost=true to proceed against CAVE anyway.",
                "Or halve the cost with direction='incoming' / 'outgoing' instead of "
                "'both', or add side to the selection.",
            ],
            details={
                "seed_neurons": n,
                "projected_synapse_queries": queries,
                "projected_minutes": round(minutes, 1),
                "connections_mirror": app.connections.status(),
                "next_call": {
                    "tool": "get_partners",
                    "arguments": {
                        "dataset": dataset,
                        **_seed_args(root_ids, selection),
                        "direction": direction,
                        **{k: v for k, v in other_args.items() if v is not None},
                        "acknowledge_cost": True,
                    },
                },
            },
        )


def _fast_path_suggestion(app: AppContext) -> str:
    """The first thing the cost guard offers, phrased for whoever is reading it.

    When the export is installed but disqualified the agent cannot fix that, so
    it is told to proceed; when it is simply absent, the operator can install it
    and the wait disappears entirely.
    """
    if app.connections.is_available():
        return (
            "This server has a connections mirror but it cannot serve this query "
            "(see details.connections_mirror); acknowledge_cost=true to use CAVE."
        )
    return (
        "Install the connections mirror to answer population questions like this "
        "one in under a second: run `cave-mcp-connections` (one-time, ~280MB)."
    )


def _seed_args(root_ids: list[str] | None, selection: dict[str, Any]) -> dict[str, Any]:
    """The seed argument as a follow-up call must repeat it. Never empty: a
    next_call missing its seed fails the exactly-one-of check."""
    if root_ids:
        return {"root_ids": root_ids}
    return {"facets": selection.get("facets", {}), "regex": selection.get("regex", False)}


def _filter_args(filters: dict[str, Any]) -> dict[str, Any]:
    """The filters and source a follow-up call must repeat to ask the same question."""
    names = ("neuropil", "nt", "proofread_only", "source")
    return {name: filters[name] for name in names if filters[name]}


# --- synapse-row filters (applied per chunk, inside the engine) --------------


RowFilter = Callable[[pd.DataFrame], "tuple[pd.DataFrame, dict[str, int]]"]


def _row_filter(
    cfg: DatasetConfig, neuropil: str | None, nt: str | None, nt_col: str | None
) -> RowFilter | None:
    """Per-synapse filters, applied inside the engine on each chunk so their
    exclusions are counted alongside the cleaning defaults."""
    if neuropil is None and nt is None:
        return None

    def apply(syn: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
        extra: dict[str, int] = {}
        if syn.empty:
            # A chunk whose seeds have no synapses in this direction can come
            # back as a bare frame with no columns at all (live CAVE behavior;
            # aggregate_edges tolerates the same shape). That is zero rows to
            # filter, not evidence about the table's schema - the "no such
            # column" errors below would fail the whole gather with a false
            # diagnosis. Counters are zeroed so the exclusion keys reported do
            # not depend on which chunks happened to come back empty.
            if neuropil is not None:
                extra["synapses_outside_neuropil"] = 0
            if nt is not None:
                extra["synapses_without_nt_prediction"] = 0
                extra["synapses_other_nt"] = 0
            return syn, extra
        if neuropil is not None:
            if "neuropil" not in syn.columns:
                raise InputError(
                    f"The synapse table '{cfg.synapse_table}' carries no neuropil "
                    "column, so a neuropil filter cannot be applied here.",
                    suggestions=[
                        "Filter partners by annotation instead (find_neurons/"
                        "get_annotations), or drop the neuropil argument."
                    ],
                )
            keep = (syn["neuropil"].astype("string").str.lower() == neuropil.lower()).fillna(False)
            extra["synapses_outside_neuropil"] = int((~keep).sum())
            syn = syn[keep]
        if nt is not None:
            present = [c for c in NT_COLUMNS if c in syn.columns]
            if not present:
                raise InputError(
                    f"The synapse table '{cfg.synapse_table}' carries no NT prediction "
                    "columns, so an nt filter cannot be applied here.",
                    suggestions=["Use get_neurotransmitters on the partner list instead."],
                )
            if nt_col not in present:
                # Without this the argmax below matches nothing and the whole
                # query comes back empty, as though the neuron had no partners
                # of that transmitter rather than the table having no column.
                raise InputError(
                    f"The synapse table '{cfg.synapse_table}' has no probability column "
                    f"for '{nt_col}', so it cannot be filtered on.",
                    suggestions=[f"Transmitters predicted in this table: {present}."],
                )
            # The live table carries occasional rows with no prediction at all
            # (~1 in 70k, all at cleft_score 0). idxmax returns NaN for those
            # today and raises ValueError in a future pandas, so they are
            # dropped explicitly - and counted separately, because "predicted
            # as another transmitter" and "not predicted" are different facts.
            probabilities = syn[present].astype(float)
            predicted = probabilities.notna().any(axis=1)
            extra["synapses_without_nt_prediction"] = int((~predicted).sum())
            syn, probabilities = syn[predicted], probabilities[predicted]
            keep = probabilities.idxmax(axis=1) == nt_col
            extra["synapses_other_nt"] = int((~keep).sum())
            syn = syn[keep]
        return syn, extra

    return apply


def _partner_frame(passes: dict[str, pd.DataFrame], seed_set: set[int]) -> pd.DataFrame:
    """Per-pass edge frames -> one (seed, partner, direction, syn_count) frame."""
    frames: list[pd.DataFrame] = []
    for pass_dir, edges in passes.items():
        if edges.empty:
            continue
        renamed = (
            {"pre": "seed", "post": "partner"}
            if pass_dir == "outgoing"
            else {"post": "seed", "pre": "partner"}
        )
        f = edges.rename(columns=renamed)
        f = f[f["seed"].isin(seed_set)].copy()
        f["direction"] = pass_dir
        frames.append(f)
    if not frames:
        return pd.DataFrame(
            {
                "seed": pd.Series(dtype="int64"),
                "partner": pd.Series(dtype="int64"),
                "syn_count": pd.Series(dtype="int64"),
                "direction": pd.Series(dtype="object"),
            }
        )
    out = pd.concat(frames, ignore_index=True)
    # A TOTAL order, not just "strongest first". Ranking on syn_count alone left
    # ties in frame order, which is the order the chunk frames were concatenated
    # in - and once the gather runs concurrently that is completion order, so
    # the same query returned tied partners in a different order run to run and
    # `partners.head(limit)` could return a different SET of rows each time.
    # The tiebreak columns are arbitrary; being deterministic is the point.
    return out.sort_values(
        ["syn_count", "seed", "partner", "direction"],
        ascending=[False, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)


def _apply_proofread_filter(
    app: AppContext, key: str, cfg: DatasetConfig, partners: pd.DataFrame
) -> tuple[pd.DataFrame, int]:
    if cfg.annotation_source != "mirror":
        raise InputError(
            "proofread_only needs the annotation mirror, which is not wired "
            f"for dataset '{key}' in this server version.",
            suggestions=["Drop proofread_only, or use flywire_fafb_public."],
        )
    annotated = app.mirror.annotated_root_set()
    keep = partners["partner"].isin(annotated)
    return partners[keep], int((~keep).sum())


# --- responses ---------------------------------------------------------------


def _grouped_response(
    app: AppContext,
    key: str,
    versions: dict[str, Any],
    partners: pd.DataFrame,
    mirror: AnnotationMirror,
    group_col: str,
    group_by_public: str,
    *,
    seeds: list[int],
    selection: dict[str, Any],
    root_ids: list[str] | None,
    dataset: str,
    direction: str,
    min_syn: int,
    lim: int,
    export: bool,
    format: str,
    filters: dict[str, Any],
    excluded: dict[str, int],
    notes: list[str],
    cost: dict[str, Any],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    labels = group_labels(mirror, partners["partner"].unique().tolist(), group_col)
    groups: dict[str, list[dict[str, Any]]] = {}
    totals: dict[str, dict[str, Any]] = {}
    for pass_dir in _PRESENTATION_ORDER:
        sub = partners[partners["direction"] == pass_dir]
        if sub.empty:
            continue
        ranked, tot = rollup(sub, labels, n_seed_neurons=len(seeds))
        groups[pass_dir] = ranked
        totals[pass_dir] = tot

    if export:
        flat = pd.DataFrame(
            [
                {"direction": pass_dir, "rank": i + 1, **g}
                for pass_dir, ranked in groups.items()
                for i, g in enumerate(ranked)
            ]
        )
        path = write_table(app.settings, flat, kind=f"partner_groups_{group_col}", format=format)
        return ok_response(
            dataset=key,
            versions=versions,
            result={
                "path": str(path),
                "rows": len(flat),
                "columns": [str(c) for c in flat.columns],
                "group_by": group_col,
                "seed": {"n_neurons": len(seeds), "selection": selection},
                "totals": totals,
                # Carried on the export too: cost.note is what explains why
                # the `excluded` counters below are per-pass, so dropping it
                # here left an export reporting doubled exclusions with no
                # statement of how they were counted.
                "cost": cost,
                "provenance": provenance,
                "preview": {k: v[:_EXPORT_PREVIEW_GROUPS] for k, v in groups.items()},
            },
            filters_applied=filters,
            excluded=excluded,
            notes=[
                *notes,
                export_note(),
                f"Every group was written - nothing was truncated. `preview` is "
                f"the top {_EXPORT_PREVIEW_GROUPS} per direction.",
            ],
        )

    # Every direction's true count, not only the ones over the limit: `total`
    # is the exact denominator the envelope promises, and omitting a direction
    # that happened to fit made the block describe half the answer.
    group_counts = {k: int(totals[k]["groups"]) for k in groups}
    over = {k: n for k, n in group_counts.items() if n > lim}
    return ok_response(
        dataset=key,
        versions=versions,
        result={
            "group_by": group_col,
            "seed": {"n_neurons": len(seeds), "selection": selection},
            "groups": {k: v[:lim] for k, v in groups.items()},
            "totals": totals,
            "cost": cost,
            "provenance": provenance,
        },
        filters_applied=filters,
        excluded=excluded,
        notes=notes,
        truncated=(
            {
                "returned": {k: min(lim, n) for k, n in group_counts.items()},
                "total": group_counts,
                "over_limit": sorted(over),
                "selection_order": "groups ranked by total synapses within each direction, "
                "so the returned slice is the strongest partner types",
                "next_step": "Re-run with export=true to write every group to a file, or "
                "raise limit.",
                "next_call": {
                    "tool": "get_partners",
                    "arguments": {
                        "dataset": dataset,
                        **_seed_args(root_ids, selection),
                        "direction": direction,
                        "group_by": group_by_public,
                        "min_synapses": min_syn,
                        **_filter_args(filters),
                        "export": True,
                        "acknowledge_cost": True,
                    },
                },
            }
            if over
            else None
        ),
    )


def _partner_response(
    app: AppContext,
    key: str,
    cfg: DatasetConfig,
    versions: dict[str, Any],
    partners: pd.DataFrame,
    *,
    selection: dict[str, Any],
    root_ids: list[str] | None,
    dataset: str,
    direction: str,
    min_syn: int,
    lim: int,
    export: bool,
    format: str,
    filters: dict[str, Any],
    excluded: dict[str, int],
    notes: list[str],
    cost: dict[str, Any],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    total = len(partners)
    if export:
        flat = _with_annotation_columns(app, cfg, partners).rename(
            columns={"seed": "seed_root_id", "partner": "partner_root_id"}
        )
        flat["seed_root_id"] = flat["seed_root_id"].astype(str)
        flat["partner_root_id"] = flat["partner_root_id"].astype(str)
        path = write_table(app.settings, flat, kind="partners", format=format)
        return ok_response(
            dataset=key,
            versions=versions,
            result={
                "path": str(path),
                "rows": len(flat),
                "columns": [str(c) for c in flat.columns],
                "total_partner_rows": total,
                "cost": cost,
                "provenance": provenance,
                "preview": _partner_rows(app, cfg, partners.head(_EXPORT_PREVIEW_ROWS)),
            },
            filters_applied=filters,
            excluded=excluded,
            notes=[
                *notes,
                export_note(),
                f"Every partner row was written - nothing was truncated. "
                f"`preview` is the top {_EXPORT_PREVIEW_ROWS} by synapse count.",
            ],
        )
    return ok_response(
        dataset=key,
        versions=versions,
        result={
            "partners": _partner_rows(app, cfg, partners.head(lim)),
            "total_partner_rows": total,
            "cost": cost,
            "provenance": provenance,
        },
        filters_applied=filters,
        excluded=excluded,
        notes=notes,
        truncated=(
            {
                "returned": lim,
                "total": total,
                "selection_order": "ranked by synapse count, so the returned "
                "slice is the strongest partners",
                "next_step": f"Group the answer instead (group_by='cell_type' collapses these "
                f"{total} rows to a ranked type list), or re-run with export=true "
                f"to write all {total} rows to a file, or raise min_synapses "
                f"(currently {min_syn}) to cut the tail.",
                "next_call": {
                    "tool": "get_partners",
                    "arguments": {
                        "dataset": dataset,
                        **_seed_args(root_ids, selection),
                        "direction": direction,
                        "min_synapses": min_syn,
                        **_filter_args(filters),
                        "export": True,
                    },
                },
            }
            if total > lim
            else None
        ),
    )


# --- annotation joins --------------------------------------------------------


def _annotation_frame(app: AppContext, partner_ids: list[int]) -> pd.DataFrame:
    rows = app.mirror.lookup_roots(partner_ids)
    cols = ["root_id", *[c for c in _ANNOTATION_COLUMNS if c in rows.columns]]
    return rows.loc[:, cols].drop_duplicates(subset=["root_id"])


def _with_annotation_columns(
    app: AppContext, cfg: DatasetConfig, partners: pd.DataFrame
) -> pd.DataFrame:
    """Left join so a partner the mirror does not cover keeps its row with empty
    annotation cells - reported, never dropped (the Ganguly workaround fix)."""
    if cfg.annotation_source != "mirror" or partners.empty:
        return partners
    ann = _annotation_frame(app, partners["partner"].unique().tolist())
    return partners.merge(ann, left_on="partner", right_on="root_id", how="left").drop(
        columns=["root_id"]
    )


def _partner_rows(
    app: AppContext, cfg: DatasetConfig, partners: pd.DataFrame
) -> list[dict[str, Any]]:
    """The per-partner rows, annotated. Only the slice being returned is looked
    up, so a population-sized query does not pay for a mirror join it discards."""
    annotations = _partner_annotations(app, cfg, partners["partner"].tolist())
    rows: list[dict[str, Any]] = []
    for r in partners.to_dict("records"):
        partner = int(r["partner"])
        rows.append(
            {
                "partner": str(partner),
                "direction": str(r["direction"]),
                "syn_count": int(r["syn_count"]),
                "seed": str(int(r["seed"])),
                "annotation": annotations.get(partner),
            }
        )
    return rows


def _partner_annotations(
    app: AppContext, cfg: DatasetConfig, partner_ids: list[int]
) -> dict[int, dict[str, Any] | None]:
    """Cheap orientation columns for each partner from the mirror; None marks a
    coverage gap (reported, never dropped - the Ganguly workaround fix)."""
    if cfg.annotation_source != "mirror" or not partner_ids:
        return {}
    rows = app.mirror.lookup_roots(list(set(partner_ids)))
    out: dict[int, dict[str, Any] | None] = dict.fromkeys(set(partner_ids))
    for _, row in rows.iterrows():
        # Fixed key set with explicit nulls (unlike split_annotations' gap list):
        # these rows are read positionally by an agent scanning a partner table,
        # so a column must not disappear on the neurons that lack it.
        out[int(row["root_id"])] = {
            c: (None if pd.isna(row[c]) else json_scalar(row[c]))
            for c in _ANNOTATION_COLUMNS
            if c in rows.columns
        }
    return out
