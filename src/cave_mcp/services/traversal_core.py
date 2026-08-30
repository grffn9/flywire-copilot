"""Core module for graph traversal logic supporting connectivity, paths, and subgraphs."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import pandas as pd

from cave_mcp.config import DatasetConfig, Settings
from cave_mcp.errors import InputError, RefusalError, TruncationError, UpstreamError
from cave_mcp.services.annotations_mirror import AnnotationMirror
from cave_mcp.services.backend import CaveBackend
from cave_mcp.services.guards import (
    EdgeAggregation,
    aggregate_edges,
    check_truncation,
    dedupe_synapses,
    empty_edges,
    empty_synapses,
)

# The maximum number of overlapping neurons to show when reporting overlaps in paths.
_OVERLAP_NEURONS_LISTED = 10

_DIRECTION_ALIASES = {
    "outgoing": "outgoing",
    "downstream": "outgoing",
    "post": "outgoing",
    "incoming": "incoming",
    "upstream": "incoming",
    "pre": "incoming",
    "both": "both",
}


def normalize_direction(direction: str) -> str:
    d = _DIRECTION_ALIASES.get(direction.strip().lower())
    if d is None:
        raise InputError(
            f"Unknown direction '{direction}'.",
            suggestions=[
                "Use 'outgoing' (seed is presynaptic; synonyms: downstream, post), "
                "'incoming' (synonyms: upstream, pre), or 'both'."
            ],
        )
    return d


@dataclass
class HopFilterSpec:
    """Defines an annotation filter for a specific hop, retaining only matching partners."""

    field: str
    value: str


@dataclass
class Hop:
    hop: int
    frontier_in_size: int
    edges: pd.DataFrame  # pre, post, syn_count
    new_roots: list[int]
    unidentified_roots: list[int]
    annotation_filter: dict[str, str] | None
    filters_applied: dict[str, Any]
    excluded: dict[str, int]


@dataclass
class TraversalResult:
    hops: list[Hop]
    visited: set[int]
    stopped: dict[str, Any] | None = None  # set when the walk halted before `depth`


@dataclass
class PartnerPasses:
    """Holds the results of partner fetching divided into directional passes to avoid counting edges multiple times."""

    passes: dict[str, pd.DataFrame]  # "outgoing"/"incoming" -> pre, post, syn_count
    filters_applied: dict[str, Any]
    excluded: dict[str, int]
    cost: dict[str, Any]


@dataclass
class TraversalEngine:
    settings: Settings
    backend: CaveBackend
    mirror: AnnotationMirror | None = None

    # --- primitives ---

    def raw_synapses(
        self,
        cfg: DatasetConfig,
        version: int,
        *,
        pre_ids: list[int] | None = None,
        post_ids: list[int] | None = None,
        bounding_box: list[list[float]] | None = None,
    ) -> pd.DataFrame:
        if cfg.synapse_table is None:
            raise RefusalError(
                f"Dataset '{cfg.datastack}' has no synapse table configured in this server "
                "(v1 wires connectivity for flywire_fafb_public only).",
                suggestions=["Use dataset 'flywire_fafb_public' for connectivity queries."],
            )
        # To avoid unbounded whole-table queries, empty ID lists are short-circuited here rather than passing them to the caveclient.
        if (pre_ids is not None and not pre_ids) or (post_ids is not None and not post_ids):
            return empty_synapses()
        df = self.backend.synapse_query(
            cfg.datastack,
            cfg.synapse_table,
            pre_ids=pre_ids,
            post_ids=post_ids,
            bounding_box=bounding_box,
            version=version,
        )
        check_truncation(df, self.settings, f"synapses ({cfg.synapse_table})")
        return df

    def edges_for(
        self,
        cfg: DatasetConfig,
        version: int,
        roots: list[int],
        direction: str,
        min_synapses: int,
    ) -> EdgeAggregation:
        """Gets a filtered list of aggregated edges connecting to the specified roots in a given direction."""
        frames: list[pd.DataFrame] = []
        if direction in ("outgoing", "both"):
            frames.append(self.raw_synapses(cfg, version, pre_ids=roots))
        if direction in ("incoming", "both"):
            frames.append(self.raw_synapses(cfg, version, post_ids=roots))
        if len(frames) > 1:
            syn = dedupe_synapses(pd.concat(frames, ignore_index=True))
        else:
            syn = frames[0]
        return aggregate_edges(syn, self.settings, min_synapses=min_synapses)

    # --- chunked single-hop partner fetch ---

    def _query_chunk_with_retry(
        self,
        cfg: DatasetConfig,
        version: int,
        chunk: list[int],
        as_pre: bool,
        stats: dict[str, int],
    ) -> pd.DataFrame:
        """Executes a query for a chunk of IDs, applying retries on transient errors."""
        attempts = max(0, self.settings.partner_chunk_retries) + 1
        for attempt in range(attempts):
            try:
                return self.raw_synapses(
                    cfg,
                    version,
                    pre_ids=chunk if as_pre else None,
                    post_ids=None if as_pre else chunk,
                )
            except UpstreamError as exc:
                if attempt == attempts - 1:
                    succeeded = stats["queries"]
                    raise UpstreamError(
                        f"{exc.message} (failed after {attempts} attempts on a "
                        f"{len(chunk)}-neuron chunk; {succeeded} chunk queries had "
                        "already succeeded)",
                        suggestions=[
                            *exc.suggestions,
                            "CAVE may be rate-limiting a large gather: retry with a smaller "
                            "seed population, or one direction at a time.",
                        ],
                        details={
                            **exc.details,
                            "chunk_size": len(chunk),
                            "successful_chunk_queries": succeeded,
                        },
                    ) from exc
                stats["retries"] += 1
                time.sleep(self.settings.partner_chunk_retry_backoff_seconds * (2**attempt))
        raise AssertionError("unreachable")  # pragma: no cover

    def _synapse_chunks(
        self,
        cfg: DatasetConfig,
        version: int,
        seeds: list[int],
        *,
        as_pre: bool,
        chunk_size: int,
        stats: dict[str, int],
    ) -> Iterator[pd.DataFrame]:
        """Yields unaggregated synapse dataframes for seed chunks, automatically bisecting chunks that hit query limits."""
        pending: deque[list[int]] = deque(
            seeds[i : i + chunk_size] for i in range(0, len(seeds), chunk_size)
        )
        while pending:
            chunk = pending.popleft()
            try:
                df = self._query_chunk_with_retry(cfg, version, chunk, as_pre, stats)
            except TruncationError:
                if len(chunk) == 1:
                    raise
                mid = len(chunk) // 2
                pending.appendleft(chunk[mid:])
                pending.appendleft(chunk[:mid])
                stats["splits"] += 1
                continue
            stats["queries"] += 1
            yield df

    def partner_edges(
        self,
        cfg: DatasetConfig,
        version: int,
        seeds: list[int],
        direction: str,
        min_synapses: int,
        *,
        row_filter: Callable[[pd.DataFrame], tuple[pd.DataFrame, dict[str, int]]] | None = None,
        chunk_size: int | None = None,
    ) -> PartnerPasses:
        """Retrieves and aggregates direct partners for the provided seeds in chunks."""
        direction = normalize_direction(direction)
        size = max(1, chunk_size or self.settings.partner_seed_chunk)
        passes: dict[str, pd.DataFrame] = {}
        excluded: dict[str, int] = {}
        # Seeded rather than left empty and filled from the first chunk that
        # aggregates: a gather with no chunks (an empty seed list) otherwise
        # reported filters_applied={}, dropping min_synapses from a block that
        # ConnectionsMirror.partner_passes - documented as having the same
        # result contract - always populates. Chunk aggregation overwrites this
        # with the same min_synapses plus the cleft threshold it actually saw.
        filters: dict[str, Any] = {"min_synapses": min_synapses}
        stats = {"queries": 0, "splits": 0, "retries": 0}

        for pass_dir, as_pre in (("outgoing", True), ("incoming", False)):
            if direction not in (pass_dir, "both"):
                continue
            frames: list[pd.DataFrame] = []
            for syn in self._synapse_chunks(
                cfg, version, seeds, as_pre=as_pre, chunk_size=size, stats=stats
            ):
                if row_filter is not None:
                    syn, extra = row_filter(syn)
                    for k, v in extra.items():
                        excluded[k] = excluded.get(k, 0) + v
                agg = aggregate_edges(syn, self.settings, min_synapses=min_synapses)
                filters = agg.filters_applied
                for k, v in agg.excluded.items():
                    excluded[k] = excluded.get(k, 0) + v
                if not agg.edges.empty:
                    frames.append(agg.edges)
            passes[pass_dir] = pd.concat(frames, ignore_index=True) if frames else empty_edges()

        return PartnerPasses(
            passes=passes,
            filters_applied=filters,
            excluded=excluded,
            cost={
                "seed_neurons": len(seeds),
                "synapse_queries": stats["queries"],
                "seed_chunk_size": size,
                "chunks_split_for_row_cap": stats["splits"],
                "transient_failures_retried": stats["retries"],
                "source": "cave",
                "note": "seeds are queried in chunks; exclusion counters sum over chunks, "
                "so with direction='both' a synapse between two seed neurons is "
                "counted once per pass. Edge weights are not.",
            },
        )

    def _annotated_roots(self) -> set[int] | None:
        """The mirror's covered roots, or None when no mirror is wired (in which
        case 'unidentified' is unknowable rather than empty)."""
        return None if self.mirror is None else self.mirror.annotated_root_set()

    def _apply_annotation_filter(
        self, partners: list[int], spec: HopFilterSpec
    ) -> tuple[list[int], int]:
        """Returns (kept_partners, n_removed). Requires the mirror.

        `kept` is deduplicated because the mirror is a table of ROWS, not a
        lookup keyed by root: a root carrying two annotation records matched
        twice, so it entered the next frontier twice (double-querying its
        synapses and inflating new_neuron_count) while n_removed - computed as
        len(partners) - len(kept) - silently absorbed the duplicate and
        under-reported what the filter had dropped. rollup.group_labels guards
        the same case on its own index.
        """
        if self.mirror is None:
            raise RefusalError(
                "Per-hop annotation filters need the annotation mirror, which is not "
                "available for this dataset.",
                suggestions=["Drop hop_filters, or use dataset 'flywire_fafb_public'."],
            )
        rows = self.mirror.lookup_roots(partners)
        if spec.field not in rows.columns:
            raise InputError(
                f"Unknown annotation field '{spec.field}' in hop filter.",
                suggestions=[f"Known fields: {self.mirror.facet_columns()}"],
            )
        mask = (rows[spec.field].astype("string").str.lower() == spec.value.lower()).fillna(False)
        matched = rows[mask]
        kept = list(dict.fromkeys(int(r) for r in matched["root_id"]))
        return kept, len(partners) - len(kept)

    # --- multi-hop traversal ---

    def traverse(
        self,
        cfg: DatasetConfig,
        version: int,
        seeds: list[int],
        depth: int,
        direction: str,
        min_synapses: int,
        hop_filters: list[HopFilterSpec] | None = None,
        acknowledge_cost: bool = False,
    ) -> TraversalResult:
        direction = normalize_direction(direction)
        if depth < 1:
            raise InputError(
                "depth must be >= 1.",
                suggestions=["Use depth=1 for direct partners (or the cheaper get_partners tool)."],
            )
        if depth > self.settings.hop_ceiling:
            raise RefusalError(
                f"depth={depth} exceeds the hop ceiling ({self.settings.hop_ceiling}). "
                "Multi-hop traversal in dense neuropil grows combinatorially.",
                suggestions=[
                    f"Traverse at depth <= {self.settings.hop_ceiling} with per-hop filters, "
                    "then re-seed a second traversal from the neurons that matter.",
                ],
            )

        visited: set[int] = set(seeds)
        frontier: list[int] = list(seeds)
        hops: list[Hop] = []
        stopped: dict[str, Any] | None = None

        for h in range(1, depth + 1):
            if not frontier:
                stopped = {
                    "reason": "frontier_exhausted",
                    "at_hop": h,
                    "note": "No new neurons remained to expand.",
                }
                break
            if len(frontier) > self.settings.max_frontier:
                stopped = {
                    "reason": "frontier_over_budget",
                    "at_hop": h,
                    "frontier_size": len(frontier),
                    "max_frontier": self.settings.max_frontier,
                    "suggestions": [
                        "Raise min_synapses to shrink each hop.",
                        "Add a hop_filters entry (e.g. super_class) for this hop.",
                        "Seed with a smaller population.",
                    ],
                }
                break
            if h > self.settings.hop_budget and not acknowledge_cost:
                avg_deg = _avg_new_per_source(hops)
                stopped = {
                    "reason": "hop_budget",
                    "at_hop": h,
                    "hop_budget": self.settings.hop_budget,
                    "projected_next_frontier": int(len(frontier) * avg_deg),
                    "note": "Projection = current frontier x mean new-partners-per-neuron "
                    "observed so far. Re-call with acknowledge_cost=true to proceed.",
                }
                break

            agg = self.edges_for(cfg, version, frontier, direction, min_synapses)
            partners = _partner_ids(agg.edges, frontier, direction)

            annotation_filter = None
            excluded = dict(agg.excluded)
            if hop_filters and h - 1 < len(hop_filters):
                spec = hop_filters[h - 1]
                partners, removed = self._apply_annotation_filter(partners, spec)
                annotation_filter = {"field": spec.field, "value": spec.value}
                excluded["partners_removed_by_annotation_filter"] = removed

            new_roots = [p for p in partners if p not in visited]
            annotated = self._annotated_roots()
            unidentified = (
                [r for r in new_roots if r not in annotated] if annotated is not None else []
            )

            frontier_size = len(frontier)
            visited.update(new_roots)
            hops.append(
                Hop(
                    hop=h,
                    frontier_in_size=frontier_size,
                    edges=agg.edges,
                    new_roots=new_roots,
                    unidentified_roots=unidentified,
                    annotation_filter=annotation_filter,
                    filters_applied=agg.filters_applied,
                    excluded=excluded,
                )
            )
            frontier = new_roots

        return TraversalResult(hops=hops, visited=visited, stopped=stopped)

    # --- population-to-population paths ---

    def find_paths(
        self,
        cfg: DatasetConfig,
        version: int,
        sources: list[int],
        targets: list[int],
        max_hops: int,
        min_synapses: int,
        max_paths: int = 5,
    ) -> dict[str, Any]:
        """Performs a bidirectional search to find paths between source and target populations."""
        ceiling = 2 * self.settings.hop_ceiling
        if max_hops < 1 or max_hops > ceiling:
            raise InputError(
                f"max_hops must be between 1 and {ceiling}.",
                suggestions=[f"The default is 3; the ceiling is {ceiling}."],
            )
        if max_paths < 1:
            raise InputError(
                f"max_paths must be at least 1 (got {max_paths}).",
                suggestions=["Use max_paths=5 for the default ranked shortlist."],
            )
        dist_f: dict[int, int] = {s: 0 for s in sources}
        dist_b: dict[int, int] = {t: 0 for t in targets}
        parent_f: dict[int, tuple[int, int]] = {}  # node -> (predecessor, syn_count)
        parent_b: dict[int, tuple[int, int]] = {}  # node -> (successor, syn_count)
        frontier_f, frontier_b = list(sources), list(targets)
        hops_used = 0
        stopped: dict[str, Any] | None = None

        meet = set(dist_f) & set(dist_b)
        while not meet and hops_used < max_hops and frontier_f and frontier_b:
            forward = len(frontier_f) <= len(frontier_b)
            frontier = frontier_f if forward else frontier_b
            if len(frontier) > self.settings.max_frontier:
                stopped = {
                    "reason": "frontier_over_budget",
                    "side": "forward" if forward else "backward",
                    "frontier_size": len(frontier),
                }
                break
            direction = "outgoing" if forward else "incoming"
            agg = self.edges_for(cfg, version, frontier, direction, min_synapses)
            new_frontier: list[int] = []
            for pre, post, w in agg.edges.itertuples(index=False):
                pre_i, post_i, w_i = int(pre), int(post), int(w)
                if forward and pre_i in dist_f and post_i not in dist_f:
                    dist_f[post_i] = dist_f[pre_i] + 1
                    parent_f[post_i] = (pre_i, w_i)
                    new_frontier.append(post_i)
                elif not forward and post_i in dist_b and pre_i not in dist_b:
                    dist_b[pre_i] = dist_b[post_i] + 1
                    parent_b[pre_i] = (post_i, w_i)
                    new_frontier.append(pre_i)
            if forward:
                frontier_f = new_frontier
            else:
                frontier_b = new_frontier
            hops_used += 1
            meet = set(dist_f) & set(dist_b)

        paths = _reconstruct_paths(meet, dist_f, dist_b, parent_f, parent_b, max_paths)
        # Populations that overlap meet at hop 0, which reconstructs as a
        # zero-edge "path" through a single neuron. That is the correct answer,
        # but a bare length-0 path with bottleneck 0 reads like a failed search,
        # so the overlap is named rather than left to be inferred.
        overlap = sorted(set(sources) & set(targets))
        return {
            "paths": paths,
            "hops_used": hops_used,
            "meet_count": len(meet),
            "stopped": stopped,
            "source_target_overlap": {
                "n_neurons": len(overlap),
                "neurons": [str(n) for n in overlap[:_OVERLAP_NEURONS_LISTED]],
                "note": "These neurons are in BOTH populations, so they are their own "
                "path: the zero-length paths below are that fact, not a "
                "connection. Re-run with disjoint populations to search for "
                "synaptic routes between them.",
            }
            if overlap
            else None,
            "strategy": (
                "bidirectional BFS; the smaller frontier expands each round; edges kept only "
                f"at >= {min_synapses} synapses after default cleaning; total expansion budget "
                f"max_hops={max_hops}"
            ),
        }

    # --- induced subgraph ---

    def induced_edges(
        self, cfg: DatasetConfig, version: int, nodes: list[int], min_synapses: int
    ) -> EdgeAggregation:
        if len(nodes) > self.settings.max_induced_nodes:
            raise RefusalError(
                f"Induced subgraph over {len(nodes)} neurons exceeds the "
                f"{self.settings.max_induced_nodes}-node budget (the query is quadratic).",
                suggestions=[
                    "Tighten the population (higher min_synapses upstream, or a "
                    "narrower find_neurons selection), then retry."
                ],
            )
        syn = self.raw_synapses(cfg, version, pre_ids=nodes, post_ids=nodes)
        return aggregate_edges(syn, self.settings, min_synapses=min_synapses)


def _partner_ids(edges: pd.DataFrame, frontier: list[int], direction: str) -> list[int]:
    fset = set(frontier)
    out: set[int] = set()
    if direction in ("outgoing", "both"):
        out.update(int(p) for p in edges.loc[edges["pre"].isin(fset), "post"])
    if direction in ("incoming", "both"):
        out.update(int(p) for p in edges.loc[edges["post"].isin(fset), "pre"])
    return sorted(out)


# Used to project the next frontier before any hop has been observed. Chosen
# high on purpose: over-projecting makes the agent acknowledge a cost it might
# not incur, under-projecting lets it walk into one it cannot afford.
_UNOBSERVED_MEAN_DEGREE = 10.0


def _avg_new_per_source(hops: list[Hop]) -> float:
    if not hops:
        return _UNOBSERVED_MEAN_DEGREE
    ratios = [len(h.new_roots) / max(h.frontier_in_size, 1) for h in hops]
    return max(sum(ratios) / len(ratios), 1.0)


def _reconstruct_paths(
    meet: set[int],
    dist_f: dict[int, int],
    dist_b: dict[int, int],
    parent_f: dict[int, tuple[int, int]],
    parent_b: dict[int, tuple[int, int]],
    max_paths: int,
) -> list[dict[str, Any]]:
    # Over-sample the meet points: the shortest meet is not necessarily the
    # strongest path, and paths are re-ranked by bottleneck weight below.
    candidates = sorted(meet, key=lambda m: dist_f[m] + dist_b[m])[: max_paths * 3]
    paths: list[dict[str, Any]] = []
    for m in candidates:
        nodes: list[int] = []
        edges: list[dict[str, Any]] = []
        # walk back to a source
        cur = m
        back: list[tuple[int, int, int]] = []
        while cur in parent_f:
            prev, w = parent_f[cur]
            back.append((prev, cur, w))
            cur = prev
        nodes.append(cur)
        for pre, post, w in reversed(back):
            nodes.append(post)
            edges.append({"pre": str(pre), "post": str(post), "syn_count": w})
        # walk forward to a target
        cur = m
        while cur in parent_b:
            nxt, w = parent_b[cur]
            edges.append({"pre": str(cur), "post": str(nxt), "syn_count": w})
            nodes.append(nxt)
            cur = nxt
        bottleneck = min((e["syn_count"] for e in edges), default=0)
        paths.append(
            {
                "nodes": [str(n) for n in nodes],
                "edges": edges,
                "length": len(edges),
                "bottleneck_syn_count": bottleneck,
            }
        )
    paths.sort(key=lambda p: (-p["bottleneck_syn_count"], p["length"]))
    return paths[:max_paths]
