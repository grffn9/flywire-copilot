"""Tests for connectivity traversal and pathfinding."""

from __future__ import annotations

from pathlib import Path

import pytest

from cave_mcp.config import Settings
from tests.conftest import A, B, C, D, E, F, call, sid


@pytest.mark.anyio
async def test_two_hop_traversal_retains_each_hop(server) -> None:
    out = await call(
        server,
        "traverse_connectivity",
        {"seed_ids": [sid(A)], "dataset": "fafb", "depth": 2, "direction": "outgoing"},
    )
    hops = out["result"]["hops"]
    assert len(hops) == 2
    assert hops[0]["new_neurons"] == [sid(B)]
    assert hops[1]["new_neurons"] == [sid(D)]
    assert out["result"]["total_neurons_reached"] == 2
    # Ensure filters are recorded for each hop.
    assert hops[0]["filters_applied"]["min_synapses"] == 5
    assert hops[0]["excluded"]["synapses_autapse"] == 2


@pytest.mark.anyio
async def test_hop_budget_pauses_with_projection(server) -> None:
    out = await call(
        server,
        "traverse_connectivity",
        {"seed_ids": [sid(A)], "dataset": "fafb", "depth": 3, "direction": "outgoing"},
    )
    stopped = out["result"]["stopped"]
    assert stopped["reason"] == "hop_budget"
    assert stopped["at_hop"] == 3
    assert "projected_next_frontier" in stopped
    assert len(out["result"]["hops"]) == 2

    resumed = await call(
        server,
        "traverse_connectivity",
        {
            "seed_ids": [sid(A)],
            "dataset": "fafb",
            "depth": 3,
            "direction": "outgoing",
            "acknowledge_cost": True,
        },
    )
    hops = resumed["result"]["hops"]
    assert len(hops) == 3
    assert hops[2]["new_neurons"] == [sid(E)]


@pytest.mark.anyio
async def test_depth_over_ceiling_is_refused(server) -> None:
    out = await call(
        server, "traverse_connectivity", {"seed_ids": [sid(A)], "dataset": "fafb", "depth": 9}
    )
    assert out["status"] == "error"
    assert out["error"]["kind"] == "refused"
    assert out["error"]["suggestions"]


@pytest.mark.anyio
async def test_per_hop_annotation_filter_reported(server) -> None:
    out = await call(
        server,
        "traverse_connectivity",
        {
            "seed_ids": [sid(A)],
            "dataset": "fafb",
            "depth": 1,
            "direction": "outgoing",
            "min_synapses": 2,
            "hop_filters": [{"field": "super_class", "value": "visual_projection"}],
        },
    )
    hop = out["result"]["hops"][0]
    assert hop["new_neurons"] == [sid(C)]
    assert hop["annotation_filter"] == {"field": "super_class", "value": "visual_projection"}
    assert hop["excluded"]["partners_removed_by_annotation_filter"] == 1


@pytest.mark.anyio
async def test_unidentified_neurons_tracked_per_hop(server) -> None:
    """Unidentified neurons must be explicitly reported."""
    out = await call(
        server,
        "traverse_connectivity",
        {"seed_ids": [sid(A)], "dataset": "fafb", "depth": 1, "direction": "incoming"},
    )
    hop = out["result"]["hops"][0]
    assert sid(F) in hop["new_neurons"]
    assert hop["unidentified_count"] == 1
    assert hop["unidentified_neurons"] == [sid(F)]


@pytest.mark.anyio
async def test_find_paths_ranked_with_edge_weights(server) -> None:
    out = await call(
        server,
        "find_paths",
        {
            "source_ids": [sid(A)],
            "target_ids": [sid(E)],
            "dataset": "fafb",
            "max_hops": 3,
            "min_synapses": 5,
        },
    )
    paths = out["result"]["paths"]
    assert paths
    assert paths[0]["nodes"] == [sid(A), sid(B), sid(D), sid(E)]
    assert [e["syn_count"] for e in paths[0]["edges"]] == [12, 8, 6]
    assert paths[0]["bottleneck_syn_count"] == 6
    assert "bidirectional BFS" in out["result"]["strategy"]


@pytest.mark.anyio
async def test_find_paths_lower_threshold_finds_shorter_path(server) -> None:
    out = await call(
        server,
        "find_paths",
        {
            "source_ids": [sid(A)],
            "target_ids": [sid(E)],
            "dataset": "fafb",
            "max_hops": 3,
            "min_synapses": 2,
        },
    )
    lengths = [p["length"] for p in out["result"]["paths"]]
    assert 2 in lengths  # A -> C -> E


@pytest.mark.anyio
async def test_no_path_is_a_positive_result(server) -> None:
    """A valid search with no path should return a positive empty result."""
    out = await call(
        server,
        "find_paths",
        {"source_ids": [sid(E)], "target_ids": [sid(A)], "dataset": "fafb", "max_hops": 3},
    )
    assert out["status"] == "ok_empty"
    assert "positive finding" in out["message"]
    assert out["filters_applied"]["max_hops"] == 3
    assert out["suggestions"]


@pytest.mark.anyio
async def test_subgraph_is_a_graph_object(server) -> None:
    out = await call(
        server,
        "get_subgraph",
        {"root_ids": [sid(A), sid(B), sid(C), sid(E)], "dataset": "fafb", "min_synapses": 2},
    )
    r = out["result"]
    assert r["node_count"] == 4
    assert r["edge_count"] == 3
    assert r["stats"]["weakly_connected_components"] == 1
    assert r["stats"]["total_synapses_in_graph"] == 22
    edges = {(e["pre"], e["post"]): e["syn_count"] for e in r["edges"]}
    assert edges[(sid(A), sid(B))] == 12
    assert edges[(sid(C), sid(E))] == 7


@pytest.mark.anyio
async def test_traversal_per_hop_ids_are_capped_and_exportable(server) -> None:
    """Ensure the limit parameter bounds the per-hop neuron list."""
    out = await call(
        server,
        "traverse_connectivity",
        {"seed_ids": [sid(A)], "dataset": "fafb", "depth": 2, "min_synapses": 1, "limit": 1},
    )
    assert out["status"] == "ok_truncated"
    t = out["truncated"]
    assert t["returned"] < t["total"]
    assert all(len(h["new_neurons"]) <= 1 for h in out["result"]["hops"])
    assert all(
        h["new_neuron_count"] >= len(h["new_neurons"]) for h in out["result"]["hops"]
    )  # Maintain exact counts despite truncation.

    full = await call(
        server, "traverse_connectivity", {**t["next_call"]["arguments"], "min_synapses": 1}
    )
    assert full["status"] == "ok"
    assert full["result"]["export"]["rows"] == t["total"]
    assert Path(full["result"]["export"]["path"]).exists()
    assert "hop" in full["result"]["export"]["columns"]


@pytest.mark.anyio
async def test_max_paths_is_clamped_like_every_other_limit(server) -> None:
    """Verify that max_paths is properly clamped to avoid unbounded processing."""
    out = await call(
        server,
        "find_paths",
        {
            "source_ids": [sid(A)],
            "target_ids": [sid(E)],
            "dataset": "fafb",
            "min_synapses": 1,
            "max_paths": 10_000_000,
        },
    )
    assert out["status"] == "ok"
    assert out["filters_applied"]["max_paths"] == Settings().max_result_limit

    floored = await call(
        server,
        "find_paths",
        {
            "source_ids": [sid(A)],
            "target_ids": [sid(E)],
            "dataset": "fafb",
            "min_synapses": 1,
            "max_paths": 0,
        },
    )
    assert floored["status"] == "ok"
    assert floored["filters_applied"]["max_paths"] == 1
    assert len(floored["result"]["paths"]) == 1


# --- which threshold the caller chose ----------------------------------------


@pytest.mark.anyio
async def test_traversal_tools_name_a_defaulted_threshold(server) -> None:
    """Server-defaulted thresholds should be indicated as such."""
    walk = await call(
        server,
        "traverse_connectivity",
        {"seed_ids": [sid(A)], "dataset": "fafb", "depth": 1, "direction": "outgoing"},
    )
    assert walk["filters_applied"]["defaulted"] == ["min_synapses"]

    graph = await call(server, "get_subgraph", {"root_ids": [sid(A), sid(B)], "dataset": "fafb"})
    assert graph["filters_applied"]["defaulted"] == ["min_synapses"]

    paths = await call(
        server, "find_paths", {"source_ids": [sid(A)], "target_ids": [sid(E)], "dataset": "fafb"}
    )
    assert paths["filters_applied"]["defaulted"] == ["min_synapses"]

    explicit = await call(
        server,
        "traverse_connectivity",
        {
            "seed_ids": [sid(A)],
            "dataset": "fafb",
            "depth": 1,
            "direction": "outgoing",
            "min_synapses": 2,
        },
    )
    assert explicit["filters_applied"]["defaulted"] == []
