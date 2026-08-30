"""Tests for partner population rollup functionality."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from cave_mcp.config import Settings
from cave_mcp.errors import UpstreamError
from cave_mcp.server import create_server
from cave_mcp.services.annotations_mirror import AnnotationMirror
from cave_mcp.services.rollup import rollup
from tests.conftest import A, B, C, D, FakeCaveBackend, _mirror_df, call, sid

DESCENDING = {"super_class": "descending"}


def build_server(tmp_path, backend=None, **overrides):
    settings = Settings(cache_dir=tmp_path / "c", export_dir=tmp_path / "e", **overrides)
    mirror = AnnotationMirror(settings, loader=_mirror_df, version_info={"source": "test-fixture"})
    return create_server(settings, backend=backend or FakeCaveBackend(), mirror=mirror)


class FlakyBackend(FakeCaveBackend):
    """Simulate transient CAVE failures."""

    def __init__(self, fail_times: int) -> None:
        super().__init__()
        self.remaining = fail_times
        self.calls = 0

    def synapse_query(self, *args, **kwargs):
        self.calls += 1
        if self.remaining > 0:
            self.remaining -= 1
            raise UpstreamError(
                "CAVE call failed: 503 Service Temporarily Unavailable", suggestions=["retry once"]
            )
        return super().synapse_query(*args, **kwargs)


def by_name(groups):
    return {g["group"]: g for g in groups}


# facet population seeding tests


@pytest.mark.anyio
async def test_facets_name_the_seed_population(server) -> None:
    """verify seed generation from facets."""
    out = await call(
        server,
        "get_partners",
        {"facets": DESCENDING, "dataset": "fafb", "direction": "outgoing", "min_synapses": 1},
    )
    assert out["status"] == "ok"
    assert out["filters_applied"]["selection"] == {
        "facets": {"super_class": "descending"},
        "regex": False,
        "matched": 2,
    }
    partners = {p["partner"] for p in out["result"]["partners"]}
    assert partners == {sid(B), sid(C), sid(D)}  # verify partner pooling
    assert out["result"]["total_partner_rows"] == 3


@pytest.mark.anyio
async def test_root_ids_and_facets_are_mutually_exclusive(server) -> None:
    both = await call(
        server, "get_partners", {"root_ids": [sid(A)], "facets": DESCENDING, "dataset": "fafb"}
    )
    assert both["status"] == "error"
    assert both["error"]["kind"] == "invalid_input"
    neither = await call(server, "get_partners", {"dataset": "fafb"})
    assert neither["status"] == "error"


@pytest.mark.anyio
async def test_facet_miss_returns_candidates_not_an_empty_set(server) -> None:
    out = await call(
        server, "get_partners", {"facets": {"super_class": "decending"}, "dataset": "fafb"}
    )
    assert out["status"] == "ok_empty"
    assert out["result"]["candidates"]
    assert out["suggestions"]


# roll-up specific tests


@pytest.mark.anyio
async def test_group_by_cell_type_ranks_types_not_neurons(server) -> None:
    out = await call(
        server,
        "get_partners",
        {
            "facets": DESCENDING,
            "dataset": "fafb",
            "direction": "outgoing",
            "min_synapses": 1,
            "group_by": "cell_type",
        },
    )
    assert out["status"] == "ok"
    assert out["result"]["group_by"] == "cell_type"
    assert out["result"]["seed"]["n_neurons"] == 2
    groups = out["result"]["groups"]["outgoing"]
    assert [g["group"] for g in groups] == ["DNp02", "MBON01", "(unannotated)"]
    assert [g["total_synapses"] for g in groups] == [12, 8, 3]


@pytest.mark.anyio
async def test_group_totals_carry_both_denominators(server) -> None:
    out = await call(
        server,
        "get_partners",
        {
            "facets": DESCENDING,
            "dataset": "fafb",
            "direction": "outgoing",
            "min_synapses": 1,
            "group_by": "cell_type",
        },
    )
    dnp02 = by_name(out["result"]["groups"]["outgoing"])["DNp02"]
    assert dnp02["n_partner_cells"] == 1
    assert dnp02["n_seed_cells_connected"] == 1
    # verify average synapse calculations
    assert dnp02["mean_syn_per_seed_cell"] == 6.0
    assert dnp02["mean_syn_per_connected_seed_cell"] == 12.0
    assert dnp02["pct_of_direction_synapses"] == pytest.approx(52.17, abs=0.01)
    assert any("mean_syn_per_seed_cell divides" in n for n in out["notes"])


@pytest.mark.anyio
async def test_unannotated_partners_are_a_reported_group(server) -> None:
    """verify handling of unannotated partners."""
    out = await call(
        server,
        "get_partners",
        {
            "facets": DESCENDING,
            "dataset": "fafb",
            "direction": "both",
            "min_synapses": 1,
            "group_by": "cell_type",
        },
    )
    outgoing = out["result"]["totals"]["outgoing"]
    assert outgoing["unannotated_synapses"] == 3  # specific edge check
    assert outgoing["partner_cells_in_mirror_without_label"] == 1
    assert outgoing["partner_cells_absent_from_mirror"] == 0
    incoming = out["result"]["totals"]["incoming"]
    assert incoming["unannotated_synapses"] == 6  # specific edge check
    assert incoming["partner_cells_absent_from_mirror"] == 1
    assert incoming["unannotated_pct"] == pytest.approx(33.33, abs=0.01)


@pytest.mark.anyio
async def test_group_by_type_coalesces_cell_type_then_hemibrain_type(server) -> None:
    """verify coalescence of cell_type and hemibrain_type."""
    out = await call(
        server,
        "get_partners",
        {
            "facets": DESCENDING,
            "dataset": "fafb",
            "direction": "outgoing",
            "min_synapses": 1,
            "group_by": "type",
        },
    )
    groups = by_name(out["result"]["groups"]["outgoing"])
    assert groups["LC10"]["total_synapses"] == 3
    assert "(unannotated)" not in groups
    assert out["result"]["totals"]["outgoing"]["synapses"] == 23


@pytest.mark.anyio
async def test_unknown_group_by_field_lists_the_known_ones(server) -> None:
    out = await call(
        server, "get_partners", {"facets": DESCENDING, "dataset": "fafb", "group_by": "vibes"}
    )
    assert out["status"] == "error"
    assert out["error"]["kind"] == "invalid_input"
    assert any("cell_type" in s for s in out["error"]["suggestions"])


@pytest.mark.anyio
async def test_group_by_works_from_root_ids_too(server) -> None:
    out = await call(
        server,
        "get_partners",
        {
            "root_ids": [sid(A), sid(B)],
            "dataset": "fafb",
            "direction": "outgoing",
            "min_synapses": 1,
            "group_by": "cell_type",
        },
    )
    assert by_name(out["result"]["groups"]["outgoing"])["MBON01"]["total_synapses"] == 8


# double-counting tests


@pytest.mark.anyio
async def test_seed_to_seed_edge_is_not_counted_twice(server) -> None:
    """verify seed-to-seed edges are not double-counted."""
    out = await call(
        server,
        "get_partners",
        {
            "root_ids": [sid(A), sid(B)],
            "dataset": "fafb",
            "direction": "both",
            "min_synapses": 1,
            "group_by": "cell_type",
        },
    )
    assert by_name(out["result"]["groups"]["outgoing"])["DNp02"]["total_synapses"] == 12
    assert by_name(out["result"]["groups"]["incoming"])["DNp01"]["total_synapses"] == 12


@pytest.mark.anyio
async def test_seed_to_seed_edge_is_not_counted_twice_ungrouped(server) -> None:
    out = await call(
        server,
        "get_partners",
        {"root_ids": [sid(A), sid(B)], "dataset": "fafb", "direction": "both", "min_synapses": 1},
    )
    rows = [
        (p["seed"], p["partner"], p["direction"], p["syn_count"]) for p in out["result"]["partners"]
    ]
    assert (sid(A), sid(B), "outgoing", 12) in rows
    assert (sid(B), sid(A), "incoming", 12) in rows
    assert not [r for r in rows if r[3] == 24]


# limit and export tests


@pytest.mark.anyio
async def test_limit_applies_per_direction(server) -> None:
    """verify limit parameter semantics."""
    out = await call(
        server,
        "get_partners",
        {
            "facets": DESCENDING,
            "dataset": "fafb",
            "direction": "both",
            "min_synapses": 1,
            "group_by": "cell_type",
            "limit": 1,
        },
    )
    assert out["status"] == "ok_truncated"
    assert set(out["result"]["groups"]) == {"incoming", "outgoing"}
    assert all(len(v) == 1 for v in out["result"]["groups"].values())
    assert out["truncated"]["total"] == {"incoming": 2, "outgoing": 3}
    assert out["truncated"]["next_call"]["arguments"]["export"] is True


@pytest.mark.anyio
async def test_group_export_writes_every_group(server) -> None:
    small = await call(
        server,
        "get_partners",
        {
            "facets": DESCENDING,
            "dataset": "fafb",
            "direction": "outgoing",
            "min_synapses": 1,
            "group_by": "cell_type",
            "limit": 1,
        },
    )
    full = await call(
        server, "get_partners", {**small["truncated"]["next_call"]["arguments"], "min_synapses": 1}
    )
    assert full["status"] == "ok"
    assert full["result"]["rows"] == 3
    assert Path(full["result"]["path"]).exists()
    assert "total_synapses" in full["result"]["columns"]
    assert len(full["result"]["preview"]["outgoing"]) == 3


@pytest.mark.anyio
async def test_grouping_defaults_min_synapses_to_one(server) -> None:
    """verify default edge threshold for grouping."""
    out = await call(
        server,
        "get_partners",
        {"facets": DESCENDING, "dataset": "fafb", "direction": "outgoing", "group_by": "cell_type"},
    )
    assert out["filters_applied"]["min_synapses"] == 1
    assert not any("per neuron PAIR before grouping" in n for n in out["notes"])


@pytest.mark.anyio
async def test_ungrouped_keeps_the_per_pair_default(server) -> None:
    """verify default edge threshold for ungrouped requests."""
    out = await call(
        server, "get_partners", {"facets": DESCENDING, "dataset": "fafb", "direction": "outgoing"}
    )
    assert out["filters_applied"]["min_synapses"] == 5


@pytest.mark.anyio
async def test_explicit_min_synapses_overrides_the_grouped_default(server) -> None:
    """verify explicit thresholds override defaults."""
    out = await call(
        server,
        "get_partners",
        {
            "facets": DESCENDING,
            "dataset": "fafb",
            "direction": "outgoing",
            "min_synapses": 5,
            "group_by": "cell_type",
        },
    )
    assert out["filters_applied"]["min_synapses"] == 5
    assert any("per neuron PAIR before grouping" in n for n in out["notes"])


@pytest.mark.anyio
async def test_unthresholded_rollup_says_it_is_not_codex(server) -> None:
    """verify unthresholded rollup reporting."""
    auto = await call(
        server,
        "get_partners",
        {"facets": DESCENDING, "dataset": "fafb", "direction": "outgoing", "group_by": "cell_type"},
    )
    note = next(n for n in auto["notes"] if "UNTHRESHOLDED" in n)
    assert "defaulted to 1" in note
    assert "min_synapses=5" in note

    asked = await call(
        server,
        "get_partners",
        {
            "facets": DESCENDING,
            "dataset": "fafb",
            "direction": "outgoing",
            "min_synapses": 1,
            "group_by": "cell_type",
        },
    )
    note = next(n for n in asked["notes"] if "UNTHRESHOLDED" in n)
    assert "defaulted to 1" not in note


@pytest.mark.anyio
async def test_ungrouped_never_claims_to_be_unthresholded(server) -> None:
    """verify ungrouped requests do not carry threshold notes."""
    out = await call(
        server,
        "get_partners",
        {"facets": DESCENDING, "dataset": "fafb", "direction": "outgoing", "min_synapses": 1},
    )
    assert not any("UNTHRESHOLDED" in n for n in out["notes"])


# chunking tests


@pytest.mark.anyio
async def test_seeds_are_queried_in_chunks(tmp_path) -> None:
    server = build_server(tmp_path, partner_seed_chunk=1)
    out = await call(
        server,
        "get_partners",
        {
            "facets": DESCENDING,
            "dataset": "fafb",
            "direction": "both",
            "min_synapses": 1,
            "group_by": "cell_type",
        },
    )
    # verify chunk passes
    assert out["result"]["cost"]["synapse_queries"] == 4
    assert out["result"]["cost"]["seed_chunk_size"] == 1
    # verify answer stability
    assert by_name(out["result"]["groups"]["outgoing"])["DNp02"]["total_synapses"] == 12


@pytest.mark.anyio
async def test_a_chunk_over_the_row_cap_is_split_and_retried(tmp_path) -> None:
    """verify chunk splitting on row cap."""
    server = build_server(tmp_path, row_cap=25, partner_seed_chunk=2)
    out = await call(
        server,
        "get_partners",
        {
            "facets": DESCENDING,
            "dataset": "fafb",
            "direction": "outgoing",
            "min_synapses": 1,
            "group_by": "cell_type",
        },
    )
    assert out["status"] == "ok"
    assert out["result"]["cost"]["chunks_split_for_row_cap"] > 0
    assert by_name(out["result"]["groups"]["outgoing"])["DNp02"]["total_synapses"] == 12


@pytest.mark.anyio
async def test_row_cap_still_hard_errors_when_one_neuron_is_too_dense(tmp_path) -> None:
    """verify truncation on dense neurons."""
    server = build_server(tmp_path, row_cap=15, partner_seed_chunk=2)
    out = await call(
        server,
        "get_partners",
        {"facets": DESCENDING, "dataset": "fafb", "direction": "outgoing", "min_synapses": 1},
    )
    assert out["status"] == "error"
    assert out["error"]["kind"] == "truncated"


@pytest.mark.anyio
async def test_large_population_projects_its_cost_before_running(tmp_path) -> None:
    server = build_server(tmp_path, partner_cost_ack_seeds=1)
    out = await call(
        server,
        "get_partners",
        {
            "facets": DESCENDING,
            "dataset": "fafb",
            "direction": "both",
            "min_synapses": 1,
            "group_by": "cell_type",
        },
    )
    assert out["status"] == "error"
    assert out["error"]["kind"] == "refused"
    assert out["error"]["details"]["projected_synapse_queries"] == 2
    resumed = await call(
        server,
        "get_partners",
        {
            **out["error"]["details"]["next_call"]["arguments"],
            "min_synapses": 1,
            "group_by": "cell_type",
        },
    )
    assert resumed["status"] == "ok"


@pytest.mark.anyio
async def test_population_ceiling_refuses_outright(tmp_path) -> None:
    server = build_server(tmp_path, max_partner_seeds=1)
    out = await call(
        server, "get_partners", {"facets": DESCENDING, "dataset": "fafb", "acknowledge_cost": True}
    )
    assert out["status"] == "error"
    assert out["error"]["kind"] == "refused"
    assert out["error"]["details"]["max_partner_seeds"] == 1


@pytest.mark.anyio
async def test_transient_upstream_failure_is_retried(tmp_path) -> None:
    """verify transient failure retries."""
    backend = FlakyBackend(fail_times=1)
    server = build_server(tmp_path, backend=backend, partner_chunk_retry_backoff_seconds=0.0)
    out = await call(
        server,
        "get_partners",
        {
            "facets": DESCENDING,
            "dataset": "fafb",
            "direction": "outgoing",
            "min_synapses": 1,
            "group_by": "cell_type",
        },
    )
    assert out["status"] == "ok"
    assert out["result"]["cost"]["transient_failures_retried"] == 1
    assert by_name(out["result"]["groups"]["outgoing"])["DNp02"]["total_synapses"] == 12


@pytest.mark.anyio
async def test_persistent_upstream_failure_reports_progress(tmp_path) -> None:
    server = build_server(
        tmp_path,
        backend=FlakyBackend(fail_times=99),
        partner_chunk_retries=2,
        partner_chunk_retry_backoff_seconds=0.0,
    )
    out = await call(
        server, "get_partners", {"facets": DESCENDING, "dataset": "fafb", "direction": "outgoing"}
    )
    assert out["status"] == "error"
    assert out["error"]["kind"] == "upstream_failure"
    assert "failed after 3 attempts" in out["error"]["message"]
    assert out["error"]["details"]["successful_chunk_queries"] == 0


@pytest.mark.anyio
async def test_next_call_repeats_a_root_id_seed(tmp_path) -> None:
    """verify root id seeding round-trip."""
    server = build_server(tmp_path, partner_cost_ack_seeds=1)
    refused = await call(
        server,
        "get_partners",
        {"root_ids": [sid(A), sid(B)], "dataset": "fafb", "direction": "outgoing"},
    )
    assert refused["error"]["kind"] == "refused"
    resumed = await call(
        server,
        "get_partners",
        {
            **refused["error"]["details"]["next_call"]["arguments"],
            "min_synapses": 1,
            "group_by": "cell_type",
            "limit": 1,
        },
    )
    assert resumed["status"] == "ok_truncated"
    followed = await call(server, "get_partners", resumed["truncated"]["next_call"]["arguments"])
    assert followed["status"] == "ok"
    assert followed["result"]["rows"] == 3


# pair completeness tests


def _labels(pairs: dict[int, str]) -> pd.Series:
    return pd.Series(list(pairs.values()), index=pd.Index(list(pairs)), dtype="string")


def test_rollup_reports_possible_pairs_and_calls_a_partial_group_partial() -> None:
    """verify reporting of partial pair patterns."""
    edges = pd.DataFrame(
        [
            {"partner": C, "seed": A, "syn_count": 10},
            {"partner": D, "seed": B, "syn_count": 5},
        ]
    )
    groups, _ = rollup(edges, _labels({C: "PFL3", D: "PFL3"}), n_seed_neurons=2)
    g = groups[0]
    assert g["n_partner_cells"] == 2
    assert g["n_seed_cells_connected"] == 2
    assert g["n_edges"] == 2
    assert g["possible_pairs"] == 4
    assert g["pair_pattern"] == "partial"


def test_rollup_calls_a_saturated_group_complete() -> None:
    edges = pd.DataFrame(
        [
            {"partner": C, "seed": A, "syn_count": 10},
            {"partner": C, "seed": B, "syn_count": 4},
            {"partner": D, "seed": A, "syn_count": 3},
            {"partner": D, "seed": B, "syn_count": 2},
        ]
    )
    groups, _ = rollup(edges, _labels({C: "PFL3", D: "PFL3"}), n_seed_neurons=2)
    g = groups[0]
    assert g["n_edges"] == g["possible_pairs"] == 4
    assert g["pair_pattern"] == "complete"


def test_rollup_pair_fields_ignore_seeds_that_never_connected() -> None:
    """verify possible pairs ignores unconnected seeds."""
    edges = pd.DataFrame([{"partner": C, "seed": A, "syn_count": 10}])
    groups, _ = rollup(edges, _labels({C: "PFL3"}), n_seed_neurons=50)
    assert groups[0]["possible_pairs"] == 1
    assert groups[0]["pair_pattern"] == "complete"


@pytest.mark.anyio
async def test_grouped_response_carries_the_pair_fields(server) -> None:
    out = await call(
        server,
        "get_partners",
        {
            "facets": DESCENDING,
            "dataset": "fafb",
            "direction": "outgoing",
            "group_by": "type",
            "min_synapses": 1,
        },
    )
    for group in out["result"]["groups"]["outgoing"]:
        assert group["possible_pairs"] >= group["n_edges"]
        assert group["pair_pattern"] in ("complete", "partial")


# explicit parameter tests


@pytest.mark.anyio
async def test_defaulted_names_the_parameters_the_caller_did_not_set(server) -> None:
    """verify reporting of default parameters."""
    out = await call(
        server, "get_partners", {"root_ids": [sid(A)], "dataset": "fafb", "direction": "outgoing"}
    )
    assert out["filters_applied"]["defaulted"] == ["min_synapses", "source"]


@pytest.mark.anyio
async def test_explicit_values_are_never_reported_as_defaults(server) -> None:
    out = await call(
        server,
        "get_partners",
        {
            "root_ids": [sid(A)],
            "dataset": "fafb",
            "direction": "outgoing",
            "min_synapses": 1,
            "source": "cave",
        },
    )
    assert out["filters_applied"]["defaulted"] == []
