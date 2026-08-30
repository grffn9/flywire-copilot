"""get_partners: default filters, exclusion counts, empty-result handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.conftest import A, B, C, F, call, sid


@pytest.mark.anyio
async def test_outgoing_partners_cleaned_and_counted(server) -> None:
    out = await call(
        server, "get_partners", {"root_ids": [sid(A)], "dataset": "fafb", "direction": "outgoing"}
    )
    assert out["status"] == "ok"
    partners = out["result"]["partners"]
    # A->B (12 clear synapses) is kept; A->C (3) falls below min_synapses=5;
    # autapses and background connections are removed.
    assert [p["partner"] for p in partners] == [sid(B)]
    assert partners[0]["syn_count"] == 12
    ex = out["excluded"]
    assert ex["synapses_cleft_score_low"] == 3
    assert ex["synapses_autapse"] == 2
    assert ex["synapses_background_id_0"] == 1
    assert ex["edges_below_min_synapses"] == 1
    f = out["filters_applied"]
    assert f["min_synapses"] == 5
    assert f["cleft_score_threshold"] == 50


@pytest.mark.anyio
async def test_partner_annotations_show_coverage_gap_partner(server) -> None:
    """Verify that unannotated partners (like F, not in the mirror) are included with null
    annotations,
    ensuring they are not omitted from the results."""
    out = await call(
        server, "get_partners", {"root_ids": [sid(A)], "dataset": "fafb", "direction": "incoming"}
    )
    partners = {p["partner"]: p for p in out["result"]["partners"]}
    assert sid(F) in partners
    assert partners[sid(F)]["annotation"] is None


@pytest.mark.anyio
async def test_min_synapses_is_tunable(server) -> None:
    out = await call(
        server,
        "get_partners",
        {"root_ids": [sid(A)], "dataset": "fafb", "direction": "outgoing", "min_synapses": 2},
    )
    got = {p["partner"] for p in out["result"]["partners"]}
    assert got == {sid(B), sid(C)}


@pytest.mark.anyio
async def test_neuropil_filter_applies_when_column_exists(server) -> None:
    out = await call(
        server,
        "get_partners",
        {
            "root_ids": [sid(A)],
            "dataset": "fafb",
            "direction": "outgoing",
            "min_synapses": 1,
            "neuropil": "LOB",
        },
    )
    got = {p["partner"] for p in out["result"]["partners"]}
    assert got == {sid(C)}
    assert out["excluded"]["synapses_outside_neuropil"] > 0


@pytest.mark.anyio
async def test_nt_filter(server) -> None:
    out = await call(
        server,
        "get_partners",
        {
            "root_ids": [sid(A)],
            "dataset": "fafb",
            "direction": "outgoing",
            "min_synapses": 1,
            "nt": "ach",
        },
    )
    got = {p["partner"] for p in out["result"]["partners"]}
    assert sid(B) in got


@pytest.mark.anyio
async def test_empty_result_carries_query_and_suggestions(server) -> None:
    """Ensure that a high threshold resulting in no partners returns an echo and suggestions
    rather than a bare empty response."""
    out = await call(
        server,
        "get_partners",
        {"root_ids": [sid(A)], "dataset": "fafb", "direction": "outgoing", "min_synapses": 500},
    )
    assert out["status"] == "ok_empty"
    assert out["query_echo"]["min_synapses"] == 500
    assert out["suggestions"]


@pytest.mark.anyio
async def test_direction_synonyms(server) -> None:
    down = await call(
        server, "get_partners", {"root_ids": [sid(A)], "dataset": "fafb", "direction": "downstream"}
    )
    assert [p["partner"] for p in down["result"]["partners"]] == [sid(B)]
    bad = await call(
        server, "get_partners", {"root_ids": [sid(A)], "dataset": "fafb", "direction": "sideways"}
    )
    assert bad["status"] == "error"


@pytest.mark.anyio
async def test_nt_filter_accepts_either_vocabulary(server) -> None:
    """Verify that both short (e.g., 'ach') and full (e.g., 'acetylcholine') neurotransmitter
    names work."""
    short = await call(
        server,
        "get_partners",
        {"root_ids": [sid(A)], "dataset": "fafb", "direction": "outgoing", "nt": "ach"},
    )
    long = await call(
        server,
        "get_partners",
        {"root_ids": [sid(A)], "dataset": "fafb", "direction": "outgoing", "nt": "acetylcholine"},
    )
    assert short["status"] == long["status"] == "ok"
    assert short["result"]["partners"] == long["result"]["partners"]
    # Confirm that the response reports the canonical internal name used, regardless of input
    # spelling.
    assert long["filters_applied"]["nt"] == "ach"
    bad = await call(
        server, "get_partners", {"root_ids": [sid(A)], "dataset": "fafb", "nt": "vibes"}
    )
    assert bad["status"] == "error"


@pytest.mark.anyio
async def test_partner_truncation_is_a_status(server) -> None:
    out = await call(
        server,
        "get_partners",
        {
            "root_ids": [sid(A)],
            "dataset": "fafb",
            "direction": "outgoing",
            "min_synapses": 1,
            "limit": 1,
        },
    )
    assert out["status"] == "ok_truncated"
    assert out["truncated"]["total"] == 2
    assert "ranked by synapse count" in out["truncated"]["selection_order"]


@pytest.mark.anyio
async def test_partner_export_writes_every_row(server) -> None:
    """Verify that the subsequent call suggestion for truncated results retrieves the complete
    list."""
    small = await call(
        server,
        "get_partners",
        {
            "root_ids": [sid(A)],
            "dataset": "fafb",
            "direction": "outgoing",
            "min_synapses": 1,
            "limit": 1,
        },
    )
    assert small["status"] == "ok_truncated"
    full = await call(
        server, "get_partners", {**small["truncated"]["next_call"]["arguments"], "min_synapses": 1}
    )
    assert full["status"] == "ok"  # File export constitutes a complete response
    # Ensure all partners are included, not just the subset
    assert full["result"]["rows"] == 2
    assert full["result"]["total_partner_rows"] == 2
    assert Path(full["result"]["path"]).exists()
    assert "syn_count" in full["result"]["columns"]
    # Verify the preview remains functional without the file
    assert len(full["result"]["preview"]) == 2
