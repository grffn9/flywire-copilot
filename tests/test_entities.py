"""Tests for resolve_entity and find_neurons, covering empty results."""

from __future__ import annotations

import pytest

from tests.conftest import A, B, C, E, call, sid


@pytest.mark.anyio
async def test_exact_match_ranked_first_with_tier(server) -> None:
    out = await call(server, "resolve_entity", {"term": "DNp01", "dataset": "fafb"})
    top = out["result"]["candidates"][0]
    assert top["value"] == "DNp01"
    assert top["match_kind"] == "exact"
    assert top["tier"] in ("hemibrain type", "cell type")
    assert top["live_count"] == 1
    # Ensure the source table and version are included in notes.
    assert any("mirror" in n for n in out["notes"])


@pytest.mark.anyio
async def test_typo_returns_near_misses_never_bare_empty(server) -> None:
    """Typo queries should return ranked suggestions, not empty."""
    out = await call(server, "resolve_entity", {"term": "DNpo1", "dataset": "fafb"})
    assert out["status"] == "ok"
    values = [c["value"] for c in out["result"]["candidates"]]
    assert "DNp01" in values


@pytest.mark.anyio
async def test_gibberish_still_carries_suggestions(server) -> None:
    out = await call(server, "resolve_entity", {"term": "zzqxv-42-nonsense", "dataset": "fafb"})
    if out["status"] == "ok_empty":
        assert out["suggestions"]
        assert out["query_echo"]["term"] == "zzqxv-42-nonsense"
    else:  # Fuzzy matching might return results, which is acceptable.
        assert out["result"]["candidates"]


@pytest.mark.anyio
async def test_find_neurons_by_facet_with_matched_columns(server) -> None:
    out = await call(server, "find_neurons", {"dataset": "fafb", "super_class": "descending"})
    r = out["result"]
    assert set(r["root_ids"]) == {sid(A), sid(B)}
    assert r["total_matched"] == 2
    assert "super_class" in r["matched_facets"]
    # Track coverage gaps (e.g., cell_class being null).
    assert r["annotation_coverage_gaps_in_selection"].get("cell_class") == 2


@pytest.mark.anyio
async def test_find_neurons_type_spans_type_columns(server) -> None:
    """Queries for 'type' should also check hemibrain_type."""
    out = await call(server, "find_neurons", {"dataset": "fafb", "type": "LC10"})
    assert out["result"]["root_ids"] == [sid(C)]
    assert "hemibrain_type" in out["result"]["matched_facets"]["type"]


@pytest.mark.anyio
async def test_find_neurons_bad_value_returns_candidates(server) -> None:
    out = await call(server, "find_neurons", {"dataset": "fafb", "super_class": "descnding"})
    assert out["status"] == "ok_empty"
    assert out["query_echo"]
    assert any(c["value"] == "descending" for c in out["result"]["candidates"])


@pytest.mark.anyio
async def test_find_neurons_no_facets_is_invalid(server) -> None:
    out = await call(server, "find_neurons", {"dataset": "fafb"})
    assert out["status"] == "error"
    assert out["error"]["kind"] == "invalid_input"


@pytest.mark.anyio
async def test_every_declared_facet_has_a_backing_column(mirror) -> None:
    """Advertised facets must correspond to real mirror columns to avoid errors."""
    from cave_mcp.services.annotations_mirror import FACET_COLUMNS, resolve_facet

    declared = (
        "type",
        "side",
        "super_class",
        "cell_class",
        "cell_sub_class",
        "nerve",
        "flow",
        "hemilineage",
        "morphology_group",
        "top_nt",
    )
    columns = set(mirror.df.columns)
    for facet in declared:
        if facet in ("type", "hemilineage"):
            continue  # Fan-out facets are tested independently.
        assert resolve_facet(facet) in columns, facet
    for column in FACET_COLUMNS:
        assert column in columns, column


@pytest.mark.anyio
async def test_morphology_group_facet_is_usable(server) -> None:
    """Verify that morphology_group maps to an actual mirror column."""
    out = await call(
        server, "find_neurons", {"dataset": "fafb", "morphology_group": "nonexistent-group"}
    )
    assert out["status"] == "ok_empty"  # Should return empty, not fail due to a missing facet.


@pytest.mark.anyio
async def test_top_nt_accepts_either_vocabulary(server) -> None:
    """Ensure 'ach' and 'acetylcholine' queries return identical results."""
    short = await call(server, "find_neurons", {"dataset": "fafb", "top_nt": "ach"})
    long = await call(server, "find_neurons", {"dataset": "fafb", "top_nt": "acetylcholine"})
    assert short["status"] == "ok"
    assert short["result"]["root_ids"] == long["result"]["root_ids"] == [sid(A), sid(E)]


@pytest.mark.anyio
async def test_truncation_is_a_status_and_the_handoff_completes(server) -> None:
    """Truncated results must indicate they are incomplete and offer a valid next action."""
    out = await call(
        server, "find_neurons", {"dataset": "fafb", "super_class": "descending", "limit": 1}
    )
    assert out["status"] == "ok_truncated"  # Must indicate truncation in the status.
    t = out["truncated"]
    assert (t["returned"], t["total"]) == (1, 2)
    assert "NOT ranked" in t["selection_order"]
    assert t["next_call"]["tool"] == "export_table"

    # The suggested call should successfully export the complete data.
    nxt = await call(server, "export_table", t["next_call"]["arguments"])
    assert nxt["status"] == "ok"
    assert nxt["result"]["rows"] == 2  # Should include all rows, not just the truncated preview.
    assert nxt["filters_applied"]["selection"]["matched"] == 2


@pytest.mark.anyio
async def test_complete_selection_stays_plain_ok(server) -> None:
    out = await call(server, "find_neurons", {"dataset": "fafb", "super_class": "descending"})
    assert out["status"] == "ok"
    assert "truncated" not in out
