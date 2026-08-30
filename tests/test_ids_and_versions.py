"""Tests for ID resolution and versioning."""

from __future__ import annotations

import pytest

from tests.conftest import STALE, A, B, call, sid


@pytest.mark.anyio
async def test_18_digit_round_trip_as_strings(server) -> None:
    """18-digit IDs should be returned precisely as strings."""
    out = await call(server, "resolve_ids", {"dataset": "fafb", "ids": [sid(A)]})
    assert out["status"] == "ok"
    row = out["result"]["ids"][0]
    assert row["id"] == sid(A)
    assert isinstance(row["id"], str)
    assert row["is_latest"] is True


@pytest.mark.anyio
async def test_stale_id_returns_both_pinned_and_current(server) -> None:
    out = await call(server, "resolve_ids", {"dataset": "fafb", "ids": [sid(STALE)]})
    row = out["result"]["ids"][0]
    assert row["is_latest"] is False
    assert row["current_ids"] == [sid(B)]
    assert row["id"] == sid(STALE)  # Keep the pinned ID in the response.


@pytest.mark.anyio
async def test_malformed_id_is_rejected_with_actionable_error(server) -> None:
    out = await call(server, "resolve_ids", {"dataset": "fafb", "ids": ["12ab"]})
    assert out["status"] == "error"
    assert out["error"]["kind"] == "invalid_input"
    assert out["error"]["suggestions"]


@pytest.mark.anyio
async def test_trailing_zero_id_flagged_as_float64_signature(server) -> None:
    corrupt = "720575940600001000"  # Check for IDs with the rounding signature (ends in 000).
    out = await call(server, "resolve_ids", {"dataset": "fafb", "ids": [corrupt]})
    row = out["result"]["ids"][0]
    assert "float64" in row["warning"]


@pytest.mark.anyio
async def test_name_resolution_reports_matched_tier(server) -> None:
    out = await call(server, "resolve_ids", {"dataset": "fafb", "names": ["DNp01"]})
    row = out["result"]["names"][0]
    assert row["matched_tier"] == "hemibrain_type"
    assert row["fallback_order"][0] == "hemibrain_type"
    assert row["candidates"][0]["value"] == "DNp01"


@pytest.mark.anyio
async def test_point_resolution_states_its_method(server) -> None:
    out = await call(server, "resolve_ids", {"dataset": "fafb", "points": ["1000,1000,100"]})
    row = out["result"]["points"][0]
    assert row["resolved_root_id"] in (sid(A), sid(B))
    assert "heuristic" in row["method"]


@pytest.mark.anyio
async def test_version_stamp_on_every_response(server) -> None:
    """Verify that the latest unexpired version is correctly resolved."""
    out = await call(
        server, "get_neuron_summary", {"root_id": sid(A), "dataset": "flywire_fafb_public"}
    )
    v = out["versions"]
    assert v["materialization_version"] == 783
    assert v["synapse_table"] == "synapses_nt_v1"
    assert v["segmentation_source"] is not None
    assert v["annotation_source"] == "mirror"
    assert v["annotation_version"]["source"] == "test-fixture"


@pytest.mark.anyio
async def test_dataset_alias_resolution_and_unknown_dataset(server) -> None:
    ok = await call(server, "get_neuron_summary", {"root_id": sid(A), "dataset": "fafb"})
    assert ok["dataset"] == "flywire_fafb_public"
    bad = await call(server, "get_neuron_summary", {"root_id": sid(A), "dataset": "nope"})
    assert bad["status"] == "error"
    assert "Known datasets" in " ".join(bad["error"]["suggestions"])


@pytest.mark.anyio
async def test_name_tiers_report_availability(server) -> None:
    """Explicitly list unavailable naming tiers instead of skipping them."""
    out = await call(server, "resolve_ids", {"dataset": "fafb", "names": ["DNp01"]})
    row = out["result"]["names"][0]
    assert row["fallback_order"] == ["hemibrain_type", "cell_type", "supertype"]
    assert row["tiers_unavailable"] == []


@pytest.mark.anyio
async def test_identifier_count_is_capped(server) -> None:
    """Responses exceeding the identifier cap should return an error."""
    too_many = [sid(720575940600000000 + i) for i in range(201)]
    out = await call(server, "resolve_ids", {"dataset": "fafb", "ids": too_many})
    assert out["status"] == "error"
    assert out["error"]["kind"] == "invalid_input"
    assert out["error"]["details"]["max_identifiers"] == 200
    assert any("export_table" in s for s in out["error"]["suggestions"])
    ok = await call(server, "resolve_ids", {"dataset": "fafb", "ids": too_many[:200]})
    assert ok["status"] == "ok"
