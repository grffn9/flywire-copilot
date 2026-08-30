"""get_annotations (polymorphic, coverage gaps) and get_neuron_summary."""

from __future__ import annotations

import pytest

from tests.conftest import SUPERVOXEL, A, C, F, call, sid


@pytest.mark.anyio
async def test_root_id_annotations_with_gaps(server) -> None:
    out = await call(server, "get_annotations", {"identifier": sid(A), "dataset": "fafb"})
    r = out["result"]
    assert r["root_id"] == sid(A)
    assert r["annotations"]["cell_type"] == "DNp01"
    assert "cell_class" in r["coverage_gaps"]  # Ensure null fields are included rather than omitted
    assert r["is_latest_root"] is True


@pytest.mark.anyio
async def test_partial_annotation_gap_is_visible(server) -> None:
    out = await call(server, "get_annotations", {"identifier": sid(C), "dataset": "fafb"})
    r = out["result"]
    assert "cell_type" in r["coverage_gaps"]
    assert r["annotations"]["hemibrain_type"] == "LC10"


@pytest.mark.anyio
async def test_unannotated_root_distinguished_from_absent(server) -> None:
    out = await call(server, "get_annotations", {"identifier": sid(F), "dataset": "fafb"})
    r = out["result"]
    assert r["annotations"] == {}
    assert r["is_latest_root"] is True  # Verify the root exists
    assert any("unannotated" in n for n in out["notes"])


@pytest.mark.anyio
async def test_supervoxel_identifier_resolved(server) -> None:
    out = await call(server, "get_annotations", {"identifier": str(SUPERVOXEL), "dataset": "fafb"})
    assert out["result"]["root_id"] == sid(A)
    assert any("SUPERVOXEL" in n for n in out["notes"])


@pytest.mark.anyio
async def test_point_identifier(server) -> None:
    out = await call(server, "get_annotations", {"identifier": "1000,1000,100", "dataset": "fafb"})
    assert out["result"]["identifier_kind"] == "point"
    assert out["result"]["root_id"] in (sid(A), sid(720575940600000002))


@pytest.mark.anyio
async def test_name_identifier_routes_to_resolution(server) -> None:
    out = await call(server, "get_annotations", {"identifier": "DNp01", "dataset": "fafb"})
    assert out["result"]["identifier_kind"] == "name"
    assert out["result"]["resolution_candidates"]


@pytest.mark.anyio
async def test_summary_is_cheap_orientation(server) -> None:
    out = await call(server, "get_neuron_summary", {"root_id": sid(A), "dataset": "fafb"})
    s = out["result"]["summary"]
    assert s["cell_type"] == "DNp01"
    assert s["super_class"] == "descending"
    assert s["soma_x"] == 100.0
    assert out["result"]["is_latest_root"] is True
