"""Tests for neurotransmitter retrieval, dataset comparison, export, and link generation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from cave_mcp.server import create_server
from cave_mcp.services.tables import column_profile
from tests.conftest import A, B, C, D, E, F, call, sid


@pytest.mark.anyio
async def test_nt_rule_always_stated(server) -> None:
    out = await call(server, "get_neurotransmitters", {"root_ids": [sid(A)], "dataset": "fafb"})
    assert out["filters_applied"]["rule"] == "majority"
    assert "majority" in out["filters_applied"]["rule_statement"]
    neuron = out["result"]["neurons"][0]
    assert neuron["top_nt"] == "ach"
    assert neuron["majority_fraction"] == 1.0
    assert neuron["n_synapses_used"] == 15  # autapses and background ID 0 are dropped


@pytest.mark.anyio
async def test_nt_alternative_rule(server) -> None:
    out = await call(
        server,
        "get_neurotransmitters",
        {"root_ids": [sid(A)], "dataset": "fafb", "rule": "avg_confidence"},
    )
    neuron = out["result"]["neurons"][0]
    assert neuron["top_nt"] == "ach"
    assert "mean_by_nt" in neuron
    bad = await call(
        server, "get_neurotransmitters", {"root_ids": [sid(A)], "dataset": "fafb", "rule": "vibes"}
    )
    assert bad["status"] == "error"


@pytest.mark.anyio
async def test_compare_datasets_states_mappings(server) -> None:
    out = await call(
        server,
        "compare_datasets",
        {"facets": {"super_class": "descending"}, "datasets": ["fafb", "banc"]},
    )
    per = out["result"]["per_dataset"]
    fafb = per["flywire_fafb_public"]
    banc = per["brain_and_nerve_cord"]
    assert fafb["status"] == "ok"
    assert fafb["matched_count"] == 2
    # check that field translation and unavailability are reported
    assert any(m["kind"] == "field" and m["to"] == "class" for m in banc["mappings_applied"])
    assert banc["status"] == "unavailable"
    assert banc["matched_count"] is None
    assert out["result"]["comparable_datasets"] == ["flywire_fafb_public"]


@pytest.mark.anyio
async def test_compare_needs_two_datasets(server) -> None:
    out = await call(
        server, "compare_datasets", {"facets": {"super_class": "descending"}, "datasets": ["fafb"]}
    )
    assert out["status"] == "error"


@pytest.mark.anyio
async def test_export_annotations_counts_unannotated(server, settings) -> None:
    out = await call(
        server,
        "export_table",
        {
            "root_ids": [sid(A), sid(F)],
            "dataset": "fafb",
            "format": "csv",
            "include": "annotations",
        },
    )
    r = out["result"]
    assert r["rows"] == 2
    assert r["neurons_with_no_annotations"] == 1
    path = Path(r["path"])
    assert path.exists()
    assert path.parent == settings.export_dir
    text = path.read_text(encoding="utf-8")
    assert sid(A) in text  # verify ID formatting
    # check inline table return
    assert out["status"] == "ok"
    data = r["data"]
    assert [row["root_id"] for row in data] == [sid(A), sid(F)]  # verify type is string
    # verify missing annotations are null
    assert all(v is None for k, v in data[1].items() if k != "root_id")


@pytest.mark.anyio
async def test_export_edges(server) -> None:
    out = await call(
        server,
        "export_table",
        {
            "root_ids": [sid(A), sid(B)],
            "dataset": "fafb",
            "format": "parquet",
            "include": "edges",
            "min_synapses": 2,
        },
    )
    r = out["result"]
    assert r["rows"] == 1  # verify induced set
    assert Path(r["path"]).exists()
    # verify full inline edge list
    assert out["status"] == "ok"
    edge = r["data"][0]
    assert edge["pre_root_id"] == sid(A)
    assert edge["post_root_id"] == sid(B)


@pytest.mark.anyio
async def test_export_over_cap_previews_and_points_at_file(settings, fake_backend, mirror) -> None:
    settings.export_inline_max_rows = 1
    server = create_server(settings, backend=fake_backend, mirror=mirror)
    out = await call(
        server,
        "export_table",
        {
            "root_ids": [sid(A), sid(F)],
            "dataset": "fafb",
            "format": "csv",
            "include": "annotations",
        },
    )
    r = out["result"]
    assert r["rows"] == 2
    # verify truncation and preview
    assert "data" not in r
    assert len(r["preview"]) == 1
    assert out["status"] == "ok_truncated"
    assert out["truncated"] == {"returned": 1, "total": 2, "everything_in": r["path"]}
    # verify disk data completeness
    assert sid(A) in Path(r["path"]).read_text(encoding="utf-8")
    assert sid(F) in Path(r["path"]).read_text(encoding="utf-8")


@pytest.mark.anyio
async def test_neuroglancer_link(server, fake_backend) -> None:
    out = await call(
        server,
        "make_neuroglancer_link",
        {"root_ids": [sid(A), sid(B)], "dataset": "fafb", "annotation_points": ["1000,1000,100"]},
    )
    r = out["result"]
    assert r["url"].startswith("https://ngl.fake/")
    assert r["state_id"] == 4242
    state = fake_backend.uploaded_states[-1]
    seg = next(layer for layer in state["layers"] if layer["type"] == "segmentation")
    assert seg["segments"] == [sid(A), sid(B)]  # verify string types in state
    ann = next(layer for layer in state["layers"] if layer["type"] == "annotation")
    assert len(ann["annotations"]) == 1


@pytest.mark.anyio
async def test_export_by_facets_needs_no_root_ids(server) -> None:
    out = await call(
        server, "export_table", {"dataset": "fafb", "facets": {"super_class": "descending"}}
    )
    assert out["status"] == "ok"
    assert out["result"]["rows"] == 2
    assert out["filters_applied"]["selection"] == {
        "facets": {"super_class": "descending"},
        "regex": False,
        "matched": 2,
    }
    assert Path(out["result"]["path"]).exists()


@pytest.mark.anyio
async def test_export_requires_exactly_one_selection_mode(server) -> None:
    neither = await call(server, "export_table", {"dataset": "fafb"})
    assert neither["error"]["kind"] == "invalid_input"
    both = await call(
        server,
        "export_table",
        {"dataset": "fafb", "root_ids": [sid(A)], "facets": {"super_class": "descending"}},
    )
    assert both["error"]["kind"] == "invalid_input"


@pytest.mark.anyio
async def test_export_by_facets_reports_a_vocabulary_miss(server) -> None:
    out = await call(
        server, "export_table", {"dataset": "fafb", "facets": {"super_class": "descnding"}}
    )
    assert out["status"] == "ok_empty"
    assert any(c["value"] == "descending" for c in out["result"]["candidates"])


# tests for exported table contents


def test_column_profile_counts_nulls_and_ranges_numeric_columns() -> None:
    df = pd.DataFrame({"root_id": [1, 2], "cell_type": ["DNp01", None], "syn_count": [5, 68]})
    profile = column_profile(df)
    assert profile["cell_type"] == {"non_null": 1, "null": 1}
    assert profile["syn_count"] == {"non_null": 2, "null": 0, "min": 5, "max": 68}
    # exclude identifiers from min/max stats
    assert profile["root_id"] == {"non_null": 2, "null": 0}


def test_column_profile_is_json_safe() -> None:
    """verify JSON serialization of column profiles."""
    json.dumps(column_profile(pd.DataFrame({"n": [1, 2], "f": [1.5, 2.5]})))


@pytest.mark.anyio
async def test_export_annotations_profiles_every_column(server) -> None:
    """verify column profiling behavior."""
    out = await call(
        server,
        "export_table",
        {
            "root_ids": [sid(A), sid(F)],
            "dataset": "fafb",
            "format": "csv",
            "include": "annotations",
        },
    )
    profile = out["result"]["column_profile"]
    assert set(profile) == set(out["result"]["columns"])
    assert profile["root_id"] == {"non_null": 2, "null": 0}
    assert profile["cell_type"] == {"non_null": 1, "null": 1}  # verify unannotated element profile
    assert profile["cell_class"] == {"non_null": 0, "null": 2}  # verify empty element profile


@pytest.mark.anyio
async def test_export_edges_profiles_the_synapse_count_range(server) -> None:
    out = await call(
        server,
        "export_table",
        {
            "root_ids": [sid(A), sid(B), sid(C), sid(D), sid(E)],
            "dataset": "fafb",
            "include": "edges",
            "min_synapses": 1,
        },
    )
    profile = out["result"]["column_profile"]
    assert profile["syn_count"]["min"] == 3
    assert profile["syn_count"]["max"] == 12
    assert "min" not in profile["pre_root_id"]


@pytest.mark.anyio
async def test_export_edges_reports_a_defaulted_threshold(server) -> None:
    out = await call(
        server,
        "export_table",
        {"root_ids": [sid(A), sid(B)], "dataset": "fafb", "include": "edges"},
    )
    assert out["filters_applied"]["defaulted"] == ["min_synapses"]
    explicit = await call(
        server,
        "export_table",
        {"root_ids": [sid(A), sid(B)], "dataset": "fafb", "include": "edges", "min_synapses": 5},
    )
    assert explicit["filters_applied"]["defaulted"] == []


@pytest.mark.anyio
async def test_annotation_export_has_no_threshold_to_default(server) -> None:
    """verify threshold defaulting behavior for annotations."""
    out = await call(
        server, "export_table", {"root_ids": [sid(A)], "dataset": "fafb", "include": "annotations"}
    )
    assert out["filters_applied"]["defaulted"] == []
