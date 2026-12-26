"""Regression tests."""

from __future__ import annotations

import ast
import json
import threading
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cave_mcp.config import Settings
from cave_mcp.errors import InputError, UpstreamError
from cave_mcp.server import create_server
from cave_mcp.services.annotations_mirror import AnnotationMirror
from cave_mcp.services.connections_mirror import ConnectionsMirror
from cave_mcp.services.guards import aggregate_edges, dedupe_synapses, empty_edges
from cave_mcp.services.identifiers import classify_identifier, parse_point
from cave_mcp.services.rollup import resolve_group_by
from cave_mcp.services.traversal_core import HopFilterSpec, TraversalEngine
from cave_mcp.tools.links import _layer_source
from tests.conftest import (
    BASE,
    A,
    B,
    C,
    D,
    E,
    FakeCaveBackend,
    _connections_df,
    _mirror_df,
    call,
    sid,
)

SRC = Path(__file__).resolve().parents[1] / "src" / "cave_mcp"


# synapse frame tests


def test_dedupe_survives_array_valued_position_columns() -> None:
    """verify deduplication keys."""
    df = pd.DataFrame(
        {
            "id": [1, 2, 2],
            "pre_pt_root_id": [10, 11, 11],
            "post_pt_root_id": [20, 21, 21],
            "ctr_pt_position": [np.array([1, 2, 3]), np.array([4, 5, 6]), np.array([4, 5, 6])],
        }
    )
    with pytest.raises(TypeError):
        df.drop_duplicates()  # test array handling
    assert len(dedupe_synapses(df)) == 2


def test_dedupe_without_an_id_column_is_a_no_op() -> None:
    df = pd.DataFrame({"pre_pt_root_id": [1, 1], "post_pt_root_id": [2, 2]})
    assert len(dedupe_synapses(df)) == 2


@pytest.mark.anyio
async def test_traversal_in_both_directions_runs(server) -> None:
    """verify bidirectional traversal handling."""
    out = await call(
        server,
        "traverse_connectivity",
        {
            "seed_ids": [sid(B)],
            "dataset": "fafb",
            "depth": 1,
            "direction": "both",
            "min_synapses": 1,
        },
    )
    assert out["status"] in ("ok", "ok_truncated"), out
    hop = out["result"]["hops"][0]
    assert set(hop["new_neurons"]) == {sid(A), sid(D)}  # verify connections


@pytest.mark.anyio
async def test_seed_to_seed_edge_counted_once_in_a_both_traversal(server) -> None:
    """verify edge weight is not doubled."""
    out = await call(
        server,
        "traverse_connectivity",
        {
            "seed_ids": [sid(A), sid(B)],
            "dataset": "fafb",
            "depth": 1,
            "direction": "both",
            "min_synapses": 1,
        },
    )
    weights = {(e["pre"], e["post"]): e["syn_count"] for e in out["result"]["hops"][0]["top_edges"]}
    assert weights[(sid(A), sid(B))] == 12


@pytest.mark.anyio
async def test_subgraph_expansion_in_both_directions_runs(server) -> None:
    out = await call(
        server,
        "get_subgraph",
        {
            "root_ids": [sid(B)],
            "dataset": "fafb",
            "depth": 1,
            "direction": "both",
            "min_synapses": 1,
        },
    )
    assert out["status"] == "ok", out
    assert set(out["result"]["nodes"]) == {sid(A), sid(B), sid(D)}


# empty frame tests


def test_aggregating_a_bare_empty_frame_is_zero_edges_not_a_crash() -> None:
    """verify aggregation of empty frames."""
    agg = aggregate_edges(pd.DataFrame(), Settings(), min_synapses=5)
    assert agg.edges.empty
    assert list(agg.edges.columns) == list(empty_edges().columns)
    assert agg.excluded["edges_below_min_synapses"] == 0


def test_rows_without_id_columns_are_an_upstream_error_not_silent_zero() -> None:
    """verify errors on rows missing id columns."""
    with pytest.raises(UpstreamError):
        aggregate_edges(pd.DataFrame({"something_else": [1, 2]}), Settings(), min_synapses=5)


# filter robustness tests


@pytest.mark.anyio
async def test_nt_filter_for_an_unpredicted_transmitter_says_so(settings) -> None:
    """verify response for unpredicted neurotransmitters."""
    backend = FakeCaveBackend()
    backend.syn = backend.syn.drop(columns=["oct"])
    mirror = AnnotationMirror(settings, loader=_mirror_df, version_info={"source": "test-fixture"})
    narrowed = create_server(settings, backend=backend, mirror=mirror)
    out = await call(
        narrowed,
        "get_partners",
        {
            "root_ids": [sid(A)],
            "dataset": "fafb",
            "direction": "outgoing",
            "min_synapses": 1,
            "nt": "oct",
        },
    )
    assert out["status"] == "error"
    assert out["error"]["kind"] == "invalid_input"
    assert "octopamine" in out["error"]["message"] or "oct" in out["error"]["message"]


@pytest.mark.anyio
async def test_invalid_regex_is_an_input_error_not_a_server_bug(server) -> None:
    out = await call(server, "find_neurons", {"dataset": "fafb", "type": "DNp0[", "regex": True})
    assert out["status"] == "error"
    assert out["error"]["kind"] == "invalid_input"
    assert out["error"]["suggestions"]


# point tests


def test_negative_coordinates_are_points_not_names() -> None:
    """verify classification of negative coordinates."""
    kind, parsed = classify_identifier("1000,-2000,-30")
    assert kind == "point"
    assert parsed == [1000.0, -2000.0, -30.0]
    assert parse_point("-1.5, 2, 3.25") == [-1.5, 2.0, 3.25]


def test_malformed_points_are_rejected_the_same_way_everywhere() -> None:
    from cave_mcp.errors import InputError

    for bad in ("1,2", "1,2,3,4", "a,b,c", "1.2.3,4,5", ""):
        with pytest.raises(InputError):
            parse_point(bad)


# link generation tests


def test_layer_source_does_not_double_prefix_the_scheme() -> None:
    """verify layer source prefixing."""
    assert _layer_source("graphene://https://cave/seg", "graphene") == "graphene://https://cave/seg"
    assert _layer_source("https://cave/img", "precomputed") == "precomputed://https://cave/img"
    assert _layer_source(None, "graphene") == ""


@pytest.mark.anyio
async def test_neuroglancer_state_has_a_single_scheme(server, fake_backend) -> None:
    await call(server, "make_neuroglancer_link", {"root_ids": [sid(A)], "dataset": "fafb"})
    state = fake_backend.uploaded_states[-1]
    seg = next(x for x in state["layers"] if x["type"] == "segmentation")
    assert seg["source"] == "graphene://https://fake/segmentation"
    assert "graphene://graphene://" not in seg["source"]


# dataset comparison tests


@pytest.mark.anyio
async def test_an_unbacked_field_is_unavailable_not_a_zero_count(server) -> None:
    """verify handling of unbacked fields."""
    out = await call(
        server, "compare_datasets", {"facets": {"nerve": "CV"}, "datasets": ["fafb", "banc"]}
    )
    fafb = out["result"]["per_dataset"]["flywire_fafb_public"]
    assert fafb["status"] == "ok"  # verify empty match handling
    assert fafb["matched_count"] == 0

    out = await call(
        server, "compare_datasets", {"facets": {"cell_type": "DNp01"}, "datasets": ["fafb", "banc"]}
    )
    assert out["result"]["per_dataset"]["flywire_fafb_public"]["matched_count"] == 1


def test_unbacked_fields_report_none_rather_than_zero(mirror) -> None:
    from cave_mcp.config import DatasetConfig
    from cave_mcp.tools.datasets import _count_matches

    class FakeApp:
        def __init__(self, annotation_mirror: AnnotationMirror) -> None:
            self._mirror = annotation_mirror

        # ensure mirror resolution per dataset
        def require_mirror(self, key: str, cfg: DatasetConfig) -> AnnotationMirror:
            return self._mirror

    cfg = DatasetConfig(datastack="flywire_fafb_public", annotation_source="mirror")
    count, unbacked, _ = _count_matches(
        FakeApp(mirror), "flywire_fafb_public", cfg, {"no_such_column": "x"}
    )
    assert count is None
    assert unbacked == ["no_such_column"]


# resolve_ids tests


@pytest.mark.anyio
async def test_a_short_chunked_graph_answer_does_not_lose_the_batch(tmp_path) -> None:
    """verify chunked graph error handling."""

    class ShortBackend(FakeCaveBackend):
        def is_latest_roots(self, datastack, root_ids):
            return [True]  # simulate short answer

    settings = Settings(cache_dir=tmp_path / "c", export_dir=tmp_path / "e")
    mirror = AnnotationMirror(settings, loader=_mirror_df, version_info={"source": "test-fixture"})
    server = create_server(settings, backend=ShortBackend(), mirror=mirror)
    out = await call(server, "resolve_ids", {"dataset": "fafb", "ids": [sid(A), sid(B), sid(C)]})
    assert out["status"] == "ok", out
    rows = out["result"]["ids"]
    assert [r["id"] for r in rows] == [sid(A), sid(B), sid(C)]
    assert [r["is_latest"] for r in rows] == [True, None, None]
    assert any("only part of the batch" in n for n in out["notes"])


# mirror loading tests


@pytest.mark.anyio
async def test_group_by_resolution_happens_off_the_event_loop(tmp_path) -> None:
    """verify mirror loads off the event loop."""
    loading_threads: list[str] = []

    def recording_loader() -> pd.DataFrame:
        loading_threads.append(threading.current_thread().name)
        return _mirror_df()

    settings = Settings(cache_dir=tmp_path / "c", export_dir=tmp_path / "e")
    mirror = AnnotationMirror(
        settings, loader=recording_loader, version_info={"source": "test-fixture"}
    )
    server = create_server(settings, backend=FakeCaveBackend(), mirror=mirror)

    main = threading.current_thread().name
    out = await call(
        server,
        "get_partners",
        {
            "root_ids": [sid(A)],
            "dataset": "fafb",
            "direction": "outgoing",
            "min_synapses": 1,
            "group_by": "cell_type",
        },
    )
    assert out["status"] == "ok", out
    assert loading_threads, "the mirror was never loaded"
    assert main not in loading_threads, f"mirror loaded on the event-loop thread {main!r}"


# cache tests


def test_value_index_is_memoized_per_column(settings) -> None:
    calls: list[int] = []

    def counting_loader() -> pd.DataFrame:
        calls.append(1)
        return _mirror_df()

    mirror = AnnotationMirror(
        settings, loader=counting_loader, version_info={"source": "test-fixture"}
    )
    first = mirror.value_index("cell_type")
    assert mirror.value_index("cell_type") is first
    assert first["dnp01"] == ("DNp01", 1)
    assert len(calls) == 1


def test_field_map_callers_cannot_corrupt_the_cached_copy() -> None:
    """verify field map cache integrity."""
    from cave_mcp.services.crosswalk import load_field_map

    first = load_field_map()
    first["_families"] = {"injected": "value"}
    first["fields"]["super_class"]["flywire"] = "clobbered"
    second = load_field_map()
    assert "_families" not in second
    assert second["fields"]["super_class"]["flywire"] == "super_class"


# layering tests


def _imported_modules(path: Path) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
        elif isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
    return modules


def test_no_tool_module_imports_another_tool_module() -> None:
    """verify tool module dependencies."""
    offenders = [
        f"{path.name} imports {module}"
        for path in sorted(SRC.glob("tools/*.py"))
        if path.name != "__init__.py"
        for module in _imported_modules(path)
        if module.startswith("cave_mcp.tools.")
    ]
    assert not offenders, offenders


def test_services_never_import_mcp() -> None:
    """verify transport blindness in core services."""
    offenders = [
        f"{path.name} imports {module}"
        for path in sorted(SRC.glob("services/*.py"))
        for module in _imported_modules(path)
        if module == "mcp" or module.startswith("mcp.")
    ]
    assert not offenders, offenders


def test_only_the_backend_imports_caveclient() -> None:
    """verify backend is the sole caveclient importer."""
    importers = sorted(
        path.relative_to(SRC).as_posix()
        for path in SRC.rglob("*.py")
        if any(m == "caveclient" or m.startswith("caveclient.") for m in _imported_modules(path))
    )
    assert importers == ["services/backend.py"], importers


# missing prediction tests


def _backend_with_an_unpredicted_synapse() -> FakeCaveBackend:
    backend = FakeCaveBackend()
    syn = backend.syn.copy()
    unpredicted = syn[(syn["pre_pt_root_id"] == A) & (syn["post_pt_root_id"] == B)].index[:1]
    for column in ("gaba", "ach", "glut", "oct", "ser", "da"):
        syn.loc[unpredicted, column] = pd.NA
    backend.syn = syn
    return backend


def _server_with_an_unpredicted_synapse(settings) -> object:
    mirror = AnnotationMirror(settings, loader=_mirror_df, version_info={"source": "test-fixture"})
    return create_server(settings, backend=_backend_with_an_unpredicted_synapse(), mirror=mirror)


@pytest.mark.anyio
async def test_nt_filter_counts_unpredicted_synapses_separately(settings) -> None:
    """verify separate counting of unpredicted synapses."""
    server = _server_with_an_unpredicted_synapse(settings)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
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
    assert out["status"] == "ok", out
    assert out["excluded"]["synapses_without_nt_prediction"] == 1
    # verify remaining synapses
    partners = {p["partner"]: p["syn_count"] for p in out["result"]["partners"]}
    assert partners[sid(B)] == 11


@pytest.mark.anyio
async def test_nt_aggregation_ignores_unpredicted_synapses(settings) -> None:
    server = _server_with_an_unpredicted_synapse(settings)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        out = await call(server, "get_neurotransmitters", {"root_ids": [sid(A)], "dataset": "fafb"})
    neuron = out["result"]["neurons"][0]
    assert neuron["top_nt"] == "ach"
    assert neuron["synapses_without_nt_prediction"] == 1
    # verify correct denominator
    assert neuron["majority_fraction"] == 1.0
    assert neuron["n_synapses_used"] == 14


@pytest.mark.anyio
async def test_a_neuron_with_no_predictions_is_distinguished_from_a_silent_one(
    settings,
) -> None:
    """verify states of neurons with no predictions."""
    backend = FakeCaveBackend()
    syn = backend.syn.copy()
    for column in ("gaba", "ach", "glut", "oct", "ser", "da"):
        syn.loc[syn["pre_pt_root_id"] == A, column] = pd.NA
    backend.syn = syn
    mirror = AnnotationMirror(settings, loader=_mirror_df, version_info={"source": "test-fixture"})
    server = create_server(settings, backend=backend, mirror=mirror)

    # A has synapses but no predictions; D is cholinergic-free but predicted;
    # E has no output synapses at all.
    out = await call(
        server, "get_neurotransmitters", {"root_ids": [sid(A), sid(D), sid(E)], "dataset": "fafb"}
    )
    assert out["status"] == "ok", out
    rows = {r["root_id"]: r for r in out["result"]["neurons"]}

    unpredicted = rows[sid(A)]
    assert unpredicted["top_nt"] is None
    assert "none carries a neurotransmitter prediction" in unpredicted["note"]
    assert unpredicted["synapses_without_nt_prediction"] > 0

    silent = rows[sid(E)]
    assert silent["top_nt"] is None
    assert silent["note"] == "no output synapses above threshold"
    assert "synapses_without_nt_prediction" not in silent

    assert rows[sid(D)]["top_nt"] == "glut"  # check neighbor status


@pytest.mark.anyio
async def test_avg_confidence_rule_emits_no_nan(settings) -> None:
    """verify valid JSON emission."""
    server = _server_with_an_unpredicted_synapse(settings)
    out = await call(
        server,
        "get_neurotransmitters",
        {"root_ids": [sid(A)], "dataset": "fafb", "rule": "avg_confidence"},
    )
    means = out["result"]["neurons"][0]["mean_by_nt"]
    assert means and all(v == v for v in means.values())  # check for NaN


# empty selection tests


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("tool", "extra"),
    [
        ("find_neurons", {"type": "DNp01", "side": "right"}),
        ("get_partners", {"facets": {"type": "DNp01", "side": "right"}}),
        ("export_table", {"facets": {"type": "DNp01", "side": "right"}}),
    ],
)
async def test_an_empty_facet_conjunction_is_never_a_bare_empty_set(
    server, tool: str, extra: dict
) -> None:
    """verify empty facet conjunctions."""
    out = await call(server, tool, {"dataset": "fafb", **extra})
    assert out["status"] == "ok_empty", out
    assert "no neuron carries all of" in out["message"]
    assert out["suggestions"]
    assert out["query_echo"]
    # note per-facet counts
    assert out["result"]["matched_facets_before_intersection"]
    assert "root_ids" not in out["result"]
    assert "path" not in out["result"]


@pytest.mark.anyio
async def test_a_vocabulary_miss_still_gets_near_misses_not_conjunction_advice(
    server,
) -> None:
    """verify vocabulary miss handling."""
    out = await call(server, "find_neurons", {"dataset": "fafb", "super_class": "descnding"})
    assert out["status"] == "ok_empty"
    assert any(c["value"] == "descending" for c in out["result"]["candidates"])
    assert "matched no neuron" in out["message"]


def test_an_empty_id_list_never_becomes_an_unfiltered_synapse_query() -> None:
    """verify empty ID list is handled correctly."""
    settings = Settings()
    backend = FakeCaveBackend()
    seen: list[dict] = []
    real = backend.synapse_query

    def recording(datastack, synapse_table, **kwargs):
        seen.append(kwargs)
        return real(datastack, synapse_table, **kwargs)

    backend.synapse_query = recording  # ignore typing
    engine = TraversalEngine(settings=settings, backend=backend)
    cfg = settings.datasets["flywire_fafb_public"]

    assert engine.induced_edges(cfg, 783, [], min_synapses=5).edges.empty
    assert engine.edges_for(cfg, 783, [], "both", 5).edges.empty
    assert not seen, f"an empty id list reached the backend: {seen}"

    # test proper ID lists
    engine.edges_for(cfg, 783, [A], "outgoing", 1)
    assert seen


def test_a_chunk_that_comes_back_empty_cannot_rewrite_the_reported_filters() -> None:
    """verify chunk filter reports."""
    settings = Settings()
    applied = aggregate_edges(FakeCaveBackend().syn, settings, min_synapses=5)
    empty = aggregate_edges(pd.DataFrame(), settings, min_synapses=5)
    assert (
        applied.filters_applied["cleft_score_threshold"]
        == empty.filters_applied["cleft_score_threshold"]
        == settings.cleft_score_threshold
    )

    # verify table schema edge case
    rows_without_column = pd.DataFrame({"id": [1], "pre_pt_root_id": [A], "post_pt_root_id": [B]})
    assert (
        aggregate_edges(rows_without_column, settings, min_synapses=1).filters_applied[
            "cleft_score_threshold"
        ]
        is None
    )


# validation tests


@pytest.mark.anyio
async def test_subgraph_validates_direction_even_when_it_is_unused(server) -> None:
    """verify eager parameter validation."""
    out = await call(
        server,
        "get_subgraph",
        {"dataset": "fafb", "root_ids": [sid(A), sid(B)], "direction": "sideways"},
    )
    assert out["status"] == "error"
    assert out["error"]["kind"] == "invalid_input"


@pytest.mark.anyio
async def test_subgraph_rejects_a_negative_depth(server) -> None:
    """verify negative depth is rejected."""
    out = await call(server, "get_subgraph", {"dataset": "fafb", "root_ids": [sid(A)], "depth": -3})
    assert out["status"] == "error"
    assert out["error"]["kind"] == "invalid_input"


@pytest.mark.anyio
async def test_direction_synonyms_are_reported_normalized(server) -> None:
    """verify direction synonym normalization."""
    out = await call(
        server,
        "traverse_connectivity",
        {
            "seed_ids": [sid(A)],
            "dataset": "fafb",
            "depth": 1,
            "direction": "downstream",
            "min_synapses": 1,
        },
    )
    assert out["filters_applied"]["direction"] == "outgoing"


@pytest.mark.anyio
async def test_overlapping_source_and_target_populations_are_named(server) -> None:
    """verify overlapping population reporting."""
    out = await call(
        server, "find_paths", {"dataset": "fafb", "source_ids": [sid(A)], "target_ids": [sid(A)]}
    )
    overlap = out["result"]["source_target_overlap"]
    assert overlap["n_neurons"] == 1
    assert sid(A) in overlap["neurons"]

    disjoint = await call(
        server,
        "find_paths",
        {"dataset": "fafb", "source_ids": [sid(A)], "target_ids": [sid(D)], "min_synapses": 1},
    )
    assert disjoint["result"]["source_target_overlap"] is None


def test_group_by_error_lists_the_aliases_it_actually_accepts(mirror) -> None:
    """verify complete group-by alias listing."""
    assert resolve_group_by(mirror, "morphology_group") == "supertype"
    with pytest.raises(InputError) as excinfo:
        resolve_group_by(mirror, "nonsense")
    assert any("morphology_group" in s for s in excinfo.value.suggestions)


# limit parameter tests


@pytest.mark.anyio
async def test_a_small_limit_never_reports_a_real_match_as_no_match(server) -> None:
    """verify small limits do not report no match."""
    out = await call(server, "resolve_entity", {"dataset": "fafb", "term": "DNp01", "limit": 0})
    assert out["status"] != "ok_empty"
    assert out["result"]["total_candidates"] > 0
    assert out["result"]["candidates"], "the clamped limit must still return a row"
    assert out["result"]["candidates"][0]["match_kind"] == "exact"


@pytest.mark.anyio
async def test_candidates_past_the_limit_are_a_status_not_a_silent_drop(server) -> None:
    """verify full candidate count reporting."""
    full = await call(server, "resolve_entity", {"dataset": "fafb", "term": "DN"})
    total = full["result"]["total_candidates"]
    assert total > 1

    clipped = await call(server, "resolve_entity", {"dataset": "fafb", "term": "DN", "limit": 1})
    assert clipped["status"] == "ok_truncated"
    assert clipped["truncated"]["total"] == total
    assert clipped["truncated"]["returned"] == 1
    assert clipped["truncated"]["next_call"]["arguments"]["limit"] == total


@pytest.mark.anyio
async def test_a_genuine_vocabulary_miss_is_still_empty_not_truncated(server) -> None:
    """verify genuine vocabulary miss stays empty."""
    out = await call(server, "resolve_entity", {"dataset": "fafb", "term": "zzzznotathing"})
    assert out["status"] == "ok_empty"
    assert out["suggestions"]


# dataset comparison edge cases


@pytest.mark.anyio
async def test_comparing_a_dataset_with_itself_is_refused(server) -> None:
    """verify rejection of self-comparisons."""
    out = await call(
        server,
        "compare_datasets",
        {"facets": {"super_class": "descending"}, "datasets": ["fafb", "flywire_fafb_public"]},
    )
    assert out["status"] == "error"
    assert out["error"]["kind"] == "invalid_input"
    assert "flywire_fafb_public" in out["error"]["details"]["duplicate_datasets"]

    ok = await call(
        server,
        "compare_datasets",
        {"facets": {"super_class": "descending"}, "datasets": ["fafb", "banc"]},
    )
    assert ok["status"] == "ok"
    assert len(ok["result"]["per_dataset"]) == 2


# upstream unavailable tests


@pytest.mark.anyio
async def test_unavailable_timestamps_are_reported_not_silently_nulled(settings, mirror) -> None:
    """verify unavailable timestamps are reported."""

    class NoTimestamps(FakeCaveBackend):
        def get_root_timestamps(self, datastack, root_ids):
            raise UpstreamError("chunked graph unreachable")

    server = create_server(settings, backend=NoTimestamps(), mirror=mirror)
    out = await call(server, "resolve_ids", {"dataset": "fafb", "ids": [sid(A)]})
    assert out["result"]["ids"][0]["created_at"] is None
    assert any("timestamp" in n.lower() for n in out["notes"])


# export readability tests


@pytest.mark.anyio
async def test_an_empty_traversal_export_is_still_a_readable_file(server) -> None:
    """verify empty export files are readable."""
    out = await call(
        server,
        "traverse_connectivity",
        {
            "dataset": "fafb",
            "seed_ids": [sid(E)],
            "depth": 1,
            "direction": "outgoing",
            "export": True,
        },
    )
    export = out["result"]["export"]
    assert export["rows"] == 0
    assert export["columns"] == ["hop", "root_id", "unidentified"]

    back = pd.read_csv(export["path"])  # check for regression
    assert list(back.columns) == ["hop", "root_id", "unidentified"]
    assert back.empty
    assert any("no new neurons" in n for n in out["notes"])


@pytest.mark.anyio
async def test_a_populated_traversal_export_keeps_its_rows(server) -> None:
    """verify row retention in exports."""
    out = await call(
        server,
        "traverse_connectivity",
        {
            "dataset": "fafb",
            "seed_ids": [sid(A)],
            "depth": 2,
            "direction": "outgoing",
            "min_synapses": 1,
            "export": True,
        },
    )
    back = pd.read_csv(out["result"]["export"]["path"], dtype={"root_id": str})
    assert list(back.columns) == ["hop", "root_id", "unidentified"]
    assert len(back) == out["result"]["export"]["rows"] > 0
    assert sid(B) in set(back["root_id"])


# counting rules tests


@pytest.mark.anyio
async def test_partner_exports_keep_the_cost_block(server) -> None:
    """verify cost block is preserved in exports."""
    for extra in ({}, {"group_by": "type"}):
        out = await call(
            server,
            "get_partners",
            {
                "dataset": "fafb",
                "root_ids": [sid(A)],
                "direction": "both",
                "min_synapses": 1,
                "export": True,
                **extra,
            },
        )
        assert "cost" in out["result"], extra
        assert "per pass" in out["result"]["cost"]["note"]


@pytest.mark.anyio
async def test_grouped_truncation_reports_every_direction_total(server) -> None:
    """verify direction totals in grouped truncations."""
    out = await call(
        server,
        "get_partners",
        {
            "dataset": "fafb",
            "root_ids": [sid(A)],
            "direction": "both",
            "min_synapses": 1,
            "group_by": "type",
            "limit": 1,
        },
    )
    assert out["status"] == "ok_truncated"
    truncated = out["truncated"]
    assert set(truncated["total"]) == set(truncated["returned"])
    for direction, total in truncated["total"].items():
        assert total == out["result"]["totals"][direction]["groups"]
    assert truncated["over_limit"] == sorted(d for d, n in truncated["total"].items() if n > 1)


# zero-hit schema tests


class BareEmptyBackend(FakeCaveBackend):
    """verify empty backend simulator behavior."""

    def synapse_query(self, *args, **kwargs):
        df = super().synapse_query(*args, **kwargs)
        return pd.DataFrame() if df.empty else df


@pytest.mark.anyio
async def test_nt_call_on_a_neuron_with_no_outputs_is_empty_not_a_schema_error(
    settings, mirror
) -> None:
    """verify missing predictions check handles zero hits."""
    server = create_server(settings, backend=BareEmptyBackend(), mirror=mirror)
    out = await call(server, "get_neurotransmitters", {"dataset": "fafb", "root_ids": [sid(E)]})
    assert out["status"] == "ok_empty", out
    assert "output synapses" in out["message"]

    # ensure table format check still works
    from cave_mcp.services.nt_vocab import NT_COLUMNS

    backend = FakeCaveBackend()
    backend.syn = backend.syn.drop(columns=list(NT_COLUMNS))
    server = create_server(settings, backend=backend, mirror=mirror)
    out = await call(server, "get_neurotransmitters", {"dataset": "fafb", "root_ids": [sid(A)]})
    assert out["status"] == "error"
    assert out["error"]["kind"] == "invalid_input"


@pytest.mark.anyio
async def test_partner_row_filters_survive_a_bare_empty_chunk(settings, mirror) -> None:
    """A seed with no synapses in the queried direction returns a bare frame,
    and the neuropil/nt filters read the missing column as "this table cannot
    be filtered on that" - failing the whole gather with a false diagnosis."""
    server = create_server(settings, backend=BareEmptyBackend(), mirror=mirror)
    for extra in ({"neuropil": "GNG"}, {"nt": "ach"}):
        out = await call(
            server,
            "get_partners",
            {"dataset": "fafb", "root_ids": [sid(E)], "direction": "outgoing", **extra},
        )
        assert out["status"] == "ok_empty", (extra, out)

    # Rows WITHOUT the column are still the schema fact they always were.
    backend = FakeCaveBackend()
    backend.syn = backend.syn.drop(columns=["neuropil"])
    server = create_server(settings, backend=backend, mirror=mirror)
    out = await call(
        server,
        "get_partners",
        {"dataset": "fafb", "root_ids": [sid(A)], "direction": "outgoing", "neuropil": "GNG"},
    )
    assert out["status"] == "error"
    assert out["error"]["kind"] == "invalid_input"


# --- a seed list is a population, not a multiset ------------------------------


@pytest.mark.anyio
async def test_duplicate_seed_ids_do_not_deflate_per_seed_means(server) -> None:
    """get_partners divided every per-seed mean by len(root_ids), so the same
    neuron pasted twice halved mean_syn_per_seed_cell - a denominator error
    invisible in the response, which reported the doubled seed count as fact."""
    out = await call(
        server,
        "get_partners",
        {
            "dataset": "fafb",
            "root_ids": [sid(A), sid(A)],
            "direction": "outgoing",
            "group_by": "cell_type",
            "min_synapses": 1,
        },
    )
    assert out["result"]["seed"]["n_neurons"] == 1
    groups = {g["group"]: g for g in out["result"]["groups"]["outgoing"]}
    assert groups["DNp02"]["mean_syn_per_seed_cell"] == 12.0


@pytest.mark.anyio
async def test_duplicate_traversal_seeds_are_one_seed(server) -> None:
    """A repeated seed inflated frontier_in_size and deflated
    total_neurons_reached (len(visited) - len(seeds) counted the repetition)."""
    out = await call(
        server,
        "traverse_connectivity",
        {
            "dataset": "fafb",
            "seed_ids": [sid(A), sid(A)],
            "depth": 1,
            "direction": "outgoing",
            "min_synapses": 1,
        },
    )
    assert out["result"]["hops"][0]["frontier_in_size"] == 1
    assert out["result"]["total_neurons_reached"] == 2  # B and C


# --- version metadata without version numbers --------------------------------


def test_version_rows_without_numbers_are_an_upstream_error(settings) -> None:
    """max() over an empty dict raised a bare ValueError, which tool_guard
    reported as an unexpected server-side bug rather than the upstream fault
    it is."""
    from cave_mcp.services.versions import VersionService

    class NoNumbers(FakeCaveBackend):
        def get_versions_metadata(self, datastack):
            return [{"time_stamp": "2023-09-30T05:10:01"}]

    service = VersionService(settings=settings, backend=NoNumbers())
    key = "flywire_fafb_public"
    with pytest.raises(UpstreamError):
        service.resolve(key, settings.datasets[key])


# --- review findings: envelope, dedupe and filter-block regressions -----------


@pytest.mark.anyio
async def test_export_table_reports_exclusions_in_the_envelope_slot(server) -> None:
    """The edge export must place exclusion counters in the `excluded` envelope
    slot, so an agent following the reproducibility prompt ("quote every filter
    and the excluded counts") can find them."""
    out = await call(
        server,
        "export_table",
        {"dataset": "flywire_fafb_public", "root_ids": [sid(A)], "include": "edges"},
    )
    assert "excluded" in out, out
    assert out["excluded"]["synapses_autapse"] == 2
    # The counters live in the envelope, NOT loose among the file's metadata.
    # Asserted as "no exclusion counter reached result" rather than as a frozen
    # key set: result describes the table, and what it says ABOUT the table
    # grows (column_profile), while what FILTERING removed must not migrate here.
    assert "excluded" not in out["result"]
    assert not {k for k in out["result"] if k.startswith(("synapses_", "edges_"))}


@pytest.mark.anyio
async def test_annotation_export_keeps_its_coverage_figure_in_result(server) -> None:
    """`neurons_with_no_annotations` describes the POPULATION, not what
    filtering removed, so it stays in `result` while `excluded` stays absent."""
    out = await call(
        server,
        "export_table",
        {"dataset": "flywire_fafb_public", "root_ids": [sid(A)], "include": "annotations"},
    )
    assert "neurons_with_no_annotations" in out["result"]
    assert "excluded" not in out


def test_a_hop_filter_does_not_duplicate_a_doubly_annotated_root() -> None:
    """The mirror is a table of ROWS. A root carrying two annotation records
    matched twice, so it entered the next frontier twice while n_removed -
    len(partners) - len(kept) - absorbed the duplicate and under-reported the
    drop. Here 200 is actually filtered out, so removed must be 1, not 0."""
    df = pd.DataFrame(
        {"root_id": [100, 100, 200], "super_class": ["descending", "descending", "ascending"]}
    )
    mirror = AnnotationMirror(Settings(), loader=lambda: df)
    engine = TraversalEngine(settings=Settings(), backend=FakeCaveBackend(), mirror=mirror)
    kept, removed = engine._apply_annotation_filter(
        [100, 200], HopFilterSpec(field="super_class", value="descending")
    )
    assert kept == [100]
    assert removed == 1


def test_a_gather_with_no_chunks_still_reports_its_filters() -> None:
    """A gather with no chunks must still report its filters_applied (e.g.
    min_synapses), matching the contract ConnectionsMirror.partner_passes
    always populates."""
    engine = TraversalEngine(settings=Settings(), backend=FakeCaveBackend())
    cfg = Settings().datasets["flywire_fafb_public"]
    passes = engine.partner_edges(cfg, 783, [], "both", min_synapses=7)
    assert passes.filters_applied["min_synapses"] == 7


@pytest.mark.anyio
async def test_get_neurotransmitters_deduplicates_its_identifiers(server) -> None:
    """The only ID-taking tool that did not dedupe: a repeated ID produced a
    duplicate row and spent budget against max_identifiers for nothing."""
    out = await call(
        server,
        "get_neurotransmitters",
        {"dataset": "flywire_fafb_public", "root_ids": [sid(A), sid(A)]},
    )
    assert len(out["result"]["neurons"]) == 1


def test_normalize_does_not_mutate_the_frame_it_is_given() -> None:
    """With the root column already named `root_id` no rename intervened, and
    the dtype coercion wrote straight into the caller's DataFrame."""
    from cave_mcp.services.annotations_mirror import _normalize

    caller = pd.DataFrame({"root_id": ["100", "200"], "cell_type": ["a", "b"]})
    _normalize(caller)
    assert caller["root_id"].dtype == object


@pytest.mark.anyio
async def test_a_link_without_a_segmentation_source_is_refused(tmp_path) -> None:
    """An empty source uploads happily and renders an empty viewer - the same
    silent failure _layer_source guards for the doubled-scheme case."""

    class NoSegmentation(FakeCaveBackend):
        def get_datastack_info(self, datastack):
            return {"aligned_volume": {"image_source": "precomputed://img"}}

    settings = Settings(cache_dir=tmp_path / "c", export_dir=tmp_path / "e")
    server = create_server(
        settings, backend=NoSegmentation(), mirror=AnnotationMirror(settings, loader=_mirror_df)
    )
    out = await call(
        server, "make_neuroglancer_link", {"dataset": "flywire_fafb_public", "root_ids": [sid(A)]}
    )
    assert out["status"] == "error"
    assert "segmentation source" in out["error"]["message"]


# --- a corrupt annotation cache is re-downloaded, never crashed on ----------


def test_corrupt_annotation_cache_falls_back_to_a_refetch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A half-written or hand-edited cache pair must not crash the server.

    ConnectionsMirror._peek_meta already treated a corrupt meta file as "not
    usable"; the annotation mirror parsed its own meta with a bare json.loads
    and read the parquet unguarded, so the identical failure surfaced as an
    unstructured JSONDecodeError/ArrowInvalid. This mirror can do better than
    refuse - the file is fetchable unattended, so an unreadable cache is
    re-downloaded.
    """
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "flywire_annotations.parquet").write_bytes(b"not a parquet file")
    (cache / "flywire_annotations.meta.json").write_text("{truncated", encoding="utf-8")

    settings = Settings(cache_dir=cache)
    mirror = AnnotationMirror(settings)
    downloaded: list[str] = []

    class _Response:
        content = b"root_id\tcell_type\n720575940600000001\tDNp01\n"

        def raise_for_status(self) -> None:
            return None

    def fake_get(url: str, timeout: int = 0) -> _Response:
        downloaded.append(url)
        return _Response()

    monkeypatch.setattr("requests.get", fake_get)

    assert len(mirror.df) == 1
    assert downloaded == [settings.mirror_url]
    # The re-download replaces both halves, so the next load is a clean cache hit.
    assert (
        json.loads((cache / "flywire_annotations.meta.json").read_text(encoding="utf-8"))["rows"]
        == 1
    )


def test_intact_annotation_cache_is_not_refetched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    pd.DataFrame({"root_id": [720575940600000001], "cell_type": ["DNp01"]}).to_parquet(
        cache / "flywire_annotations.parquet"
    )
    (cache / "flywire_annotations.meta.json").write_text(
        json.dumps({"source": "test", "rows": 1}), encoding="utf-8"
    )

    def explode(url: str, timeout: int = 0) -> None:
        raise AssertionError("an intact cache must not trigger a download")

    monkeypatch.setattr("requests.get", explode)

    mirror = AnnotationMirror(Settings(cache_dir=cache))
    assert len(mirror.df) == 1
    assert mirror.version()["source"] == "test"


# answers that used to look complete or correct when they weren't


@pytest.mark.anyio
async def test_a_path_search_over_budget_is_refused_not_reported_as_no_path(
    tmp_path, fake_backend, mirror
) -> None:
    settings = Settings(
        cache_dir=tmp_path / "cache", export_dir=tmp_path / "exports", max_frontier=2
    )
    server = create_server(settings, backend=fake_backend, mirror=mirror)
    others = [sid(BASE + 500 + i) for i in range(6)]
    out = await call(
        server,
        "find_paths",
        {
            "dataset": "fafb",
            "source_ids": [sid(A), *others[:3]],
            "target_ids": [sid(B), *others[3:]],
        },
    )
    assert out["status"] == "error"  # A -> B exists, but the search never got to look
    assert out["error"]["kind"] == "refused"
    assert "does NOT mean there is no path" in out["error"]["message"]
    assert out["error"]["details"]["stopped"]["reason"] == "frontier_over_budget"


@pytest.mark.anyio
async def test_find_paths_says_when_more_paths_exist(settings, mirror) -> None:
    backend = FakeCaveBackend()
    edges = [e for i in range(4) for e in ((A, BASE + 200 + i), (BASE + 200 + i, B))]
    backend.syn = pd.DataFrame(
        [
            {"id": n, "pre_pt_root_id": pre, "post_pt_root_id": post, "cleft_score": 100}
            for n, (pre, post) in enumerate(e for e in edges for _ in range(6))
        ]
    )
    server = create_server(settings, backend=backend, mirror=mirror)
    query = {"dataset": "fafb", "source_ids": [sid(A)], "target_ids": [sid(B)]}
    short = await call(server, "find_paths", {**query, "max_paths": 2})
    assert len(short["result"]["paths"]) == 2
    assert any("more paths exist" in note for note in short["notes"])
    full = await call(server, "find_paths", {**query, "max_paths": 4})
    assert len(full["result"]["paths"]) == 4
    assert not full.get("notes")


@pytest.mark.anyio
async def test_supervoxel_ids_cross_the_wire_as_strings(settings, fake_backend) -> None:
    supervoxel = 78112261444987077  # float64 would change the last digit

    def frame() -> pd.DataFrame:
        return _mirror_df().assign(supervoxel_id=supervoxel)

    mirror = AnnotationMirror(settings, loader=frame, version_info={"source": "test"})
    server = create_server(settings, backend=fake_backend, mirror=mirror)
    out = await call(server, "get_annotations", {"identifier": sid(A), "dataset": "fafb"})
    assert out["result"]["annotations"]["supervoxel_id"] == str(supervoxel)
    out = await call(server, "export_table", {"root_ids": [sid(A)], "dataset": "fafb"})
    assert out["result"]["data"][0]["supervoxel_id"] == str(supervoxel)
    assert "min" not in out["result"]["column_profile"]["supervoxel_id"]


@pytest.mark.anyio
async def test_neurotransmitter_calls_drop_autapses_and_background(server) -> None:
    out = await call(server, "get_neurotransmitters", {"root_ids": [sid(A)], "dataset": "fafb"})
    assert out["result"]["neurons"][0]["n_synapses_used"] == 15  # 12 to B and 3 to C
    assert out["excluded"] == {
        "synapses_cleft_score_low": 3,
        "synapses_autapse": 2,
        "synapses_background_id_0": 1,
    }


@pytest.mark.anyio
async def test_compare_datasets_reads_short_nt_names_and_flags_unknown_values(server) -> None:
    async def fafb(facets: dict[str, str]) -> dict:
        args = {"facets": facets, "datasets": ["fafb", "banc"]}
        out = await call(server, "compare_datasets", args)
        return out["result"]["per_dataset"]["flywire_fafb_public"]

    assert (await fafb({"top_nt": "ach"}))["matched_count"] == 2
    misspelled = await fafb({"super_class": "descneding"})
    assert "misspelled" in misspelled["warning"]
    assert "warning" not in await fafb({"super_class": "descending"})


@pytest.mark.anyio
async def test_an_unreadable_connections_cache_falls_back_to_cave(
    settings, fake_backend, mirror
) -> None:
    settings.cache_dir.mkdir(parents=True)
    connections = ConnectionsMirror(settings)
    connections.cache_path.write_text("not parquet", encoding="utf-8")
    connections.cache_path.with_name("flywire_connections.meta.json").write_text(
        json.dumps({"snapshot_version": 783, "columns": list(_connections_df().columns)}),
        encoding="utf-8",
    )
    server = create_server(settings, backend=fake_backend, mirror=mirror, connections=connections)
    query = {"root_ids": [sid(A)], "dataset": "fafb", "direction": "outgoing"}
    out = await call(server, "get_partners", query)
    assert out["status"] == "ok"
    assert out["result"]["provenance"]["source"] == "cave"
    assert any("could not be read" in note for note in out["notes"])
    forced = await call(server, "get_partners", {**query, "source": "connections"})
    assert forced["error"]["kind"] == "upstream_failure"


@pytest.mark.anyio
async def test_suggested_follow_up_calls_keep_every_filter(tmp_path, fake_backend, mirror) -> None:
    settings = Settings(
        cache_dir=tmp_path / "cache", export_dir=tmp_path / "exports", partner_cost_ack_seeds=1
    )
    server = create_server(settings, backend=fake_backend, mirror=mirror)
    asked = {
        "root_ids": [sid(A), sid(B), sid(D)],
        "dataset": "fafb",
        "direction": "outgoing",
        "min_synapses": 1,
        "nt": "ach",
        "proofread_only": True,
        "source": "cave",
    }
    refused = await call(server, "get_partners", {**asked, "neuropil": "GNG"})
    again = refused["error"]["details"]["next_call"]["arguments"]
    assert again == {**asked, "neuropil": "GNG", "acknowledge_cost": True}

    cut = await call(server, "get_partners", {**asked, "acknowledge_cost": True, "limit": 1})
    follow = cut["truncated"]["next_call"]["arguments"]
    assert (follow["nt"], follow["proofread_only"], follow["source"]) == ("ach", True, "cave")
    rows = (await call(server, "get_partners", {**follow, "acknowledge_cost": True}))["result"]
    assert rows["rows"] == cut["truncated"]["total"]
