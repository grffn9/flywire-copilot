"""The optional connections mirror (population fast path) and the parallel
CAVE.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from cave_mcp.config import Settings
from cave_mcp.errors import InputError
from cave_mcp.server import create_server
from cave_mcp.services.connections_mirror import ConnectionsMirror, ingest, normalize
from tests.conftest import A, B, C, D, E, F, call, sid

pytestmark = pytest.mark.anyio

FAFB = "flywire_fafb_public"


def _mirror(
    settings: Settings,
    frame: pd.DataFrame,
    *,
    snapshot: int | None = 783,
    columns: list[str] | None = None,
) -> ConnectionsMirror:
    meta: dict[str, Any] = {
        "source": "test",
        "fetched_at": "2026",
        "rows": len(frame),
        "columns": columns or list(frame.columns),
    }
    if snapshot is not None:
        meta["snapshot_version"] = snapshot
    return ConnectionsMirror(settings, loader=lambda: frame, version_info=meta)


# --- normalize / ingest ------------------------------------------------------


def test_normalize_accepts_the_codex_columns_and_downcasts() -> None:
    raw = pd.DataFrame(
        {
            "pre_root_id": [str(A)],
            "post_root_id": [str(B)],
            "neuropil": ["GNG"],
            "syn_count": ["12"],
            "nt_type": ["ACH"],
        }
    )
    out = normalize(raw)
    assert out["pre_root_id"].dtype == "int64"
    assert out["syn_count"].dtype == "int32"
    # Memory footprint is critical for large datasets; object columns consume significantly
    # more cache space.
    assert str(out["neuropil"].dtype) == "category"
    assert out.loc[0, "pre_root_id"] == A


def test_normalize_drops_rows_with_unusable_ids() -> None:
    raw = pd.DataFrame({"pre_root_id": [A, None], "post_root_id": [B, B], "syn_count": [12, 4]})
    assert len(normalize(raw)) == 1


def test_normalize_names_the_missing_column() -> None:
    with pytest.raises(InputError) as exc:
        normalize(pd.DataFrame({"pre_root_id": [A], "post_root_id": [B]}))
    assert "syn_count" in exc.value.message


def test_ingest_writes_the_pair_and_stamps_the_snapshot(tmp_path: Any) -> None:
    settings = Settings(cache_dir=tmp_path / "cache")
    source = tmp_path / "edges.csv"
    pd.DataFrame({"pre_root_id": [A], "post_root_id": [B], "syn_count": [12]}).to_csv(
        source, index=False
    )

    meta = ingest(settings, source, snapshot_version=783)

    mirror = ConnectionsMirror(settings)
    assert mirror.is_cached()
    assert mirror.snapshot_version() == 783
    assert meta["sha256"] and meta["rows"] == 1


def test_a_parquet_without_its_meta_is_not_considered_cached(tmp_path: Any) -> None:
    """The metadata file serves as a completion signal; writing it last ensures that
    incomplete ingestions are not mistakenly treated as valid data."""
    settings = Settings(cache_dir=tmp_path / "cache")
    source = tmp_path / "edges.csv"
    pd.DataFrame({"pre_root_id": [A], "post_root_id": [B], "syn_count": [12]}).to_csv(
        source, index=False
    )
    ingest(settings, source, snapshot_version=783)

    mirror = ConnectionsMirror(settings)
    mirror.meta_path.unlink()
    assert not ConnectionsMirror(settings).is_cached()


# --- aggregation semantics ---------------------------------------------------


def test_min_synapses_applies_to_the_pair_total_across_neuropils(
    settings: Settings,
) -> None:
    """Since the export provides a row per (pre, post, neuropil) combination, thresholding
    at the row level would incorrectly eliminate strong connections distributed across regions."""
    frame = pd.DataFrame(
        [(A, B, "GNG", 3, "ACH"), (A, B, "MB", 3, "ACH")],
        columns=["pre_root_id", "post_root_id", "neuropil", "syn_count", "nt_type"],
    )
    passes = _mirror(settings, frame).partner_passes([A], "outgoing", 5)
    edges = passes.passes["outgoing"]
    assert len(edges) == 1
    assert int(edges.iloc[0]["syn_count"]) == 6


def test_autapses_and_background_are_dropped_and_counted_in_synapses(
    settings: Settings,
    connections: ConnectionsMirror,
) -> None:
    passes = connections.partner_passes([A], "outgoing", 1)
    partners = set(passes.passes["outgoing"]["post"])
    assert 0 not in partners and A not in partners
    assert passes.excluded["synapses_autapse"] == 2
    assert passes.excluded["synapses_background_id_0"] == 1


def test_an_unlabelled_edge_is_not_an_edge_of_another_transmitter(
    settings: Settings,
) -> None:
    frame = pd.DataFrame(
        [(A, B, "GNG", 12, "ACH"), (A, C, "GNG", 7, None), (A, D, "GNG", 5, "GABA")],
        columns=["pre_root_id", "post_root_id", "neuropil", "syn_count", "nt_type"],
    )
    passes = _mirror(settings, frame).partner_passes([A], "outgoing", 1, nt_column="ach")
    assert passes.excluded["synapses_without_nt_prediction"] == 7
    assert passes.excluded["synapses_other_nt"] == 5


def test_the_two_passes_are_not_summed_together(
    settings: Settings,
    connections: ConnectionsMirror,
) -> None:
    """When both source and target are seeded, the connection should appear once per direction pass,
    avoiding duplicate edges and adhering to the CAVE path behavior."""
    passes = connections.partner_passes([A, B], "both", 1)
    out = passes.passes["outgoing"]
    inc = passes.passes["incoming"]
    a_to_b_out = out[(out["pre"] == A) & (out["post"] == B)]["syn_count"].tolist()
    a_to_b_in = inc[(inc["pre"] == A) & (inc["post"] == B)]["syn_count"].tolist()
    assert a_to_b_out == [12] and a_to_b_in == [12]


# --- source equivalence ------------------------------------------------------


async def test_sources_agree_on_the_same_question(
    server: Any,
    server_with_connections: Any,
) -> None:
    """Verifies that the fast path yields identical results given the same inputs.

    Comparisons focus on the ranked group lists rather than the full response metadata,
    as the execution paths naturally produce different provenance information (e.g., filter logs).
    """
    args = {
        "dataset": FAFB,
        "root_ids": [sid(A)],
        "direction": "outgoing",
        "group_by": "cell_type",
        "min_synapses": 1,
    }
    from_cave = await call(server, "get_partners", args)
    from_mirror = await call(server_with_connections, "get_partners", args)

    assert from_cave["filters_applied"]["source"] == "cave"
    assert from_mirror["filters_applied"]["source"] == "connections"
    assert from_mirror["result"]["groups"]["outgoing"] == from_cave["result"]["groups"]["outgoing"]


async def test_the_mirror_answers_without_touching_cave(
    server_with_connections: Any,
    fake_backend: Any,
) -> None:
    calls: list[dict[str, Any]] = []
    original = fake_backend.synapse_query

    def spy(*a: Any, **kw: Any) -> pd.DataFrame:
        calls.append(kw)
        return original(*a, **kw)

    fake_backend.synapse_query = spy
    out = await call(
        server_with_connections,
        "get_partners",
        {"dataset": FAFB, "root_ids": [sid(A)], "min_synapses": 1},
    )
    assert out["status"].startswith("ok")
    assert calls == []
    assert out["result"]["cost"]["synapse_queries"] == 0


# --- version discipline ------------------------------------------------------


async def test_a_mismatched_snapshot_falls_back_to_cave_and_says_why(
    settings: Settings,
    fake_backend: Any,
    mirror: Any,
) -> None:
    from tests.conftest import _connections_df

    stale = _mirror(settings, _connections_df(), snapshot=630)
    server = create_server(settings, backend=fake_backend, mirror=mirror, connections=stale)
    out = await call(
        server, "get_partners", {"dataset": FAFB, "root_ids": [sid(A)], "min_synapses": 1}
    )
    assert out["filters_applied"]["source"] == "cave"
    assert any("v630" in n and "v783" in n for n in out["notes"])


async def test_an_unstamped_snapshot_is_never_used(
    settings: Settings,
    fake_backend: Any,
    mirror: Any,
) -> None:
    from tests.conftest import _connections_df

    unstamped = _mirror(settings, _connections_df(), snapshot=None)
    server = create_server(settings, backend=fake_backend, mirror=mirror, connections=unstamped)
    out = await call(
        server, "get_partners", {"dataset": FAFB, "root_ids": [sid(A)], "min_synapses": 1}
    )
    assert out["filters_applied"]["source"] == "cave"
    assert any("snapshot_version" in n for n in out["notes"])


async def test_a_moved_cleft_threshold_disqualifies_the_mirror(
    tmp_path: Any,
    fake_backend: Any,
    mirror: Any,
) -> None:
    """Because the export data was already thresholded during its creation, a server
    applying a different threshold must bypass the export."""
    from tests.conftest import _connections_df

    settings = Settings(
        cache_dir=tmp_path / "c", export_dir=tmp_path / "e", cleft_score_threshold=80
    )
    server = create_server(
        settings,
        backend=fake_backend,
        mirror=mirror,
        connections=_mirror(settings, _connections_df()),
    )
    out = await call(
        server, "get_partners", {"dataset": FAFB, "root_ids": [sid(A)], "min_synapses": 1}
    )
    assert out["filters_applied"]["source"] == "cave"
    assert any("cleft_score_threshold" in n for n in out["notes"])


async def test_the_mirror_answer_carries_its_own_version_axis(
    server_with_connections: Any,
) -> None:
    out = await call(
        server_with_connections,
        "get_partners",
        {"dataset": FAFB, "root_ids": [sid(A)], "min_synapses": 1},
    )
    assert out["versions"]["edge_source"] == "connections"
    assert out["versions"]["connections_version"]["snapshot_version"] == 783


async def test_a_cave_answer_does_not_carry_the_mirror_version(server: Any) -> None:
    """Answers originating from CAVE should not include version metadata for the unused mirror."""
    out = await call(
        server, "get_partners", {"dataset": FAFB, "root_ids": [sid(A)], "min_synapses": 1}
    )
    assert out["versions"]["edge_source"] == "cave"
    assert "connections_version" not in out["versions"]


# --- the source parameter ----------------------------------------------------


async def test_source_cave_forces_the_gather_even_when_the_mirror_is_ready(
    server_with_connections: Any,
) -> None:
    out = await call(
        server_with_connections,
        "get_partners",
        {"dataset": FAFB, "root_ids": [sid(A)], "min_synapses": 1, "source": "cave"},
    )
    assert out["filters_applied"]["source"] == "cave"
    assert out["result"]["cost"]["synapse_queries"] > 0


async def test_source_connections_refuses_rather_than_silently_using_cave(
    server: Any,
) -> None:
    out = await call(
        server, "get_partners", {"dataset": FAFB, "root_ids": [sid(A)], "source": "connections"}
    )
    assert out["status"] == "error"
    assert out["error"]["kind"] == "refused"
    assert any("cave-mcp-connections" in s for s in out["error"]["suggestions"])


async def test_an_unknown_source_is_rejected_with_the_accepted_values(
    server: Any,
) -> None:
    out = await call(
        server, "get_partners", {"dataset": FAFB, "root_ids": [sid(A)], "source": "codex"}
    )
    assert out["error"]["kind"] == "invalid_input"
    assert any("'cave'" in s for s in out["error"]["suggestions"])


# --- the cost guard ----------------------------------------------------------


async def test_the_cost_guard_does_not_apply_to_the_mirror(
    tmp_path: Any,
    fake_backend: Any,
    mirror: Any,
) -> None:
    """The cost guard limits CAVE synapse queries. Since the mirror doesn't execute live queries,
    applying the guard here would unnecessarily restrict large population queries."""
    from tests.conftest import _connections_df

    settings = Settings(
        cache_dir=tmp_path / "c", export_dir=tmp_path / "e", partner_cost_ack_seeds=0
    )
    connections = _mirror(settings, _connections_df())
    fast = create_server(settings, backend=fake_backend, mirror=mirror, connections=connections)
    slow = create_server(settings, backend=fake_backend, mirror=mirror)
    args = {"dataset": FAFB, "root_ids": [sid(A)], "min_synapses": 1}

    assert (await call(fast, "get_partners", args))["status"].startswith("ok")
    refused = await call(slow, "get_partners", args)
    assert refused["error"]["kind"] == "refused"
    # The refusal has to name the way out, not just the wall.
    assert any("cave-mcp-connections" in s for s in refused["error"]["suggestions"])


async def test_the_cost_guard_sizes_the_wait_rather_than_shrugging(
    tmp_path: Any,
    fake_backend: Any,
    mirror: Any,
) -> None:
    """Ensure that cost projections provide concrete estimates based on actual chunks,
    preventing scenarios where open-ended acknowledgments lead to unexpected timeouts."""
    settings = Settings(
        cache_dir=tmp_path / "c",
        export_dir=tmp_path / "e",
        partner_cost_ack_seeds=0,
        measured_seconds_per_chunk=30.0,
    )
    server = create_server(settings, backend=fake_backend, mirror=mirror)
    out = await call(
        server, "get_partners", {"dataset": FAFB, "root_ids": [sid(A)], "direction": "both"}
    )
    details = out["error"]["details"]
    assert details["projected_synapse_queries"] == 2
    # Two chunk queries at the measured 30s each, stated in minutes.
    assert details["projected_minutes"] == 1.0
    assert "connections_mirror" in details


# --- the resource ------------------------------------------------------------


async def test_the_connections_resource_reports_and_explains(server: Any) -> None:
    contents = await server.read_resource("cave://connections")
    payload = json.loads(next(iter(contents)).content)
    assert payload["cached"] is False
    assert "cave-mcp-connections" in payload["how_to_enable"]


async def test_the_connections_resource_reports_an_installed_mirror(
    server_with_connections: Any,
) -> None:
    contents = await server_with_connections.read_resource("cave://connections")
    payload = json.loads(next(iter(contents)).content)
    assert payload["cached"] is True
    assert payload["snapshot_version"] == 783
    assert "how_to_enable" not in payload


# --- the sequential CAVE gather ----------------------------------------------


async def test_the_gather_visits_every_chunk_of_a_multi_chunk_seed_set(
    tmp_path: Any,
    fake_backend: Any,
    mirror: Any,
) -> None:
    """Verify that every chunk is queried sequentially per direction, capturing all partners.

    This test ensures the chunking logic functions correctly in a strict sequential execution model,
    which is necessary due to downstream limits on concurrent chunk queries.
    """
    seeds = [sid(x) for x in (A, B, C, D, E, F)]
    settings = Settings(cache_dir=tmp_path / "c", export_dir=tmp_path / "e", partner_seed_chunk=1)
    server = create_server(settings, backend=fake_backend, mirror=mirror)
    out = await call(
        server,
        "get_partners",
        {"dataset": FAFB, "root_ids": seeds, "direction": "both", "min_synapses": 1, "limit": 100},
    )
    # Total queries: 6 seeds * 1 seed/chunk * 2 directions.
    assert out["result"]["cost"]["synapse_queries"] == 12
    assert out["result"]["partners"], "the fixture graph should produce partners"


async def test_the_gather_splits_a_chunk_over_the_row_cap(
    tmp_path: Any,
    fake_backend: Any,
    mirror: Any,
) -> None:
    """Test the adaptive row-cap split mechanism.

    The row_cap is intentionally configured to force the chunk to split multiple times
    without failing,
    demonstrating that the logic correctly partitions the workload when limits are exceeded.
    """
    settings = Settings(
        cache_dir=tmp_path / "c", export_dir=tmp_path / "e", partner_seed_chunk=6, row_cap=30
    )
    server = create_server(settings, backend=fake_backend, mirror=mirror)
    out = await call(
        server,
        "get_partners",
        {
            "dataset": FAFB,
            "root_ids": [sid(x) for x in (A, B, C, D, E, F)],
            "direction": "outgoing",
            "min_synapses": 1,
            "limit": 100,
        },
    )
    assert out["status"].startswith("ok"), out
    assert out["result"]["cost"]["chunks_split_for_row_cap"] > 0
