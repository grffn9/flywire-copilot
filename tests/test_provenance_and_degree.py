"""Three guards against the model over-narrating correct data:

1. every get_partners answer stamps its edge source in a structured
   `result.provenance`, symmetric across the cave and connections paths, so a
   number can never be quoted without the source it came from;
2. get_neuron_summary reports in/out degree from the connections mirror, so
   "this neuron has no outputs" is a fact that was checked, not assumed;
3. the server instructions carry the two rules that make agents use the above.
"""

from __future__ import annotations

from typing import Any

import pytest

from cave_mcp.server import _INSTRUCTIONS
from cave_mcp.services.connections_mirror import ConnectionsMirror
from tests.conftest import A, E, call, sid

pytestmark = pytest.mark.anyio

FAFB = "flywire_fafb_public"


# --- feature 1: the data-source guard ---------------------------------------


async def test_cave_path_stamps_provenance_and_names_the_other_source(
    server: Any,
) -> None:
    out = await call(
        server,
        "get_partners",
        {"dataset": FAFB, "root_ids": [sid(A)], "direction": "outgoing", "min_synapses": 1},
    )
    prov = out["result"]["provenance"]
    assert prov["source"] == "cave"
    # The gap this closes: the cave path must carry its OWN caveat, naming the
    # Codex export as the series these counts do not match.
    assert prov["comparable_across_sources"] is False
    assert "codex" in prov["caveat"].lower()


async def test_connections_path_stamps_provenance_and_names_the_other_source(
    server_with_connections: Any,
) -> None:
    out = await call(
        server_with_connections,
        "get_partners",
        {"dataset": FAFB, "root_ids": [sid(A)], "direction": "outgoing", "min_synapses": 1},
    )
    prov = out["result"]["provenance"]
    assert prov["source"] == "connections"
    assert prov["comparable_across_sources"] is False
    assert "synapses_nt_v1" in prov["caveat"].lower()


async def test_provenance_is_present_on_the_grouped_response_too(
    server: Any,
) -> None:
    out = await call(
        server,
        "get_partners",
        {
            "dataset": FAFB,
            "root_ids": [sid(A)],
            "direction": "outgoing",
            "group_by": "cell_type",
            "min_synapses": 1,
        },
    )
    assert out["result"]["provenance"]["source"] == "cave"


# --- feature 2: out-degree from the mirror ----------------------------------


def test_connections_mirror_degree_cleans_like_get_partners(
    connections: ConnectionsMirror,
) -> None:
    # A -> B (12) and A -> C (3); the A->A autapse and A->0 background are
    # dropped, exactly as partner_passes drops them. F -> A (6) is the one input.
    assert connections.degree(A) == {
        "out_synapses": 15,
        "out_partners": 2,
        "in_synapses": 6,
        "in_partners": 1,
    }
    # E is a pure sink (D->E and C->E in, nothing out): degree must SAY zero
    # out rather than be silent about it - the point of the terminal-node guard.
    deg_e = connections.degree(E)
    assert deg_e["out_synapses"] == 0 and deg_e["out_partners"] == 0
    assert deg_e["in_partners"] == 2  # D -> E and C -> E


async def test_summary_reports_degree_from_mirror_without_a_live_query(
    server_with_connections: Any,
    fake_backend: Any,
) -> None:
    calls: list[dict[str, Any]] = []
    original = fake_backend.synapse_query
    fake_backend.synapse_query = lambda *a, **kw: (calls.append(kw), original(*a, **kw))[1]

    out = await call(
        server_with_connections, "get_neuron_summary", {"root_id": sid(A), "dataset": "fafb"}
    )
    deg = out["result"]["connectivity_degree"]
    assert deg["out_synapses"] == 15 and deg["out_partners"] == 2
    assert deg["in_synapses"] == 6 and deg["in_partners"] == 1
    assert deg["source"] == "connections_mirror"
    assert calls == []  # degree is a local groupby, never a CAVE synapse query


async def test_summary_degree_is_null_and_explained_without_a_mirror(
    server: Any,
) -> None:
    out = await call(server, "get_neuron_summary", {"root_id": sid(A), "dataset": "fafb"})
    assert out["result"]["connectivity_degree"] is None
    assert any("connections mirror" in n.lower() for n in out["notes"])


# --- feature 3: the instruction rules ---------------------------------------


def test_instructions_carry_the_completeness_and_source_rules() -> None:
    text = _INSTRUCTIONS.lower()
    # Rule against inventing "complete/bipartite" and asserting absent partners.
    assert "complete" in text
    assert "connectivity_degree" in text
    # Rule against blending the two edge sources into one series.
    assert "provenance" in text
    assert "source='connections'" in _INSTRUCTIONS or 'source="connections"' in _INSTRUCTIONS
