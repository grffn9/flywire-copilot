"""FakeCaveBackend + injected annotation mirror over a small
synthetic connectome.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cave_mcp.config import Settings
from cave_mcp.server import create_server
from cave_mcp.services.annotations_mirror import AnnotationMirror
from cave_mcp.services.connections_mirror import ConnectionsMirror

BASE = 720575940600000000
A = BASE + 1
B = BASE + 2
C = BASE + 3
D = BASE + 4
E = BASE + 5
F = BASE + 6
STALE = BASE + 99
SUPERVOXEL = 640000000000000123

NT_ZERO = {"gaba": 0.01, "ach": 0.01, "glut": 0.01, "oct": 0.01, "ser": 0.01, "da": 0.01}


def _syn_rows() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    rid = 0

    def add(
        pre: int, post: int, n: int, cleft: int, nt: str, neuropil: str, pos: tuple[int, int, int]
    ) -> None:
        nonlocal rid
        for _ in range(n):
            rid += 1
            row = {
                "id": rid,
                "pre_pt_root_id": pre,
                "post_pt_root_id": post,
                "cleft_score": cleft,
                "neuropil": neuropil,
                # Preserve CAVE's behavior of returning numpy arrays for positions.
                # This ensures hashing row elements fails consistently with the real
                # service, rather than silently passing on scalars.
                "ctr_pt_position": np.array(pos),
                "x": pos[0],
                "y": pos[1],
                "z": pos[2],
                **NT_ZERO,
            }
            row[nt] = 0.9
            rows.append(row)

    add(A, B, 12, 100, "ach", "GNG", (1000, 1000, 100))
    add(A, B, 3, 10, "ach", "GNG", (1000, 1000, 100))  # low cleft -> excluded
    add(A, C, 3, 100, "ach", "LOB", (5000, 5000, 500))  # below default min_synapses
    add(A, A, 2, 100, "ach", "GNG", (5000, 5000, 500))  # autapse
    add(A, 0, 1, 100, "ach", "GNG", (5000, 5000, 500))  # background
    add(B, D, 8, 100, "gaba", "MB", (5000, 5000, 500))
    add(D, E, 6, 100, "glut", "VNC", (5000, 5000, 500))
    add(C, E, 7, 100, "ser", "VNC", (5000, 5000, 500))
    add(F, A, 6, 100, "da", "GNG", (5000, 5000, 500))
    return pd.DataFrame(rows)


def _connections_df() -> pd.DataFrame:
    """The same graph as _syn_rows, aggregated the way the Codex export is.

    This purposely excludes low-cleft A->B synapses since the export applies
    an upstream cleft-score threshold. Maintaining this semantic difference
    ensures test fixtures correctly represent real-world divergencies.
    """
    rows = [
        (A, B, "GNG", 12, "ACH"),
        (A, C, "LOB", 3, "ACH"),
        (A, A, "GNG", 2, "ACH"),  # autapse: dropped and counted, as in guards
        (A, 0, "GNG", 1, "ACH"),  # background segment id
        (B, D, "MB", 8, "GABA"),
        (D, E, "VNC", 6, "GLUT"),
        (C, E, "VNC", 7, "SER"),
        (F, A, "GNG", 6, "DA"),
    ]
    return pd.DataFrame(
        rows, columns=["pre_root_id", "post_root_id", "neuropil", "syn_count", "nt_type"]
    )


def _mirror_df() -> pd.DataFrame:
    def neuron(
        root: int,
        cell_type: str | None,
        hemibrain_type: str | None,
        super_class: str,
        side: str,
        flow: str,
        top_nt: str,
    ) -> dict[str, Any]:
        return {
            "root_id": root,
            "cell_type": cell_type,
            "hemibrain_type": hemibrain_type,
            "cell_class": None,
            "cell_sub_class": None,
            "super_class": super_class,
            "flow": flow,
            "side": side,
            "nerve": None,
            "ito_lee_hemilineage": None,
            "hartenstein_hemilineage": None,
            "supertype": None,
            "top_nt": top_nt,
            "status": "proofread",
            "soma_x": 100.0,
            "soma_y": 200.0,
            "soma_z": 30.0,
        }

    return pd.DataFrame(
        [
            neuron(A, "DNp01", "DNp01", "descending", "left", "efferent", "acetylcholine"),
            neuron(B, "DNp02", "DNp02", "descending", "right", "efferent", "gaba"),
            neuron(C, None, "LC10", "visual_projection", "left", "intrinsic", "serotonin"),
            neuron(D, "MBON01", "MBON01", "central", "left", "intrinsic", "glutamate"),
            neuron(E, "MN9", None, "motor", "left", "efferent", "acetylcholine"),
        ]
    )


class FakeCaveBackend:
    """Implements the CaveBackend protocol over the synthetic frames."""

    def __init__(self) -> None:
        self.syn = _syn_rows()
        self.current = {A, B, C, D, E, F}
        self.uploaded_states: list[dict[str, Any]] = []

    # --- info ---
    def get_datastack_info(self, datastack: str) -> dict[str, Any]:
        return {
            "segmentation_source": "graphene://https://fake/segmentation",
            "aligned_volume": {"image_source": "https://fake/image"},
            "viewer_site": "https://ngl.fake",
        }

    # --- materialization ---
    def get_versions_metadata(self, datastack: str) -> list[dict[str, Any]]:
        return [
            {"version": 630, "time_stamp": "2023-03-21T08:10:01", "expires_on": "2024-01-01"},
            {"version": 783, "time_stamp": "2023-09-30T05:10:01", "expires_on": "2121-01-01"},
        ]

    def get_tables(self, datastack: str, version: int | None) -> list[str]:
        return ["synapses_nt_v1", "proofread_neurons"]

    def get_table_metadata(self, datastack: str, table: str) -> dict[str, Any]:
        return {
            "description": f"fake metadata for {table}",
            "schema": "synapse",
            "row_count": len(self.syn),
        }

    def synapse_query(
        self,
        datastack: str,
        synapse_table: str,
        *,
        pre_ids: Any = None,
        post_ids: Any = None,
        bounding_box: Any = None,
        version: int | None = None,
    ) -> pd.DataFrame:
        assert synapse_table == "synapses_nt_v1", "synapse_table must be explicit"
        df = self.syn
        if pre_ids is not None:
            df = df[df["pre_pt_root_id"].isin(list(pre_ids))]
        if post_ids is not None:
            df = df[df["post_pt_root_id"].isin(list(post_ids))]
        if bounding_box is not None:
            (x0, y0, z0), (x1, y1, z1) = bounding_box
            df = df[
                (df["x"].between(x0, x1)) & (df["y"].between(y0, y1)) & (df["z"].between(z0, z1))
            ]
        return df.copy()

    # --- chunked graph ---
    def is_latest_roots(self, datastack: str, root_ids: Any) -> list[bool]:
        return [int(r) in self.current for r in root_ids]

    def suggest_latest_roots(self, datastack: str, root_id: int) -> list[int]:
        return [B] if int(root_id) == STALE else [int(root_id)]

    def get_root_timestamps(self, datastack: str, root_ids: Any) -> list[str]:
        return ["2023-01-01T00:00:00+00:00" for _ in root_ids]

    def get_roots(self, datastack: str, supervoxel_ids: Any) -> list[int]:
        return [A if int(s) == SUPERVOXEL else 0 for s in supervoxel_ids]

    # --- state ---
    def upload_state(self, datastack: str, state: dict[str, Any]) -> int:
        self.uploaded_states.append(state)
        return 4242

    def build_neuroglancer_url(self, datastack: str, state_id: int) -> str:
        return f"https://ngl.fake/?json_url=https://fake/state/{state_id}"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def settings(tmp_path: Any) -> Settings:
    return Settings(cache_dir=tmp_path / "cache", export_dir=tmp_path / "exports")


@pytest.fixture
def fake_backend() -> FakeCaveBackend:
    return FakeCaveBackend()


@pytest.fixture
def mirror(settings: Settings) -> AnnotationMirror:
    return AnnotationMirror(
        settings, loader=_mirror_df, version_info={"source": "test-fixture", "fetched_at": "2026"}
    )


@pytest.fixture
def connections(settings: Settings) -> ConnectionsMirror:
    """A connections mirror configured at version 783 to match FakeCaveBackend's
    resolution, allowing the fast path to be used by default."""
    return ConnectionsMirror(
        settings,
        loader=_connections_df,
        version_info={
            "source": "test-fixture",
            "fetched_at": "2026",
            "rows": len(_connections_df()),
            "snapshot_version": 783,
            "columns": ["pre_root_id", "post_root_id", "neuropil", "syn_count", "nt_type"],
        },
    )


@pytest.fixture
def server(settings: Settings, fake_backend: FakeCaveBackend, mirror: AnnotationMirror):
    """The default server lacks a connections mirror, requiring tests to explicitly
    opt-in to the fast path to maintain CAVE-path behavior expectations."""
    return create_server(settings, backend=fake_backend, mirror=mirror)


@pytest.fixture
def server_with_connections(
    settings: Settings,
    fake_backend: FakeCaveBackend,
    mirror: AnnotationMirror,
    connections: ConnectionsMirror,
):
    return create_server(settings, backend=fake_backend, mirror=mirror, connections=connections)


async def call(server: Any, name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Calls a FastMCP tool to test registration and schema, parsing the
    resulting JSON text into a dictionary."""
    res = await server.call_tool(name, args)
    if isinstance(res, tuple):
        res = res[0]
    for block in res:
        if getattr(block, "type", None) == "text":
            return json.loads(block.text)
    raise AssertionError(f"tool {name} returned no text content: {res!r}")


def sid(x: int) -> str:
    return str(x)
