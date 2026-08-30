"""Tests for truncation errors and their suggestions."""

from __future__ import annotations

import pytest

from cave_mcp.config import Settings
from cave_mcp.server import create_server
from cave_mcp.services.annotations_mirror import AnnotationMirror
from tests.conftest import A, FakeCaveBackend, _mirror_df, call, sid


@pytest.mark.anyio
async def test_row_cap_hit_is_hard_error_with_suggestions(tmp_path) -> None:
    settings = Settings(row_cap=10, cache_dir=tmp_path / "c", export_dir=tmp_path / "e")
    mirror = AnnotationMirror(settings, loader=_mirror_df, version_info={"source": "test-fixture"})
    server = create_server(settings, backend=FakeCaveBackend(), mirror=mirror)
    out = await call(
        server, "get_partners", {"root_ids": [sid(A)], "dataset": "fafb", "direction": "outgoing"}
    )
    assert out["status"] == "error"
    assert out["error"]["kind"] == "truncated"
    assert out["error"]["details"]["row_cap"] == 10
    assert any("min_synapses" in s for s in out["error"]["suggestions"])


@pytest.mark.anyio
async def test_refusal_for_dataset_without_synapse_table(server) -> None:
    """Ensure an explicit error is returned for datasets without a wired synapse table."""
    out = await call(server, "get_partners", {"root_ids": [sid(A)], "dataset": "banc"})
    assert out["status"] == "error"
    assert out["error"]["kind"] == "refused"
    assert "flywire_fafb_public" in " ".join(out["error"]["suggestions"])


@pytest.mark.anyio
async def test_annotation_tool_refuses_on_unwired_dataset(server) -> None:
    out = await call(server, "find_neurons", {"dataset": "banc", "super_class": "descending"})
    assert out["status"] == "error"
    assert out["error"]["kind"] == "refused"
