"""Tests for tool registration and schemas."""

from __future__ import annotations

import re

import pytest

EXPECTED_TOOLS = {
    "resolve_entity",
    "find_neurons",
    "get_partners",
    "traverse_connectivity",
    "find_paths",
    "get_annotations",
    "compare_datasets",
    "resolve_ids",
    "make_neuroglancer_link",
    "get_neurotransmitters",
    "get_subgraph",
    "get_neuron_summary",
    "export_table",
}

_WRITE_VERBS = re.compile(r"(post|update|delete|create|merge|split|undo|write|edit)", re.IGNORECASE)


@pytest.mark.anyio
async def test_exactly_the_committed_tool_set(server) -> None:
    tools = await server.list_tools()
    names = {t.name for t in tools}
    assert names == EXPECTED_TOOLS


@pytest.mark.anyio
async def test_no_write_capable_tool_registered(server) -> None:
    for t in await server.list_tools():
        assert not _WRITE_VERBS.search(t.name), f"write-sounding tool registered: {t.name}"


@pytest.mark.anyio
async def test_tool_schemas_survive_the_guard_decorator(server) -> None:
    """Ensure schemas remain intact through decorators."""
    tools = {t.name: t for t in await server.list_tools()}
    partners_props = tools["get_partners"].inputSchema["properties"]
    assert {
        "root_ids",
        "dataset",
        "direction",
        "min_synapses",
        "facets",
        "group_by",
        "acknowledge_cost",
    } <= set(partners_props)
    # Check that root_ids can be strings or omitted entirely.
    array_schema = next(s for s in partners_props["root_ids"]["anyOf"] if s.get("type") == "array")
    assert array_schema["items"]["type"] == "string"
    traverse_props = tools["traverse_connectivity"].inputSchema["properties"]
    assert {"seed_ids", "depth", "hop_filters", "acknowledge_cost"} <= set(traverse_props)


@pytest.mark.anyio
async def test_static_resources_are_listed(server) -> None:
    """Verify static resources are correctly listed."""
    uris = {str(r.uri) for r in await server.list_resources()}
    assert "cave://field-map" in uris
    assert "cave://filter-defaults" in uris
    assert "cave://datasets" in uris


@pytest.mark.anyio
async def test_dataset_matrix_matches_what_the_tools_actually_do(server) -> None:
    """Validate the dataset matrix against actual tool availability."""
    import json

    from tests.conftest import A, call, sid

    out = await server.read_resource("cave://datasets")
    matrix = json.loads(next(iter(out)).content)

    assert matrix["summary"]["with_annotations"] == ["flywire_fafb_public"]
    assert matrix["summary"]["with_connectivity"] == ["flywire_fafb_public"]

    probes = {
        "find_neurons": {"super_class": "descending"},
        "get_partners": {"root_ids": [sid(A)]},
        "get_neurotransmitters": {"root_ids": [sid(A)]},
        "get_annotations": {"identifier": sid(A)},
        "make_neuroglancer_link": {"root_ids": [sid(A)]},
    }
    for dataset, entry in matrix["datasets"].items():
        tools = entry["tools"]
        for tool, args in probes.items():
            got = await call(server, tool, {**args, "dataset": dataset})
            if tool in tools["available"]:
                assert got["status"] != "error", (dataset, tool, got)
            elif tool in tools["unavailable"]:
                assert got["status"] == "error", (dataset, tool, got)
                assert got["error"]["kind"] == "refused"


@pytest.mark.anyio
async def test_resource_templates_are_listed(server) -> None:
    templates = {t.uriTemplate for t in await server.list_resource_templates()}
    assert "cave://{dataset}/tables" in templates
    assert "cave://{dataset}/versions" in templates


@pytest.mark.anyio
async def test_prompts_registered(server) -> None:
    prompts = {p.name for p in await server.list_prompts()}
    assert prompts == {"clarify_scope", "reproducibility_report"}


@pytest.mark.anyio
async def test_readable_resources(server) -> None:
    out = await server.read_resource("cave://filter-defaults")
    text = next(iter(out)).content
    assert "cleft_score_threshold" in text
    out = await server.read_resource("cave://flywire_fafb_public/versions")
    text = next(iter(out)).content
    assert '"materialization_version": 783' in text


def test_no_tool_module_is_named_after_a_future_feature() -> None:
    """Ensure no tool module shadows a __future__ feature name to avoid import errors."""
    import __future__

    import pkgutil

    import cave_mcp.tools

    submodules = {m.name for m in pkgutil.iter_modules(cave_mcp.tools.__path__)}
    clashes = submodules & set(__future__.all_feature_names)
    assert not clashes, f"tool modules shadowing a __future__ feature: {clashes}"
