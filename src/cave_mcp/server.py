"""Handles creation of the FastMCP server instance."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from cave_mcp import prompts, resources, tools
from cave_mcp.config import Settings
from cave_mcp.services.annotations_mirror import AnnotationMirror
from cave_mcp.services.app_context import AppContext
from cave_mcp.services.backend import CaveBackend, LiveCaveBackend
from cave_mcp.services.connections_mirror import ConnectionsMirror
from cave_mcp.services.traversal_core import TraversalEngine
from cave_mcp.services.versions import VersionService

_INSTRUCTIONS = """Read-only MCP server over the CAVE connectome ecosystem
(FlyWire FAFB and siblings), built during an internship with the Princeton FlyWire group.

Ground rules the tools enforce and you should lean on:
- Root IDs cross the wire as DECIMAL STRINGS, never JSON numbers (18-digit IDs
  exceed float64 safe integers and get silently corrupted otherwise).
- `dataset` is an explicit parameter on every dataset-scoped call; there is no
  session dataset state.
- Every successful answer about one dataset carries a `versions` block
  (materialization, segmentation, synapse table, annotation version) - quote it when
  presenting citable results. compare_datasets puts one inside each dataset's entry.
- An answer cut to a display limit has status "ok_truncated" or a note saying so. A
  query that hits the synapse row cap is an error, never a partial answer.
- No tool can write to the connectome. Data that does not exist is reported as
  such - do not invent calls to cover gaps.
- Do not describe connectivity the counts do not show. A grouped roll-up
  answers "complete" / "all-to-all" / "bipartite" itself: `pair_pattern` is
  "complete" only when observed pairs (`n_edges`) equal `possible_pairs`. Quote
  that field - partner and seed counts alone do not imply it. Never say a neuron has no
  partners in a direction without a query that checked: get_neuron_summary's
  `connectivity_degree` gives in/out degree cheaply, and get_partners the detail.
- get_partners answers from either the live synapse table (source='cave') or the
  Codex export mirror (source='connections'); the two do NOT reconcile by any
  threshold. Every answer names its source in result.provenance - quote each
  count with its source, and never merge numbers from the two sources into one
  table or series without labelling each row's source.

Start unfamiliar terms at resolve_entity; open unfamiliar neurons with
get_neuron_summary; keep heavy traversals for after the scope is confirmed."""


def create_server(
    settings: Settings | None = None,
    backend: CaveBackend | None = None,
    mirror: AnnotationMirror | None = None,
    connections: ConnectionsMirror | None = None,
) -> FastMCP:
    settings = settings or Settings()
    backend = backend or LiveCaveBackend(settings)
    mirror = mirror or AnnotationMirror(settings)
    connections = connections or ConnectionsMirror(settings)
    versions = VersionService(settings=settings, backend=backend, mirror=mirror)
    engine = TraversalEngine(settings=settings, backend=backend, mirror=mirror)
    app = AppContext(
        settings=settings,
        backend=backend,
        mirror=mirror,
        versions=versions,
        engine=engine,
        connections=connections,
    )

    mcp = FastMCP(settings.server_name, instructions=_INSTRUCTIONS)
    tools.register(mcp, app)
    resources.register(mcp, app)
    prompts.register(mcp)
    return mcp
