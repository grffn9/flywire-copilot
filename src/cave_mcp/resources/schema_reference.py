"""Provides table and schema definitions for datasets."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from cave_mcp.errors import CaveMcpError, UpstreamError
from cave_mcp.services.backend import to_thread

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from cave_mcp.services.app_context import AppContext


def register(mcp: FastMCP, app: AppContext) -> None:
    @mcp.resource("cave://{dataset}/tables")
    async def tables(dataset: str) -> str:
        """Available materialized tables for a dataset, with per-table metadata
        where the server provides it. Use this before constructing queries."""

        def work() -> dict[str, Any]:
            try:
                key, cfg = app.dataset(dataset)
                stamp = app.stamp(key, cfg)
                names = app.backend.get_tables(cfg.datastack, stamp.materialization_version)
                out: dict[str, Any] = {
                    "dataset": key,
                    "materialization_version": stamp.materialization_version,
                    "tables": {},
                }
                for name in names:
                    try:
                        meta = app.backend.get_table_metadata(cfg.datastack, name)
                        out["tables"][name] = {
                            "description": meta.get("description"),
                            "schema": meta.get("schema") or meta.get("schema_type"),
                            "row_count": meta.get("row_count"),
                        }
                    except UpstreamError:
                        out["tables"][name] = {"description": None, "note": "metadata unavailable"}
                out["notes"] = [
                    f"The synapse table for this dataset is '{cfg.synapse_table}' and must "
                    "be named explicitly in synapse queries.",
                    "Hierarchical annotations are served from the local mirror, not from "
                    "these tables (see cave://filter-defaults).",
                ]
                return out
            except CaveMcpError as exc:
                return exc.payload()

        return json.dumps(await to_thread(work), indent=2, default=str)
