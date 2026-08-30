"""Manages version information for datasets."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from cave_mcp.errors import CaveMcpError
from cave_mcp.services.backend import to_thread

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from cave_mcp.services.app_context import AppContext


def register(mcp: FastMCP, app: AppContext) -> None:
    @mcp.resource("cave://{dataset}/versions")
    async def versions(dataset: str) -> str:
        """Which materialization versions exist for a dataset, their timestamps
        and expiry, plus the four version axes this server resolved and stamps
        on every tool response."""

        def work() -> dict[str, Any]:
            try:
                key, cfg = app.dataset(dataset)
                stamp = app.stamp(key, cfg)
                meta = app.backend.get_versions_metadata(cfg.datastack)
                return {
                    "dataset": key,
                    "resolved_stamp": stamp.as_dict(),
                    "available_versions": [
                        {
                            "version": m.get("version"),
                            "time_stamp": str(m.get("time_stamp")),
                            "expires_on": str(m.get("expires_on")),
                        }
                        for m in meta
                    ],
                    "notes": [
                        "Version resolution runs automatically on every tool call; "
                        "this resource exists because users also ask version questions "
                        "directly.",
                        "Expired versions cannot back views or live queries.",
                    ],
                }
            except CaveMcpError as exc:
                return exc.payload()

        return json.dumps(await to_thread(work), indent=2, default=str)
