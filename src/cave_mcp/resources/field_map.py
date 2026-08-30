"""Maps fields and values across different datasets."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from cave_mcp.services.crosswalk import load_field_map

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

    from cave_mcp.services.app_context import AppContext


def register(mcp: FastMCP, app: AppContext) -> None:
    @mcp.resource("cave://field-map")
    def field_map() -> str:
        """The curated crosswalk between dataset vocabularies (FlyWire
        super_class vs neuPrint/FANC/BANC class, value normalizations like
        'descending' vs 'descending neuron'). compare_datasets applies and
        reports these mappings; consult this to understand or extend them."""
        data = load_field_map()
        data["_families"] = {key: cfg.family for key, cfg in app.settings.datasets.items()}
        return json.dumps(data, indent=2)
