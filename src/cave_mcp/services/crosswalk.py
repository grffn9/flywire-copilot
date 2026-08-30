"""The cross-dataset field and value crosswalk."""

from __future__ import annotations

import copy
import functools
import json
from importlib import resources as importlib_resources
from typing import Any

_FIELD_MAP_RESOURCE = "field_map.json"


@functools.lru_cache(maxsize=1)
def _field_map_source() -> dict[str, Any]:
    data = importlib_resources.files("cave_mcp.data").joinpath(_FIELD_MAP_RESOURCE)
    parsed: dict[str, Any] = json.loads(data.read_text(encoding="utf-8"))
    return parsed


def load_field_map() -> dict[str, Any]:
    """Returns a deep copy of the parsed crosswalk mapping.

    A deep copy is necessary because callers, like the resource renderer, often mutate
    the returned structure (e.g., appending a `_families` key).
    """
    return copy.deepcopy(_field_map_source())


def map_query(
    facets: dict[str, str],
    dataset_family: str,
    field_map: dict[str, Any] | None = None,
) -> tuple[dict[str, str], list[dict[str, str]]]:
    """Converts a standard facet query into the vocabulary of a specific dataset family.

    Outputs a tuple of (mapped_query, mapping_report). The report details all
    field/value translations and explicitly flags any unmapped facets.
    """
    fm = field_map or load_field_map()
    fields: dict[str, dict[str, str]] = fm["fields"]
    values: dict[str, dict[str, dict[str, str]]] = fm["values"]

    mapped: dict[str, str] = {}
    report: list[dict[str, str]] = []
    for facet, value in facets.items():
        field_entry = fields.get(facet, {})
        target_field = field_entry.get(dataset_family, facet)
        if target_field != facet:
            report.append(
                {"kind": "field", "from": facet, "to": target_field, "family": dataset_family}
            )
        elif dataset_family not in field_entry and facet in fields:
            report.append(
                {
                    "kind": "field_unmapped",
                    "from": facet,
                    "family": dataset_family,
                    "note": "no known mapping; passed through unchanged",
                }
            )

        value_entry = values.get(facet, {}).get(value.lower(), {})
        target_value = value_entry.get(dataset_family, value)
        if target_value != value:
            report.append(
                {
                    "kind": "value",
                    "facet": facet,
                    "from": value,
                    "to": target_value,
                    "family": dataset_family,
                }
            )
        mapped[target_field] = target_value
    return mapped, report
