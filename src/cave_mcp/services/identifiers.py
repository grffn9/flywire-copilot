"""Polymorphic identifiers, and the string-ID wire discipline."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any, Literal

from cave_mcp.errors import InputError

_ROOT_ID_RE = re.compile(r"^\d{10,20}$")
# A coordinate is a signed decimal; the z axis of a section-aligned volume is
# routinely negative.
_COORD = r"[+-]?(?:\d+\.?\d*|\.\d+)"
_POINT_RE = re.compile(rf"^\s*{_COORD}\s*,\s*{_COORD}\s*,\s*{_COORD}\s*$")

IdentifierKind = Literal["root_id", "point", "name"]


def parse_root_ids(ids: Sequence[str]) -> list[int]:
    """Validates and converts stringified root IDs. Fails completely if any ID is malformed."""
    if not ids:
        raise InputError(
            "root_ids is empty.",
            suggestions=[
                'Pass at least one root ID as a decimal string, e.g. "720575940624402173".'
            ],
        )
    bad: list[str] = []
    parsed: list[int] = []
    for raw in ids:
        if not isinstance(raw, str) or not _ROOT_ID_RE.match(raw.strip()):
            bad.append(repr(raw))
        else:
            parsed.append(int(raw.strip()))
    if bad:
        raise InputError(
            f"Malformed root ID(s): {', '.join(bad)}. Root IDs must be 10-20 digit "
            "decimal strings (strings, not JSON numbers - numeric JSON mangles 18-digit IDs).",
            suggestions=[
                "Re-send every ID quoted as a string.",
                "If an ID ends in several zeros it was probably already corrupted by a "
                "numeric JSON round-trip upstream; recover the exact ID from its source.",
            ],
        )
    return parsed


def format_root_ids(ids: Iterable[int]) -> list[str]:
    return [str(i) for i in ids]


def suspicious_ids(ids: Sequence[int]) -> list[str]:
    """Finds IDs that may have been subjected to unintended float64 rounding (ending in 000+)."""
    return [str(i) for i in ids if i != 0 and i % 1000 == 0]


def parse_point(raw: str, *, what: str = "point") -> list[float]:
    """Converts a coordinate string format "x,y,z" to a list of three floats.

    Provides a consistent standard for coordinate parsing across the application.
    """
    if not _POINT_RE.match(raw):
        raise InputError(
            f"{what} '{raw}' is not 'x,y,z'.",
            suggestions=[
                'Format each point as "x,y,z" (signed decimals) in the synapse '
                "table's coordinate units.",
            ],
        )
    return [float(part) for part in raw.split(",")]


def classify_identifier(raw: str) -> tuple[IdentifierKind, Any]:
    """Determines the type of a polymorphic identifier.

    Identifies if a string is a root ID, a point, or an entity name.
    """
    s = raw.strip()
    if not s:
        raise InputError(
            "identifier is empty.",
            suggestions=[
                'Pass a root ID ("720575940..."), a point "x,y,z", '
                'or a cell type name like "DNp01".'
            ],
        )
    if _ROOT_ID_RE.match(s):
        return "root_id", int(s)
    if _POINT_RE.match(s):
        return "point", parse_point(s)
    return "name", s
