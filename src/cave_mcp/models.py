"""Helper functions for constructing shared response envelopes."""

from __future__ import annotations

from typing import Any


def defaulted(**candidates: bool) -> list[str]:
    """Returns the names of parameters provided by the server rather than the caller, used to accurately report applied filters."""
    return [name for name, was_default in candidates.items() if was_default]


def ok_response(
    *,
    dataset: str,
    versions: dict[str, Any] | None,
    result: dict[str, Any],
    filters_applied: dict[str, Any] | None = None,
    excluded: dict[str, Any] | None = None,
    notes: list[str] | None = None,
    truncated: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generates a successful response; sets status to "ok_truncated" if results were limited, providing exact totals and the required query for all data."""
    status = "ok_truncated" if truncated else "ok"
    out: dict[str, Any] = {"status": status, "dataset": dataset, "result": result}
    if truncated is not None:
        out["truncated"] = truncated
    if versions is not None:
        out["versions"] = versions
    if filters_applied is not None:
        out["filters_applied"] = filters_applied
    if excluded is not None:
        out["excluded"] = excluded
    if notes:
        out["notes"] = notes
    return out


def empty_response(
    *,
    dataset: str,
    versions: dict[str, Any] | None,
    message: str,
    query_echo: dict[str, Any],
    suggestions: list[str],
    filters_applied: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Creates an empty response that includes the original query, applied filters, and at least one actionable suggestion instead of a bare empty result."""
    if not suggestions:
        raise ValueError("empty_response requires at least one suggestion")
    out: dict[str, Any] = {
        "status": "ok_empty",
        "dataset": dataset,
        "message": message,
        "query_echo": query_echo,
        "suggestions": suggestions,
    }
    if versions is not None:
        out["versions"] = versions
    if filters_applied is not None:
        out["filters_applied"] = filters_applied
    if result is not None:
        out["result"] = result
    return out
