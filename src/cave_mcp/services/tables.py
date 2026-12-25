"""Writing a result table to a file on the server host."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from cave_mcp.config import Settings
from cave_mcp.errors import InputError
from cave_mcp.services.annotations_mirror import is_id_column, json_scalar

FORMATS = ("csv", "parquet")


def check_format(format: str) -> None:
    if format not in FORMATS:
        raise InputError(
            f"Unknown format '{format}'.", suggestions=[f"Use one of {list(FORMATS)}."]
        )


def write_table(settings: Settings, df: pd.DataFrame, *, kind: str, format: str) -> Path:
    """Saves the DataFrame to disk and returns the filepath.

    Root ID columns are coerced to strings before serialization to prevent
    float64 rounding errors when opened in other software (like spreadsheets).
    """
    check_format(format)
    df = df.copy()
    for col in df.columns:
        if is_id_column(col):
            df[col] = df[col].astype("string")
    settings.export_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path = settings.export_dir / f"cave_export_{kind}_{ts}.{format}"
    if format == "csv":
        df.to_csv(path, index=False)
    else:
        df.to_parquet(path, index=False)
    return path


def column_profile(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Generates column-level summaries including fill counts, and ranges for numeric data.

    This provides critical metadata since the actual export file may be inaccessible
    to some clients. It allows clients to verify assumptions like the absence of
    annotation gaps or maximum edge weights without needing the raw file.

    Root ID columns are excluded from range calculations because they are identifiers
    and subject to precision limitations.
    """
    profile: dict[str, dict[str, Any]] = {}
    for col in df.columns:
        series = df[col]
        non_null = int(series.notna().sum())
        entry: dict[str, Any] = {"non_null": non_null, "null": int(len(series) - non_null)}
        if non_null and not is_id_column(col) and pd.api.types.is_numeric_dtype(series):
            entry["min"] = json_scalar(series.min())
            entry["max"] = json_scalar(series.max())
        profile[str(col)] = entry
    return profile


def frame_to_records(df: pd.DataFrame, limit: int | None = None) -> list[dict[str, Any]]:
    """Converts a DataFrame slice into JSON-safe dictionaries reflecting the disk structure.

    Root IDs are converted to decimal strings to avoid float64 precision issues,
    and gaps are represented as nulls. Pandas' JSON writer is used to coerce
    numpy scalars to native types for compatibility. `limit` determines preview size.
    """
    slice_ = df if limit is None else df.head(limit)
    slice_ = slice_.copy()
    for col in slice_.columns:
        if is_id_column(col):
            slice_[col] = slice_[col].astype("string")
    return json.loads(slice_.to_json(orient="records"))


def export_note() -> str:
    return (
        "The file was written on the MCP server host (this machine for a stdio "
        "setup); it is not reachable from a containerized or remote client, so "
        "prefer the inline rows in result.data when present. Cite the file with "
        "the versions block for reproducibility."
    )


def preview_note(returned: int, total: int) -> str:
    return (
        f"Too many rows to return inline ({total:,}); result.preview holds the "
        f"first {returned:,}. The complete table is only in the file at "
        "result.path - raise export_inline_max_rows or read the file to get it all."
    )
