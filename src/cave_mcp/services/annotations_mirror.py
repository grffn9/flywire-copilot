"""Maintains a local copy of hierarchical annotations."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import threading
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from cave_mcp.config import Settings
from cave_mcp.errors import UpstreamError

logger = logging.getLogger(__name__)

# Annotation facets available for search, aligning with standardized nomenclature.
FACET_COLUMNS = (
    "cell_type",
    "hemibrain_type",
    "cell_class",
    "cell_sub_class",
    "super_class",
    "flow",
    "side",
    "nerve",
    "ito_lee_hemilineage",
    "hartenstein_hemilineage",
    "supertype",
    "top_nt",
    "status",
)

# Searches for "type" are expanded to all columns ending in _type.
TYPE_COLUMNS = ("cell_type", "hemibrain_type")

# Maps public-facing facet names to their internal column representations to ensure consistency.
FACET_ALIASES = {"morphology_group": "supertype"}


def resolve_facet(name: str) -> str:
    """Translates a public facet name to its corresponding column in the mirror."""
    return FACET_ALIASES.get(name, name)


_ROOT_COLUMN_CANDIDATES = ("root_id", "root_783", "pt_root_id")


class AnnotationMirror:
    """Initializes lazily and supports injected loaders for offline testing."""

    def __init__(
        self,
        settings: Settings,
        loader: Callable[[], pd.DataFrame] | None = None,
        version_info: dict[str, Any] | None = None,
    ) -> None:
        self._settings = settings
        self._loader = loader
        self._version = version_info
        self._df: pd.DataFrame | None = None
        self._lock = threading.RLock()
        # Caches derived views of the immutable dataframe. Uses a lock to prevent concurrent redundant computations on worker threads.
        self._value_index: dict[str, dict[str, tuple[str, int]]] = {}
        self._annotated_roots: set[int] | None = None

    # --- Data Loading ---

    def _load(self) -> pd.DataFrame:
        with self._lock:
            if self._df is not None:
                return self._df
            if self._loader is not None:
                # Passes the dataframe without copying since _normalize will handle copying safely.
                df = self._loader()
                if self._version is None:
                    self._version = {"source": "injected", "fetched_at": _now()}
            else:
                df = self._download_or_cache()
            self._df = _normalize(df)
            return self._df

    def _read_cache(self, parquet: Path, meta_path: Path) -> pd.DataFrame | None:
        """Returns the cached dataframe if valid, otherwise None. A corrupt cache triggers a fresh download rather than failing."""
        try:
            version = json.loads(meta_path.read_text(encoding="utf-8"))
            df = pd.read_parquet(parquet)
        except (OSError, ValueError) as exc:
            # Catches parsing and reading errors for both the JSON metadata and the Parquet data.
            logger.warning(
                "Annotation cache at %s is unreadable (%s); re-downloading.", parquet, exc
            )
            return None
        self._version = version
        return df

    def _download_or_cache(self) -> pd.DataFrame:
        cache_dir = self._settings.cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        parquet = cache_dir / "flywire_annotations.parquet"
        meta_path = cache_dir / "flywire_annotations.meta.json"
        if parquet.exists() and meta_path.exists():
            cached = self._read_cache(parquet, meta_path)
            if cached is not None:
                return cached

        import requests

        try:
            resp = requests.get(self._settings.mirror_url, timeout=120)
            resp.raise_for_status()
        except Exception as exc:
            raise UpstreamError(
                f"Could not download the annotation mirror from {self._settings.mirror_url}: {exc}",
                suggestions=[
                    "Check network access; the mirror is fetched once and cached as parquet.",
                    f"Or place a pre-downloaded parquet at {parquet}.",
                ],
            ) from exc
        df = pd.read_csv(io.BytesIO(resp.content), sep="\t", low_memory=False)
        meta = {
            "source": self._settings.mirror_url,
            "fetched_at": _now(),
            "sha256": hashlib.sha256(resp.content).hexdigest(),
            "rows": len(df),
        }
        # Writes the file atomically and saves metadata last. This ensures interrupted downloads are retried instead of yielding partial data.
        tmp = parquet.with_suffix(".parquet.partial")
        try:
            df.to_parquet(tmp)
            os.replace(tmp, parquet)
        finally:
            tmp.unlink(missing_ok=True)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self._version = meta
        return df

    def version(self) -> dict[str, Any]:
        self._load()
        return dict(self._version or {})

    # --- Blocking Queries ---

    @property
    def df(self) -> pd.DataFrame:
        """Provides read-only access to the loaded annotation table. Modifying this frame will invalidate dependent caches."""
        return self._load()

    def facet_columns(self) -> list[str]:
        return [c for c in FACET_COLUMNS if c in self.df.columns]

    def unique_values(self, column: str) -> pd.Series:
        """Calculates counts of non-null unique values in a specific column."""
        s = self.df[column].dropna()
        return s.value_counts()

    def value_index(self, column: str) -> dict[str, tuple[str, int]]:
        """Returns a memoized mapping of lowercased values to their original form and count, avoiding expensive repeated scans."""
        with self._lock:
            cached = self._value_index.get(column)
            if cached is None:
                cached = {
                    str(v).lower(): (str(v), int(c)) for v, c in self.unique_values(column).items()
                }
                self._value_index[column] = cached
            return cached

    def lookup_roots(self, root_ids: list[int]) -> pd.DataFrame:
        df = self.df
        return df[df["root_id"].isin(root_ids)]

    def annotated_root_set(self) -> set[int]:
        """Returns a cached set of all root IDs present in the mirror."""
        with self._lock:
            if self._annotated_roots is None:
                self._annotated_roots = set(self.df["root_id"].tolist())
            return self._annotated_roots


def json_scalar(value: Any) -> Any:
    """Converts pandas scalar values to native Python types for JSON serialization."""
    return value.item() if hasattr(value, "item") else value


def is_id_column(column: object) -> bool:
    """Root and supervoxel IDs don't fit in a float64, so they leave the server as strings."""
    name = str(column)
    return "root_id" in name or "supervoxel_id" in name


def split_annotations(row: pd.Series, columns: Iterable[str]) -> tuple[dict[str, Any], list[str]]:
    """Separates populated annotation values from null fields, tracking missing data explicitly."""
    annotations: dict[str, Any] = {}
    gaps: list[str] = []
    for col in columns:
        if col == "root_id" or col not in row.index:
            continue
        value = row[col]
        if pd.isna(value):
            gaps.append(str(col))
        else:
            annotations[str(col)] = str(value) if is_id_column(col) else json_scalar(value)
    return annotations, gaps


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Creates a normalized copy of the dataframe with a standard root_id integer column."""
    df = df.copy()
    root_col = next((c for c in _ROOT_COLUMN_CANDIDATES if c in df.columns), None)
    if root_col is None:
        raise UpstreamError(
            f"Annotation mirror has no recognizable root ID column "
            f"(looked for {_ROOT_COLUMN_CANDIDATES}; found {list(df.columns)[:20]}).",
            suggestions=["The upstream file format may have changed; inspect the TSV."],
        )
    if root_col != "root_id":
        df = df.rename(columns={root_col: "root_id"})
    df["root_id"] = pd.to_numeric(df["root_id"], errors="coerce").astype("Int64")
    df = df[df["root_id"].notna()].copy()
    df["root_id"] = df["root_id"].astype("int64")
    return df.reset_index(drop=True)


def _now() -> str:
    return datetime.now(UTC).isoformat()
