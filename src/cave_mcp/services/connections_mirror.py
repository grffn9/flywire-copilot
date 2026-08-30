"""Optional local mirror of the Codex aggregated connections export."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from cave_mcp.config import Settings
from cave_mcp.errors import InputError, RefusalError, UpstreamError
from cave_mcp.services.guards import empty_edges
from cave_mcp.services.traversal_core import PartnerPasses

CACHE_BASENAME = "flywire_connections"

# Column names based on the Codex export. Optional columns like `neuropil` and
# `nt_type` enable specific filters; if missing, only unfiltered queries are supported,
# and filters are properly rejected by `supports()`.
PRE_COLUMN = "pre_root_id"
POST_COLUMN = "post_root_id"
COUNT_COLUMN = "syn_count"
NEUROPIL_COLUMN = "neuropil"
NT_TYPE_COLUMN = "nt_type"

REQUIRED_COLUMNS = (PRE_COLUMN, POST_COLUMN, COUNT_COLUMN)
OPTIONAL_COLUMNS = (NEUROPIL_COLUMN, NT_TYPE_COLUMN)

# Permitted variations for root ID column names, accommodating alternative export formats.
_PRE_CANDIDATES = (PRE_COLUMN, "pre_pt_root_id", "pre")
_POST_CANDIDATES = (POST_COLUMN, "post_pt_root_id", "post")
_COUNT_CANDIDATES = (COUNT_COLUMN, "synapses", "weight")

# Maps neurotransmitter labels used by the export to standard nomenclature.
# This mapping belongs here since it is specific to the Codex file structure.
COLUMN_TO_NT_TYPE = {
    "ach": "ACH",
    "gaba": "GABA",
    "glut": "GLUT",
    "oct": "OCT",
    "ser": "SER",
    "da": "DA",
}


def _now() -> str:
    return datetime.now(UTC).isoformat()


class ConnectionsMirror:
    """Manages lazy loading. The `loader` is injectable to allow testing without filesystem access."""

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
        self._lock = threading.Lock()

    # --- cache locations ---

    @property
    def cache_path(self) -> Path:
        return self._settings.cache_dir / f"{CACHE_BASENAME}.parquet"

    @property
    def meta_path(self) -> Path:
        return self._settings.cache_dir / f"{CACHE_BASENAME}.meta.json"

    # --- availability ---

    def is_cached(self) -> bool:
        """Checks if the mirror is ready to be loaded without needing ingestion."""
        if self._loader is not None or self._df is not None:
            return True
        return self.cache_path.exists() and self.meta_path.exists()

    def is_available(self) -> bool:
        """Indicates if the fast path is a viable option.

        Designed to be low-cost, as it is queried frequently and should avoid
        triggering heavy memory loads just to confirm availability.
        """
        return bool(self._settings.connections_enabled) and self.is_cached()

    def status(self) -> dict[str, Any]:
        """Provides a summary for operators without loading the DataFrame."""
        meta = self._peek_meta()
        return {
            "enabled": bool(self._settings.connections_enabled),
            "cached": self.is_cached(),
            "loaded": self._df is not None,
            "cache_path": str(self.cache_path),
            "snapshot_version": (meta or {}).get("snapshot_version"),
            "rows": (meta or {}).get("rows"),
            "source": (meta or {}).get("source"),
            "ingested_at": (meta or {}).get("fetched_at"),
            "columns": (meta or {}).get("columns"),
        }

    def _peek_meta(self) -> dict[str, Any] | None:
        if self._version is not None:
            return self._version
        if not self.meta_path.exists():
            return None
        try:
            loaded: dict[str, Any] = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            # Treat a corrupted meta file as simply unavailable, preventing crashes.
            return None
        return loaded

    def version(self) -> dict[str, Any]:
        """Returns the metadata dictionary containing the mirror's version details."""
        self._load()
        return dict(self._version or {})

    def snapshot_version(self) -> int | None:
        """Returns the materialization version of this export, or None.

        Files lacking a version stamp are rejected by the fast path to prevent
        inconsistencies with the queried connectome version.
        """
        meta = self._peek_meta() or {}
        raw = meta.get("snapshot_version")
        return None if raw is None else int(raw)

    # --- loading ---

    @property
    def edges(self) -> pd.DataFrame:
        """Lazily-loaded edge DataFrame. Should not be modified by callers."""
        return self._load()

    def _load(self) -> pd.DataFrame:
        with self._lock:
            if self._df is not None:
                return self._df
            if self._loader is not None:
                df = normalize(self._loader().copy())
                if self._version is None:
                    self._version = {"source": "injected", "fetched_at": _now(), "rows": len(df)}
            else:
                df = self._read_cache()
            self._df = df
            return self._df

    def _read_cache(self) -> pd.DataFrame:
        if not self.is_cached():
            raise RefusalError(
                "The connections mirror is not set up on this machine, so the "
                "population fast path is unavailable.",
                suggestions=[
                    "Run `cave-mcp-connections` to enable it (one-time, ~280MB "
                    "download from the Codex downloads page).",
                    "Or re-run this query with source='cave' to gather it from "
                    "CAVE instead (slower, but always available).",
                ],
            )
        try:
            df = pd.read_parquet(self.cache_path)
        except Exception as exc:
            raise UpstreamError(
                f"Could not read the connections cache at {self.cache_path}: {exc}",
                suggestions=[
                    "Re-run `cave-mcp-connections` to rebuild the cache.",
                    "Or re-run this query with source='cave'.",
                ],
            ) from exc
        self._version = self._peek_meta()
        return df

    # --- capability check ---

    def supports(
        self,
        *,
        materialization_version: int,
        neuropil: str | None,
        nt_column: str | None,
        cleft_threshold_overridden: bool,
    ) -> str | None:
        """Returns None if the mirror can satisfy the query; otherwise returns the reason it cannot.

        The string should clearly indicate the specific reason for disqualification
        so that operators understand why the cache was bypassed.
        """
        if not self.is_available():
            return (
                "the connections mirror is not set up on this server "
                "(run `cave-mcp-connections` to enable it)"
            )
        snapshot = self.snapshot_version()
        if snapshot is None:
            return (
                "the connections cache carries no snapshot_version, so it cannot "
                "be proven to describe materialization "
                f"v{materialization_version}"
            )
        if snapshot != materialization_version:
            return (
                f"the connections snapshot is v{snapshot} but this query resolved to "
                f"materialization v{materialization_version}; answering from the "
                "snapshot would mix two versions of the connectome"
            )
        if cleft_threshold_overridden:
            return (
                "this server overrides the default cleft_score_threshold, but the "
                "export's counts were thresholded upstream and cannot be re-cut"
            )
        columns = self._peek_columns()
        if neuropil is not None and NEUROPIL_COLUMN not in columns:
            return f"the ingested export carries no '{NEUROPIL_COLUMN}' column"
        if nt_column is not None and NT_TYPE_COLUMN not in columns:
            return f"the ingested export carries no '{NT_TYPE_COLUMN}' column"
        if nt_column is not None and nt_column not in COLUMN_TO_NT_TYPE:
            return f"the export has no transmitter label for '{nt_column}'"
        return None

    def _peek_columns(self) -> tuple[str, ...]:
        if self._df is not None:
            return tuple(str(c) for c in self._df.columns)
        meta = self._peek_meta() or {}
        return tuple(meta.get("columns") or ())

    # --- the query ---

    def partner_passes(
        self,
        seeds: Sequence[int],
        direction: str,
        min_synapses: int,
        *,
        neuropil: str | None = None,
        nt_column: str | None = None,
    ) -> PartnerPasses:
        """Retrieves direct partners for the provided `seeds` matching the `TraversalEngine` output.

        This method maintains compatibility with `TraversalEngine.partner_edges` so the
        sources can be swapped. It returns aggregated edge frames per direction, counts
        all exclusions, and relies on column `isin` filtering which is fast enough without indexing.
        """
        df = self.edges
        seed_set = set(int(s) for s in seeds)
        passes: dict[str, pd.DataFrame] = {}
        excluded: dict[str, int] = {}

        def bump(key: str, value: int) -> None:
            excluded[key] = excluded.get(key, 0) + value

        for pass_dir, seed_column in (("outgoing", PRE_COLUMN), ("incoming", POST_COLUMN)):
            if direction not in (pass_dir, "both"):
                continue
            sub = df[df[seed_column].isin(seed_set)]
            sub, filter_counts = _apply_row_filters(sub, neuropil, nt_column)
            for key, value in filter_counts.items():
                bump(key, value)
            edges, agg_counts = _aggregate(sub, min_synapses)
            for key, value in agg_counts.items():
                bump(key, value)
            passes[pass_dir] = edges

        return PartnerPasses(
            passes=passes,
            filters_applied={
                "min_synapses": min_synapses,
                "autapses_removed": True,
                "background_id_0_removed": True,
                # Deliberately not an integer: the export's threshold was applied
                # before this file was written and is not a knob here. Reporting
                # the server default would claim a filter this path never ran.
                "cleft_score_threshold": None,
                "cleft_score_filtering": "applied upstream by the Codex export; "
                "not variable on this path",
            },
            excluded=excluded,
            cost={
                "seed_neurons": len(seed_set),
                "synapse_queries": 0,
                "source": "connections_mirror",
                "note": "answered from the local connections mirror; no CAVE synapse "
                "queries were issued. Counts are the export's aggregated "
                "totals, so `excluded` reports synapses removed from those "
                "totals rather than per-synapse rows fetched.",
            },
        )

    def degree(self, root_id: int) -> dict[str, int]:
        """Calculates input and output synapse and partner totals for a single neuron using the export.

        Performs a fast local groupby to bypass CAVE round-trips. Autapses and background
        segments are excluded to align with `partner_passes` behavior (equivalent to a
        min_synapses=1 result).
        """
        rid = int(root_id)
        df = self.edges
        out = df[(df[PRE_COLUMN] == rid) & (df[POST_COLUMN] != rid) & (df[POST_COLUMN] != 0)]
        inc = df[(df[POST_COLUMN] == rid) & (df[PRE_COLUMN] != rid) & (df[PRE_COLUMN] != 0)]
        return {
            "out_synapses": int(out[COUNT_COLUMN].sum()),
            "out_partners": int(out[POST_COLUMN].nunique()),
            "in_synapses": int(inc[COUNT_COLUMN].sum()),
            "in_partners": int(inc[PRE_COLUMN].nunique()),
        }


def _apply_row_filters(
    sub: pd.DataFrame, neuropil: str | None, nt_column: str | None
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Applies and tracks exclusions for neuropil or neurotransmitter filters, counting in synapses."""
    counts: dict[str, int] = {}
    if neuropil is not None:
        keep = (sub[NEUROPIL_COLUMN].astype("string").str.lower() == neuropil.lower()).fillna(False)
        counts["synapses_outside_neuropil"] = int(sub.loc[~keep, COUNT_COLUMN].sum())
        sub = sub[keep]
    if nt_column is not None:
        label = COLUMN_TO_NT_TYPE[nt_column]
        values = sub[NT_TYPE_COLUMN].astype("string")
        # An edge with no consensus label is NOT an edge of another transmitter;
        # the CAVE path counts those two separately and so must this one.
        labelled = values.notna()
        counts["synapses_without_nt_prediction"] = int(sub.loc[~labelled, COUNT_COLUMN].sum())
        sub, values = sub[labelled], values[labelled]
        keep = values.str.upper() == label
        counts["synapses_other_nt"] = int(sub.loc[~keep, COUNT_COLUMN].sum())
        sub = sub[keep]
    return sub, counts


def _aggregate(sub: pd.DataFrame, min_synapses: int) -> tuple[pd.DataFrame, dict[str, int]]:
    """Aggregates export rows into distinct edges while applying standard filter defaults."""
    counts: dict[str, int] = {}

    autapse = sub[PRE_COLUMN] == sub[POST_COLUMN]
    counts["synapses_autapse"] = int(sub.loc[autapse, COUNT_COLUMN].sum())
    sub = sub[~autapse]

    background = (sub[PRE_COLUMN] == 0) | (sub[POST_COLUMN] == 0)
    counts["synapses_background_id_0"] = int(sub.loc[background, COUNT_COLUMN].sum())
    sub = sub[~background]

    if sub.empty:
        counts["edges_below_min_synapses"] = 0
        return empty_edges(), counts

    # Connections must be aggregated across all neuropils before applying the min_synapses
    # threshold. Otherwise, connections distributed across regions could be mistakenly filtered.
    edges = sub.groupby([PRE_COLUMN, POST_COLUMN], observed=True)[COUNT_COLUMN].sum().reset_index()
    edges.columns = ["pre", "post", "syn_count"]
    keep = edges["syn_count"] >= min_synapses
    counts["edges_below_min_synapses"] = int((~keep).sum())
    edges = edges[keep].reset_index(drop=True)
    edges["pre"] = edges["pre"].astype("int64")
    edges["post"] = edges["post"].astype("int64")
    edges["syn_count"] = edges["syn_count"].astype("int64")
    return edges, counts


# --- ingest ------------------------------------------------------------------


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Transforms a raw edge export into the canonical dataframe structure, managing errors.

    Data types are strictly constrained to minimize memory overhead, given the
    massive scale of typical exports.
    """
    renames: dict[str, str] = {}
    for canonical, candidates in (
        (PRE_COLUMN, _PRE_CANDIDATES),
        (POST_COLUMN, _POST_CANDIDATES),
        (COUNT_COLUMN, _COUNT_CANDIDATES),
    ):
        found = next((c for c in candidates if c in df.columns), None)
        if found is None:
            raise InputError(
                f"The edge export has no recognizable '{canonical}' column "
                f"(looked for {list(candidates)}; found {list(df.columns)[:20]}).",
                suggestions=[
                    "Use the Codex 'Connections (Unfiltered)' export, whose columns "
                    f"are {list(REQUIRED_COLUMNS + OPTIONAL_COLUMNS)}.",
                ],
            )
        if found != canonical:
            renames[found] = canonical
    if renames:
        df = df.rename(columns=renames)

    keep = [*REQUIRED_COLUMNS, *(c for c in OPTIONAL_COLUMNS if c in df.columns)]
    df = df.loc[:, keep].copy()

    for col in (PRE_COLUMN, POST_COLUMN):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    df[COUNT_COLUMN] = pd.to_numeric(df[COUNT_COLUMN], errors="coerce").astype("Int64")
    complete = df[PRE_COLUMN].notna() & df[POST_COLUMN].notna() & df[COUNT_COLUMN].notna()
    df = df[complete].copy()
    df[PRE_COLUMN] = df[PRE_COLUMN].astype("int64")
    df[POST_COLUMN] = df[POST_COLUMN].astype("int64")
    df[COUNT_COLUMN] = df[COUNT_COLUMN].astype("int32")
    for col in OPTIONAL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype("category")
    return df.reset_index(drop=True)


def read_export(path: Path) -> pd.DataFrame:
    """Synchronously loads a large Codex edge export file from disk."""
    if not path.exists():
        raise InputError(
            f"No such file: {path}",
            suggestions=[
                "Download 'Connections (Unfiltered)' from the Codex "
                "downloads page and pass the path to that file."
            ],
        )
    try:
        if path.suffix == ".parquet":
            return pd.read_parquet(path)
        return pd.read_csv(path)
    except Exception as exc:
        raise InputError(
            f"Could not read the edge export at {path}: {exc}",
            suggestions=[
                "Expected a .csv, .csv.gz or .parquet edge list with columns "
                f"{list(REQUIRED_COLUMNS)}."
            ],
        ) from exc


def file_digest(path: Path) -> str:
    """Computes the SHA-256 hash of a file by reading it in chunks to manage memory footprint."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ingest(
    settings: Settings,
    source: Path,
    *,
    snapshot_version: int,
    source_label: str | None = None,
    log: Callable[[str], None] = lambda _msg: None,
) -> dict[str, Any]:
    """Generates the parquet cache from a source file and returns the metadata.

    The `snapshot_version` must be explicitly provided to guarantee correctness
    against a specific connectome state. `source_label` can provide a meaningful
    origin URL if the source file was downloaded to a temporary location.
    """
    log(f"Reading {source} ...")
    raw = read_export(source)
    log(f"  {len(raw):,} rows, columns {list(raw.columns)}")
    df = normalize(raw)
    dropped = len(raw) - len(df)
    if dropped:
        log(f"  dropped {dropped:,} rows with missing ids or counts")

    log("Hashing the source file ...")
    meta = {
        "source": source_label or str(source),
        "sha256": file_digest(source),
        "fetched_at": _now(),
        "rows": len(df),
        "columns": [str(c) for c in df.columns],
        "snapshot_version": int(snapshot_version),
    }

    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    parquet = settings.cache_dir / f"{CACHE_BASENAME}.parquet"
    meta_path = settings.cache_dir / f"{CACHE_BASENAME}.meta.json"

    # To ensure atomicity and consistency, metadata is generated last and serves
    # as a readiness signal. Old metadata is proactively removed before overwriting
    # to avoid scenarios where an interrupted ingestion leaves corrupted data
    # alongside valid-looking metadata from a prior run.
    meta_path.unlink(missing_ok=True)

    # File creation uses a temporary path and atomic replacement to guarantee that
    # any concurrent readers only see fully complete files, not partial writes.
    log(f"Writing {parquet} ...")
    tmp = parquet.with_suffix(".parquet.partial")
    try:
        df.to_parquet(tmp)
        os.replace(tmp, parquet)
    finally:
        tmp.unlink(missing_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
