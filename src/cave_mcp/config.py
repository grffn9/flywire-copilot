"""Configuration settings for the server."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from cave_mcp.errors import InputError

MIRROR_URL = (
    "https://github.com/flyconnectome/flywire_annotations/raw/main/"
    "supplemental_files/Supplemental_file1_neuron_annotations.tsv"
)


class DatasetConfig(BaseModel):
    """Constants defined for each dataset. `datastack` corresponds to the CAVE datastack name."""

    datastack: str
    synapse_table: str | None = None
    # "mirror" uses local flywire_annotations mirror; "none" disables annotation-backed tools.
    annotation_source: str = "none"
    aliases: tuple[str, ...] = ()
    # Setting to None resolves to the latest unexpired materialization.
    materialization_version: int | None = None
    # The vocabulary family used for crosswalks, e.g., "flywire", "fanc_banc", or "neuprint".
    family: str = "flywire"


def _default_datasets() -> dict[str, DatasetConfig]:
    return {
        "flywire_fafb_public": DatasetConfig(
            datastack="flywire_fafb_public",
            synapse_table="synapses_nt_v1",
            annotation_source="mirror",
            aliases=("fafb", "flywire", "fafb_public"),
        ),
        "brain_and_nerve_cord": DatasetConfig(
            datastack="brain_and_nerve_cord",
            synapse_table=None,
            annotation_source="none",
            aliases=("banc",),
            family="fanc_banc",
        ),
    }


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CAVE_MCP_", env_nested_delimiter="__")

    server_name: str = "flywire-cave"
    datasets: dict[str, DatasetConfig] = Field(default_factory=_default_datasets)

    # Reaching the materialization engine limit (~500k rows) triggers a hard error since offset paging is unsound for randomly ordered synapse rows.
    row_cap: int = 500_000

    # Default behavior: drop autapses, background id 0, and cleft_score <= 50.
    cleft_score_threshold: int = 50
    default_min_synapses: int = 5

    # Seed lists for population roll-ups are processed in chunks to stay under the row cap. Over the ack threshold, the cost must be acknowledged.
    partner_seed_chunk: int = 100
    # Transient 5xx errors should not cause a multi-query population gather to fail.
    partner_chunk_retries: int = 2
    partner_chunk_retry_backoff_seconds: float = 2.0
    partner_cost_ack_seeds: int = 1000
    max_partner_seeds: int = 5000

    # Chunk queries are strictly sequential to avoid overwhelming the materialization engine, which fails under concurrent load.

    # Represents the time for a 100-seed query (~25-35s on v783), used to gauge expected delays.
    measured_seconds_per_chunk: float = 30.0

    # Limits for traversal operations.
    hop_budget: int = 2
    hop_ceiling: int = 4
    max_frontier: int = 1000
    max_induced_nodes: int = 500

    # Limits on output size; true totals are always reported instead of silently truncating.
    default_result_limit: int = 50
    max_result_limit: int = 1000

    # Limits identifiers returned in a context window; use batching or table exports for larger populations.
    max_identifiers: int = 200

    fuzzy_score_cutoff: int = 60
    version_cache_ttl_seconds: int = 900

    # Local parquet cache of the flyconnectome/flywire_annotations mirror.
    mirror_url: str = MIRROR_URL
    cache_dir: Path = Path.home() / ".cache" / "cave-mcp"
    export_dir: Path = Path.home() / "cave-mcp-exports"

    # For small tables, rows are returned inline to support non-local clients, while large exports only return a preview and point to the file.
    export_inline_max_rows: int = 500

    # The optional connections mirror speeds up population queries but requires a pinned snapshot version to avoid mismatches.
    #
    # No default URL is provided since Codex requires authentication; users must provide their own URL or file.
    connections_enabled: bool = True
    connections_url: str | None = None
    connections_snapshot_version: int | None = None
    # Configures startup preloading and bypasses ingestion if the file already exists.
    connections_source: Path | None = None

    # Synapse bounding box half-width heuristic for point resolution.
    point_lookup_halfwidth: int = 2000

    def resolve_dataset(self, name: str) -> tuple[str, DatasetConfig]:
        """Maps a dataset name or alias to its canonical key and configuration. Raises InputError on failure."""
        needle = name.strip().lower()
        for key, cfg in self.datasets.items():
            if needle == key.lower() or needle in (a.lower() for a in cfg.aliases):
                return key, cfg
        known = sorted(self.datasets)
        aliases = {k: list(v.aliases) for k, v in self.datasets.items() if v.aliases}
        raise InputError(
            f"Unknown dataset '{name}'.",
            suggestions=[f"Known datasets: {known}", f"Accepted aliases: {aliases}"],
        )
