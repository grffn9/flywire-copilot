"""Dependency container passed to tool and resource modules."""

from __future__ import annotations

from dataclasses import dataclass

from cave_mcp.config import DatasetConfig, Settings
from cave_mcp.errors import RefusalError
from cave_mcp.services.annotations_mirror import AnnotationMirror
from cave_mcp.services.backend import CaveBackend
from cave_mcp.services.connections_mirror import ConnectionsMirror
from cave_mcp.services.traversal_core import TraversalEngine
from cave_mcp.services.versions import VersionService, VersionStamp


@dataclass
class AppContext:
    settings: Settings
    backend: CaveBackend
    mirror: AnnotationMirror
    versions: VersionService
    engine: TraversalEngine
    # Population fast path object. Instantiated regardless of export ingestion
    # to avoid None checks; use `connections.is_available()` to verify readiness
    # without loading large data structures into memory.
    connections: ConnectionsMirror

    def dataset(self, name: str) -> tuple[str, DatasetConfig]:
        return self.settings.resolve_dataset(name)

    def stamp(self, key: str, cfg: DatasetConfig) -> VersionStamp:
        """Resolves versions synchronously; should be invoked from a background thread."""
        return self.versions.resolve(key, cfg)

    def min_synapses(self, requested: int | None, *, grouped: bool = False) -> int:
        """Determines the appropriate edge threshold: user-provided or server default.

        This ensures consistent resolution across tools so that the filters_applied
        metrics remain comparable. When `grouped` is True, indicating an aggregation
        rather than a per-pair query, the default threshold drops to 1. This prevents
        premature filtering that could disproportionately impact populations with
        weaker individual connections before they are summed.

        An explicitly provided `requested` value will override these defaults.
        """
        if requested is not None:
            return requested
        return 1 if grouped else self.settings.default_min_synapses

    def result_limit(self, requested: int) -> int:
        """Clamps the `requested` value to be within [1, max_result_limit].
        It is clamped instead of rejected to gracefully shape the output,
        since the true total is still included in the metadata."""
        return min(max(requested, 1), self.settings.max_result_limit)

    def cleft_threshold_overridden(self) -> bool:
        """Checks if the cleft-score default has been modified for this deployment.

        Since connections mirror counts are pre-thresholded, a modified threshold
        renders them unusable. This compares against the base field default.
        """
        default = Settings.model_fields["cleft_score_threshold"].default
        return self.settings.cleft_score_threshold != default

    def require_mirror(self, key: str, cfg: DatasetConfig) -> AnnotationMirror:
        """Returns the annotation mirror if the dataset uses it; otherwise raises an error."""
        if cfg.annotation_source != "mirror":
            raise RefusalError(
                f"Dataset '{key}' has no annotation source wired in this server version; "
                "annotation-backed queries would be guesswork.",
                suggestions=[
                    "Use dataset 'flywire_fafb_public' for annotation-backed queries.",
                    "Connectivity-only tools (get_partners, traverse_connectivity, find_paths) "
                    "may still work if the dataset has a synapse table configured.",
                ],
            )
        return self.mirror
