"""Automatic resolution for materialization, segmentation, synapse, and annotation versions."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from cave_mcp.config import DatasetConfig, Settings
from cave_mcp.errors import UpstreamError

if TYPE_CHECKING:
    from cave_mcp.services.annotations_mirror import AnnotationMirror
    from cave_mcp.services.backend import CaveBackend


@dataclass(frozen=True)
class VersionStamp:
    dataset: str
    datastack: str
    materialization_version: int
    materialization_timestamp: str | None
    segmentation_source: str | None
    synapse_table: str | None
    annotation_source: str
    annotation_version: dict[str, Any] | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "materialization_version": self.materialization_version,
            "materialization_timestamp": self.materialization_timestamp,
            "segmentation_source": self.segmentation_source,
            "synapse_table": self.synapse_table,
            "annotation_source": self.annotation_source,
            "annotation_version": self.annotation_version,
        }


@dataclass
class VersionService:
    settings: Settings
    backend: CaveBackend
    mirror: AnnotationMirror | None = None
    _cache: dict[str, tuple[float, VersionStamp]] = field(default_factory=dict)
    # Ensure thread-safe cache access across concurrent tool calls without blocking the actual CAVE network requests.
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def resolve(self, dataset_key: str, cfg: DatasetConfig) -> VersionStamp:
        """Blocking; call from a worker thread in tools."""
        with self._lock:
            hit = self._cache.get(dataset_key)
        if hit and time.monotonic() - hit[0] < self.settings.version_cache_ttl_seconds:
            return hit[1]

        version, timestamp = self._resolve_materialization(cfg)
        try:
            info = self.backend.get_datastack_info(cfg.datastack)
            seg = info.get("segmentation_source")
        except UpstreamError:
            seg = None

        annotation_version: dict[str, Any] | None = None
        if cfg.annotation_source == "mirror" and self.mirror is not None:
            annotation_version = self.mirror.version()

        stamp = VersionStamp(
            dataset=dataset_key,
            datastack=cfg.datastack,
            materialization_version=version,
            materialization_timestamp=timestamp,
            segmentation_source=seg,
            synapse_table=cfg.synapse_table,
            annotation_source=cfg.annotation_source,
            annotation_version=annotation_version,
        )
        # Cache timestamp is recorded post-resolution to maximize the TTL lifetime.
        with self._lock:
            self._cache[dataset_key] = (time.monotonic(), stamp)
        return stamp

    def _resolve_materialization(self, cfg: DatasetConfig) -> tuple[int, str | None]:
        meta = self.backend.get_versions_metadata(cfg.datastack)
        if not meta:
            raise UpstreamError(
                f"Datastack '{cfg.datastack}' reports no materialization versions.",
                suggestions=["Check the datastack name and CAVE token permissions."],
            )
        by_version = {int(m["version"]): m for m in meta if "version" in m}
        if not by_version:
            # Handles the case where metadata rows exist but lack version numbers, avoiding an unhandled ValueError.
            raise UpstreamError(
                f"Datastack '{cfg.datastack}' returned {len(meta)} materialization "
                "metadata rows, none carrying a version number.",
                suggestions=["The materialization service may be mid-upgrade; retry once."],
            )
        if cfg.materialization_version is not None:
            pinned = by_version.get(cfg.materialization_version)
            if pinned is None:
                raise UpstreamError(
                    f"Pinned materialization version {cfg.materialization_version} does not "
                    f"exist on '{cfg.datastack}'. Available: {sorted(by_version)}.",
                    suggestions=["Update the pinned version in server settings."],
                )
            return cfg.materialization_version, _stamp_str(pinned)
        chosen = max(by_version)
        return chosen, _stamp_str(by_version[chosen])


def _stamp_str(meta: dict[str, Any]) -> str | None:
    ts = meta.get("time_stamp") or meta.get("timestamp")
    return str(ts) if ts is not None else None
