"""CaveBackend protocol + the live caveclient Facade."""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any, Protocol, TypeVar

import anyio.to_thread
import pandas as pd

from cave_mcp.config import Settings
from cave_mcp.errors import UpstreamError

T = TypeVar("T")


async def to_thread(fn: Callable[[], T]) -> T:
    """Execute synchronous backend operations in a separate thread to avoid blocking the async event loop."""
    return await anyio.to_thread.run_sync(fn)


class CaveBackend(Protocol):
    """Read-only interface for CAVE operations, keyed by datastack name.
    Kept minimal to simplify alternative implementations and test doubles.
    """

    # --- info ---
    def get_datastack_info(self, datastack: str) -> dict[str, Any]: ...

    # --- materialization ---
    def get_versions_metadata(self, datastack: str) -> list[dict[str, Any]]: ...
    def get_tables(self, datastack: str, version: int | None) -> list[str]: ...
    def get_table_metadata(self, datastack: str, table: str) -> dict[str, Any]: ...
    def synapse_query(
        self,
        datastack: str,
        synapse_table: str,
        *,
        pre_ids: Sequence[int] | None = None,
        post_ids: Sequence[int] | None = None,
        bounding_box: Sequence[Sequence[float]] | None = None,
        version: int | None = None,
    ) -> pd.DataFrame: ...

    # --- chunked graph ---
    def is_latest_roots(self, datastack: str, root_ids: Sequence[int]) -> list[bool]: ...
    def suggest_latest_roots(self, datastack: str, root_id: int) -> list[int]: ...
    def get_root_timestamps(self, datastack: str, root_ids: Sequence[int]) -> list[str]: ...
    def get_roots(self, datastack: str, supervoxel_ids: Sequence[int]) -> list[int]: ...

    # --- state (neuroglancer) ---
    def upload_state(self, datastack: str, state: dict[str, Any]) -> int: ...
    def build_neuroglancer_url(self, datastack: str, state_id: int) -> str: ...


class LiveCaveBackend:
    """Lazily instantiates and manages CAVEclient instances per datastack."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._clients: dict[str, Any] = {}
        # Lock to ensure client initialization is thread-safe, avoiding redundant
        # auth handshakes and network overhead from concurrent requests.
        self._clients_lock = threading.Lock()

    def _client(self, datastack: str) -> Any:
        # Initialize within the lock to guarantee single instantiation per datastack.
        with self._clients_lock:
            if datastack not in self._clients:
                try:
                    from caveclient import CAVEclient

                    self._clients[datastack] = CAVEclient(datastack)
                except Exception as exc:
                    raise UpstreamError(
                        f"Could not initialize a CAVE client for datastack '{datastack}': {exc}",
                        suggestions=[
                            "Check that a CAVE token is configured (~/.cloudvolume/secrets "
                            "or client.auth.save_token) and that the datastack name is "
                            "correct.",
                        ],
                    ) from exc
            return self._clients[datastack]

    def _wrap(self, what: str, fn: Callable[[], T]) -> T:
        try:
            return fn()
        except UpstreamError:
            raise
        except Exception as exc:
            raise UpstreamError(
                f"CAVE call failed ({what}): {type(exc).__name__}: {exc}",
                suggestions=[
                    "If this is an HTTP 5xx or timeout, retry once.",
                    "If it mentions authentication, refresh the CAVE token.",
                ],
            ) from exc

    # --- info ---
    def get_datastack_info(self, datastack: str) -> dict[str, Any]:
        return self._wrap(
            "info.get_datastack_info",
            lambda: dict(self._client(datastack).info.get_datastack_info()),
        )

    # --- materialization ---
    def get_versions_metadata(self, datastack: str) -> list[dict[str, Any]]:
        return self._wrap(
            "materialize.get_versions_metadata",
            lambda: list(self._client(datastack).materialize.get_versions_metadata()),
        )

    def get_tables(self, datastack: str, version: int | None) -> list[str]:
        return self._wrap(
            "materialize.get_tables",
            lambda: list(self._client(datastack).materialize.get_tables(version=version)),
        )

    def get_table_metadata(self, datastack: str, table: str) -> dict[str, Any]:
        return self._wrap(
            "materialize.get_table_metadata",
            lambda: dict(self._client(datastack).materialize.get_table_metadata(table)),
        )

    def synapse_query(
        self,
        datastack: str,
        synapse_table: str,
        *,
        pre_ids: Sequence[int] | None = None,
        post_ids: Sequence[int] | None = None,
        bounding_box: Sequence[Sequence[float]] | None = None,
        version: int | None = None,
    ) -> pd.DataFrame:
        fn = functools.partial(
            self._client(datastack).materialize.synapse_query,
            pre_ids=list(pre_ids) if pre_ids is not None else None,
            post_ids=list(post_ids) if post_ids is not None else None,
            bounding_box=bounding_box,
            synapse_table=synapse_table,
            # Ensure raw synapses are returned; filtering is applied in guards.py
            # so that excluded counts can be tracked.
            remove_autapses=False,
            materialization_version=version,
        )
        return self._wrap(f"materialize.synapse_query({synapse_table})", fn)

    # --- chunked graph ---
    def is_latest_roots(self, datastack: str, root_ids: Sequence[int]) -> list[bool]:
        return self._wrap(
            "chunkedgraph.is_latest_roots",
            lambda: [
                bool(b)
                for b in self._client(datastack).chunkedgraph.is_latest_roots(list(root_ids))
            ],
        )

    def suggest_latest_roots(self, datastack: str, root_id: int) -> list[int]:
        def call() -> list[int]:
            out = self._client(datastack).chunkedgraph.suggest_latest_roots(root_id)
            if out is None:
                return []
            try:
                return [int(x) for x in out]
            except TypeError:
                return [int(out)]

        return self._wrap("chunkedgraph.suggest_latest_roots", call)

    def get_root_timestamps(self, datastack: str, root_ids: Sequence[int]) -> list[str]:
        def call() -> list[str]:
            stamps = self._client(datastack).chunkedgraph.get_root_timestamps(list(root_ids))
            return [t.isoformat() if isinstance(t, datetime) else str(t) for t in stamps]

        return self._wrap("chunkedgraph.get_root_timestamps", call)

    def get_roots(self, datastack: str, supervoxel_ids: Sequence[int]) -> list[int]:
        return self._wrap(
            "chunkedgraph.get_roots",
            lambda: [
                int(r) for r in self._client(datastack).chunkedgraph.get_roots(list(supervoxel_ids))
            ],
        )

    # --- state ---
    def upload_state(self, datastack: str, state: dict[str, Any]) -> int:
        return self._wrap(
            "state.upload_state_json",
            lambda: int(self._client(datastack).state.upload_state_json(state)),
        )

    def build_neuroglancer_url(self, datastack: str, state_id: int) -> str:
        def call() -> str:
            client = self._client(datastack)
            try:
                ngl = client.info.viewer_site()
            except Exception:
                ngl = "https://neuroglancer-demo.appspot.com"
            return str(client.state.build_neuroglancer_url(state_id, ngl_url=ngl))

        return self._wrap("state.build_neuroglancer_url", call)
