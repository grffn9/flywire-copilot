"""CLI tool for managing the optional connections mirror."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from cave_mcp.config import Settings
from cave_mcp.errors import CaveMcpError
from cave_mcp.services.connections_mirror import ConnectionsMirror, ingest

CODEX_DOWNLOADS = "https://codex.flywire.ai/api/download"
EXPORT_NAME = "Connections (Unfiltered)"

# Resource usage estimates to inform the user before installation.
APPROX_DOWNLOAD_MB = 280
APPROX_CACHE_MB = 160
APPROX_RESIDENT_MB = 500


def _log(message: str) -> None:
    print(message, flush=True)


def describe(settings: Settings) -> str:
    mirror = ConnectionsMirror(settings)
    status = mirror.status()
    if not status["cached"]:
        return (
            "Connections mirror: NOT installed.\n"
            "  Population queries (a whole cell type) are answered from CAVE, "
            "which takes minutes.\n"
            "  Run `cave-mcp-connections` to install it."
        )
    # Format rows defensively to handle older meta files that might not contain this field.
    rows = status["rows"]
    return (
        f"Connections mirror: installed.\n"
        f"  snapshot version : v{status['snapshot_version']}\n"
        f"  rows             : {f'{rows:,}' if rows else 'unknown'}\n"
        f"  columns          : {', '.join(status['columns'] or [])}\n"
        f"  ingested from    : {status['source']}\n"
        f"  ingested at      : {status['ingested_at']}\n"
        f"  cache            : {status['cache_path']}\n"
        f"  enabled          : {status['enabled']}"
    )


def _explain() -> None:
    _log(
        f"""
The connections mirror makes population questions fast.

  Without it   "top five input and output partners of Mi1" gathers ~1,584
               neurons' synapses from CAVE in ~30 chunked queries. Measured
               live against v783: on the order of ten minutes, which is longer
               than most MCP clients wait before timing out.
  With it      the same question is answered locally in well under a second.

  Cost         a ~{APPROX_DOWNLOAD_MB}MB download, kept as a ~{APPROX_CACHE_MB}MB
               local cache, and ~{APPROX_RESIDENT_MB}MB of RAM while the server
               is running.
  Caveat       it is a SNAPSHOT of one materialization. The server uses it only
               when its version matches the query's, and every answer it serves
               says so. Everything else still goes to CAVE.

The file is the "{EXPORT_NAME}" export from the Codex downloads page
({CODEX_DOWNLOADS}). Codex requires a login, so this command cannot fetch it
for you - download it first, then point this command at the file.
""".strip()
    )


def _ask(question: str, default: str = "") -> str:
    if not sys.stdin.isatty():
        raise CaveMcpError(
            "This command needs answers but stdin is not a terminal.",
            suggestions=[
                "Run it in a terminal, or pass --file, --snapshot-version "
                "and --yes to run it unattended."
            ],
        )
    suffix = f" [{default}]" if default else ""
    answer = input(f"{question}{suffix}: ").strip()
    return answer or default


def _confirm(question: str) -> bool:
    return _ask(f"{question} (y/n)", "n").lower().startswith("y")


def _current_materialization(settings: Settings) -> int | None:
    """Provides the current CAVE materialization version as a suggested default for the user."""
    try:
        from cave_mcp.services.backend import LiveCaveBackend
        from cave_mcp.services.versions import VersionService

        key, cfg = settings.resolve_dataset("flywire_fafb_public")
        service = VersionService(settings=settings, backend=LiveCaveBackend(settings))
        return service.resolve(key, cfg).materialization_version
    except Exception:
        # Purely a convenience lookup; the operator can always type the number.
        return None


def _download(url: str, into: Path) -> Path:
    import requests

    # Preserve up to two suffixes from the URL to ensure the file format is correctly identified (e.g., .csv.gz).
    target = into / ("connections_download" + "".join(Path(urlparse(url).path).suffixes[-2:]))
    _log(f"Downloading {url} ...")
    with requests.get(url, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length") or 0)
        done = 0
        with target.open("wb") as fh:
            for block in resp.iter_content(chunk_size=1024 * 1024):
                fh.write(block)
                done += len(block)
                if total:
                    print(f"\r  {done / 1e6:6.0f} / {total / 1e6:.0f} MB", end="", flush=True)
        if total:
            print()
    return target


def _resolve_file(
    args: argparse.Namespace, settings: Settings, tmp: Path
) -> tuple[Path, str | None]:
    """Resolves the source file to ingest and its associated origin label."""
    if args.file:
        return Path(args.file), None
    url = args.url or settings.connections_url
    if url:
        return _download(url, tmp), url
    if settings.connections_source:
        return Path(settings.connections_source), None
    return Path(_ask(f"Path to the downloaded '{EXPORT_NAME}' file")).expanduser(), None


def _resolve_snapshot(args: argparse.Namespace, settings: Settings) -> int:
    if args.snapshot_version is not None:
        return int(args.snapshot_version)
    if settings.connections_snapshot_version is not None:
        return int(settings.connections_snapshot_version)
    current = _current_materialization(settings)
    hint = "" if current is None else f" (CAVE currently resolves to v{current})"
    answer = _ask(
        f"Which materialization version is this export cut from?{hint}",
        "" if current is None else str(current),
    )
    if not answer.isdigit():
        raise CaveMcpError(
            f"'{answer}' is not a materialization version number.",
            suggestions=[
                "Codex states the version on the downloads page; it is the "
                "number the export was built from, e.g. 783."
            ],
        )
    return int(answer)


def _remove(settings: Settings) -> int:
    mirror = ConnectionsMirror(settings)
    # Remove meta file before parquet cache so partial deletion correctly marks cache as uninstalled.
    targets = [p for p in (mirror.meta_path, mirror.cache_path) if p.exists()]
    removed = 0
    for path in targets:
        try:
            path.unlink()
        except OSError as exc:
            # Catch OSError to provide a clean error message rather than a stack trace.
            raise CaveMcpError(
                f"Could not delete {path}: {exc}",
                suggestions=[
                    "Close anything reading the cache (a running server, an open "
                    "parquet viewer) and re-run.",
                    "If the folder is synced by OneDrive or Dropbox, pause syncing and re-run.",
                    f"Or delete the file yourself: {path}",
                ],
            ) from exc
        removed += 1
    if not removed:
        _log("Nothing to remove - no connections cache is installed.")
        return 0
    _log(f"Removed {removed} file(s). Population queries will go to CAVE again.")
    return 0


def _install(args: argparse.Namespace, settings: Settings) -> int:
    if not args.yes:
        _explain()
        _log("")
        if not _confirm("Install the connections mirror now?"):
            _log("Nothing was changed. Population queries will keep going to CAVE.")
            return 0

    snapshot = _resolve_snapshot(args, settings)
    with tempfile.TemporaryDirectory(prefix="cave-mcp-connections-") as tmpdir:
        source, label = _resolve_file(args, settings, Path(tmpdir))
        meta = ingest(settings, source, snapshot_version=snapshot, source_label=label, log=_log)
    _log("")
    _log(f"Installed {meta['rows']:,} edges (snapshot v{meta['snapshot_version']}).")
    _log("Restart the server for it to pick this up.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cave-mcp-connections",
        description="Install or remove the optional connections mirror "
        "(the population fast path for get_partners).",
    )
    parser.add_argument(
        "--file",
        default=None,
        help=f"Path to a downloaded '{EXPORT_NAME}' export (.csv, .csv.gz or .parquet).",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Download the export from this URL instead. Codex itself "
        "requires a login, so this is for sites hosting their own "
        "copy.",
    )
    parser.add_argument(
        "--snapshot-version",
        type=int,
        default=None,
        help="The materialization version the export was cut from. "
        "Required: without it the mirror is never used.",
    )
    parser.add_argument(
        "--cache-dir", default=None, help="Override where the parquet cache is written."
    )
    parser.add_argument(
        "--yes", action="store_true", help="Skip the explanation and the confirmation prompt."
    )
    parser.add_argument("--status", action="store_true", help="Report what is installed and exit.")
    parser.add_argument(
        "--remove", action="store_true", help="Delete the cache and go back to CAVE-only."
    )
    args = parser.parse_args(argv)

    settings = Settings(cache_dir=Path(args.cache_dir)) if args.cache_dir else Settings()

    # Named for the message below: "could not install" is wrong when the command
    # being run is --remove or --status.
    action = "remove" if args.remove else "read" if args.status else "install"
    try:
        if args.status:
            _log(describe(settings))
            return 0
        if args.remove:
            return _remove(settings)
        return _install(args, settings)
    except CaveMcpError as exc:
        # Same contract as cave-mcp-check: a person running a setup command is
        # shown the fix, never a traceback.
        _log(f"\nCould not {action} the connections mirror: {exc.message}")
        for suggestion in exc.suggestions:
            _log(f"  - {suggestion}")
        return 1
    except OSError as exc:
        # Backstop for the filesystem calls that are not individually wrapped
        # (the ingest write, the source-file digest). Still a fix, not a stack.
        _log(f"\nCould not {action} the connections mirror: {exc}")
        _log(f"  - Check permissions and free space for {settings.cache_dir}.")
        return 1
    except KeyboardInterrupt:
        _log("\nCancelled. Nothing was changed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
