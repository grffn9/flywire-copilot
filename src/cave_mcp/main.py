"""Command-line interface entry point for parsing arguments and dispatching transports."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # Lazy imports to optimize `--help` speed, while keeping type annotations available during type checking.
    from cave_mcp.config import Settings
    from cave_mcp.services.connections_mirror import ConnectionsMirror


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="cave-mcp",
        description="CAVEclient MCP server (read-only connectome tools).",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "http"),
        default="stdio",
        help="stdio for local clients (default); http serves Streamable HTTP (/mcp) remotely.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--ssl-certfile",
        default=None,
        help="Serve HTTPS directly (also requires --ssl-keyfile); "
        "otherwise terminate TLS at a reverse proxy.",
    )
    parser.add_argument("--ssl-keyfile", default=None)
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=None,
        dest="allowed_hosts",
        metavar="HOST[:PORT]",
        help="Extra Host header values to accept (repeatable), "
        "added to the localhost defaults. Required when "
        "serving behind a public hostname: DNS-rebinding "
        "protection rejects unknown Host headers with 421. "
        "A ':*' suffix matches any port.",
    )
    parser.add_argument(
        "--allowed-origin",
        action="append",
        default=None,
        dest="allowed_origins",
        metavar="ORIGIN",
        help="Extra Origin header values to accept (repeatable), added to the localhost defaults.",
    )
    parser.add_argument(
        "--cache-dir", default=None, help="Override the annotation-mirror cache directory."
    )
    parser.add_argument(
        "--export-dir", default=None, help="Override where export_table writes files."
    )
    parser.add_argument(
        "--no-connections",
        action="store_true",
        help="Ignore any installed connections mirror and answer every population query from CAVE.",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    from cave_mcp.config import Settings
    from cave_mcp.server import create_server
    from cave_mcp.services.connections_mirror import ConnectionsMirror

    overrides: dict[str, Any] = {}
    if args.cache_dir:
        overrides["cache_dir"] = Path(args.cache_dir)
    if args.export_dir:
        overrides["export_dir"] = Path(args.export_dir)
    if args.no_connections:
        overrides["connections_enabled"] = False
    settings = Settings(**overrides)
    # Instantiate a single connections mirror here to prevent duplicate memory loading in the server and HTTP preloading.
    connections = ConnectionsMirror(settings)
    mcp = create_server(settings, connections=connections)
    _report_connections(connections, settings, preload=args.transport == "http")

    if args.transport == "stdio":
        from cave_mcp.transports.stdio import run_stdio

        run_stdio(mcp)
    else:
        from cave_mcp.transports.http import run_http

        run_http(
            mcp,
            host=args.host,
            port=args.port,
            ssl_certfile=args.ssl_certfile,
            ssl_keyfile=args.ssl_keyfile,
            allowed_hosts=args.allowed_hosts,
            allowed_origins=args.allowed_origins,
        )


def _report_connections(mirror: ConnectionsMirror, settings: Settings, *, preload: bool) -> None:
    """Logs the status of the optional population fast path at startup, and preloads the frame for HTTP deployments."""
    from cave_mcp.errors import CaveMcpError

    log = logging.getLogger(__name__)
    if not mirror.is_available():
        reason = (
            "disabled by configuration" if not settings.connections_enabled else "not installed"
        )
        log.info(
            "Connections mirror %s: population queries (a whole cell type) will be "
            "gathered from CAVE, which takes minutes. Run `cave-mcp-connections` to "
            "install it (one-time, ~280MB) and answer them locally instead.",
            reason,
        )
        return

    status = mirror.status()
    log.info(
        "Connections mirror ready: %s edges, snapshot v%s (%s)",
        f"{status['rows']:,}" if status["rows"] else "?",
        status["snapshot_version"],
        status["cache_path"],
    )
    if not preload:
        return
    try:
        rows = len(mirror.edges)
    except CaveMcpError as exc:
        # A preloading failure is non-fatal since tools can fall back to CAVE.
        log.warning(
            "Connections mirror could not be preloaded (%s); population queries will use CAVE.",
            exc.message,
        )
        return
    log.info("Connections mirror preloaded (%s edges resident).", f"{rows:,}")


if __name__ == "__main__":
    main()
