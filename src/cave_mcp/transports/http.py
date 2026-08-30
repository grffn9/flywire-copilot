"""HTTP wrapper: remote connections for external services.

Serves the remote MCP transport from one FastAPI app:
  - /mcp        Streamable HTTP (current MCP spec transport)
plus /healthz. TLS is either direct (--ssl-certfile/--ssl-keyfile passed to
uvicorn) or terminated at a reverse proxy in front.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mcp.server.fastmcp import FastMCP

# These hosts are always permitted to ensure localhost access isn't blocked when enabling
# DNS-rebinding protection. Modifying the SDK's default empty allowlist without these
# would inadvertently disable local connections.
LOCAL_HOSTS = ("localhost", "127.0.0.1", "[::1]", "localhost:*", "127.0.0.1:*", "[::1]:*")
LOCAL_ORIGINS = (
    "http://localhost",
    "https://localhost",
    "http://127.0.0.1",
    "https://127.0.0.1",
    "http://localhost:*",
    "https://localhost:*",
    "http://127.0.0.1:*",
    "https://127.0.0.1:*",
)


def _allowlist(defaults: tuple[str, ...], extra: list[str] | None) -> list[str]:
    """Combines default items with operator additions, maintaining order and removing duplicates."""
    return list(dict.fromkeys([*defaults, *(extra or [])]))


def build_app(
    mcp: FastMCP,
    allowed_hosts: list[str] | None = None,
    allowed_origins: list[str] | None = None,
) -> FastAPI:
    """Wrap a FastMCP server in the FastAPI app that serves the remote transport.

    DNS-rebinding protection remains active. The `allowed_hosts` and `allowed_origins` parameters
    append to the default localhost settings instead of overriding them, preserving local
    accessibility for remote deployments.
    """
    from mcp.server.transport_security import TransportSecuritySettings

    hosts = _allowlist(LOCAL_HOSTS, allowed_hosts)
    origins = _allowlist(LOCAL_ORIGINS, allowed_origins)
    mcp.settings.transport_security = TransportSecuritySettings(
        allowed_hosts=hosts,
        allowed_origins=origins,
    )
    streamable = mcp.streamable_http_app()  # routes at /mcp

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async with mcp.session_manager.run():
            yield

    app = FastAPI(title=f"{mcp.name} MCP server", lifespan=lifespan)
    # Configure CORS to match the transport allowlist. We exclude wildcard patterns
    # since they aren't valid CORS origins, relying on the Host/Origin check instead.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o for o in origins if not o.endswith(":*")],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
        expose_headers=["Mcp-Session-Id"],
    )

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        return JSONResponse(
            {"status": "ok", "server": mcp.name, "transports": {"streamable_http": "/mcp"}}
        )

    app.router.routes.extend(streamable.routes)
    return app


def run_http(
    mcp: FastMCP,
    host: str = "127.0.0.1",
    port: int = 8000,
    ssl_certfile: str | None = None,
    ssl_keyfile: str | None = None,
    allowed_hosts: list[str] | None = None,
    allowed_origins: list[str] | None = None,
) -> None:
    import uvicorn

    if bool(ssl_certfile) != bool(ssl_keyfile):
        # Prevent silent failure where providing only part of the TLS configuration
        # results in plaintext transmission without the operator realizing it.
        missing = "--ssl-keyfile" if ssl_certfile else "--ssl-certfile"
        raise SystemExit(
            f"Direct TLS needs both --ssl-certfile and --ssl-keyfile ({missing} is "
            "missing). Pass both, or pass neither and terminate TLS at a reverse proxy."
        )

    kwargs: dict[str, Any] = {}
    if ssl_certfile and ssl_keyfile:
        kwargs = {"ssl_certfile": ssl_certfile, "ssl_keyfile": ssl_keyfile}
    app = build_app(mcp, allowed_hosts=allowed_hosts, allowed_origins=allowed_origins)
    uvicorn.run(app, host=host, port=port, **kwargs)
