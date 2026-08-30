"""Tests for HTTP transport routing."""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient

from cave_mcp.transports.http import LOCAL_HOSTS, build_app, run_http


def test_http_app_routes_and_health(server) -> None:
    app = build_app(server)
    paths = {getattr(r, "path", None) for r in app.router.routes}
    assert "/mcp" in paths
    with TestClient(app) as client:
        res = client.get("/healthz")
        assert res.status_code == 200
        body = res.json()
        assert body["transports"] == {"streamable_http": "/mcp"}


def test_streamable_http_endpoint_answers_initialize(server) -> None:
    """Test that allowed-host header works as expected for remote deployments."""
    app = build_app(server, allowed_hosts=["testserver"])
    with TestClient(app) as client:
        res = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "0"},
                },
            },
            headers={
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
            },
        )
        assert res.status_code == 200


def test_allowed_hosts_extend_rather_than_replace_localhost(server) -> None:
    """Ensure custom allowed hosts add to, rather than replace, localhosts."""
    build_app(server, allowed_hosts=["cave-mcp.example.edu:8443"])
    hosts = server.settings.transport_security.allowed_hosts
    assert "cave-mcp.example.edu:8443" in hosts
    assert set(LOCAL_HOSTS) <= set(hosts)
    assert server.settings.transport_security.enable_dns_rebinding_protection


def test_local_client_still_reaches_mcp_with_a_public_host_allowlisted(server) -> None:
    app = build_app(server, allowed_hosts=["cave-mcp.example.edu:8443"])
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        res = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "0"},
                },
            },
            headers={
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
            },
        )
        assert res.status_code == 200, res.text


def test_an_unknown_host_is_still_rejected(server) -> None:
    """Verify DNS-rebinding protection is active by default."""
    app = build_app(server)
    with TestClient(app, base_url="http://evil.example.com") as client:
        res = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            headers={
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
            },
        )
        assert res.status_code == 421, res.status_code


def test_half_a_tls_config_refuses_to_serve_plaintext(server) -> None:
    """Ensure partial TLS configurations are rejected to prevent unencrypted serving."""
    with pytest.raises(SystemExit, match="ssl-keyfile"):
        run_http(server, ssl_certfile="cert.pem")
    with pytest.raises(SystemExit, match="ssl-certfile"):
        run_http(server, ssl_keyfile="key.pem")
