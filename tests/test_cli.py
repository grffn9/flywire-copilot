"""The three console-script entry points.

These are the operator-facing half of the server and the half no MCP client
exercises, so nothing else in the suite touches them. Every test here runs
offline: the transports are stubbed out, and the only filesystem touched is
tmp_path.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cave_mcp import check_setup, setup_connections
from cave_mcp import main as main_module
from cave_mcp.config import Settings
from cave_mcp.services.connections_mirror import CACHE_BASENAME, ConnectionsMirror


@pytest.fixture
def stub_transports(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Stub both transports so main() returns instead of serving forever."""
    started: dict[str, Any] = {}
    monkeypatch.setattr(
        "cave_mcp.transports.stdio.run_stdio",
        lambda mcp: started.update(transport="stdio", mcp=mcp),
    )
    monkeypatch.setattr(
        "cave_mcp.transports.http.run_http",
        lambda mcp, **kw: started.update(transport="http", mcp=mcp, **kw),
    )
    return started


@pytest.fixture
def spy_connections(monkeypatch: pytest.MonkeyPatch) -> list[ConnectionsMirror]:
    """Record every ConnectionsMirror the process constructs."""
    built: list[ConnectionsMirror] = []
    original = ConnectionsMirror.__init__

    def spy(self: ConnectionsMirror, *args: Any, **kwargs: Any) -> None:
        built.append(self)
        original(self, *args, **kwargs)

    monkeypatch.setattr(ConnectionsMirror, "__init__", spy)
    return built


# --- cave-mcp ----------------------------------------------------------------


def test_server_and_startup_report_share_one_connections_mirror(
    tmp_path: Path,
    stub_transports: dict[str, Any],
    spy_connections: list[ConnectionsMirror],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The startup report must describe the mirror the TOOLS will use.

    Regression: main() built its own ConnectionsMirror to report on while
    create_server defaulted a second one. The HTTP branch then preloaded the
    private instance - reading several hundred megabytes into an object no tool
    call could reach, and leaving the server's own mirror cold, which is the
    exact cost the eager load exists to avoid.
    """
    captured: dict[str, Any] = {}
    real_create = main_module.__dict__.get("create_server")
    assert real_create is None, "create_server must stay a lazy import inside main()"

    from cave_mcp import server as server_module

    original_create = server_module.create_server

    def capture(settings: Settings, **kwargs: Any) -> Any:
        captured.update(kwargs)
        return original_create(settings, **kwargs)

    monkeypatch.setattr(server_module, "create_server", capture)

    main_module.main(
        ["--cache-dir", str(tmp_path / "cache"), "--export-dir", str(tmp_path / "exports")]
    )

    assert len(spy_connections) == 1, (
        f"expected one ConnectionsMirror per process, built {len(spy_connections)}"
    )
    assert captured["connections"] is spy_connections[0]
    assert stub_transports["transport"] == "stdio"


def test_http_transport_receives_the_tls_and_allowlist_arguments(
    tmp_path: Path,
    stub_transports: dict[str, Any],
) -> None:
    main_module.main(
        [
            "--transport",
            "http",
            "--host",
            "0.0.0.0",
            "--port",
            "9001",
            "--allowed-host",
            "example.edu:9001",
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )
    assert stub_transports["transport"] == "http"
    assert stub_transports["host"] == "0.0.0.0"
    assert stub_transports["port"] == 9001
    assert stub_transports["allowed_hosts"] == ["example.edu:9001"]


def test_no_connections_flag_disables_the_fast_path(
    tmp_path: Path,
    stub_transports: dict[str, Any],
    spy_connections: list[ConnectionsMirror],
) -> None:
    main_module.main(["--no-connections", "--cache-dir", str(tmp_path / "cache")])
    assert len(spy_connections) == 1
    assert spy_connections[0].is_available() is False


def test_startup_report_survives_an_unreadable_mirror(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A broken accelerator must not take down a working server."""
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / f"{CACHE_BASENAME}.parquet").write_bytes(b"not a parquet file")
    (cache / f"{CACHE_BASENAME}.meta.json").write_text(
        json.dumps({"snapshot_version": 783, "rows": 1, "columns": []}), encoding="utf-8"
    )
    settings = Settings(cache_dir=cache)
    mirror = ConnectionsMirror(settings)

    main_module._report_connections(mirror, settings, preload=True)

    assert "could not be preloaded" in caplog.text


# --- cave-mcp-connections ----------------------------------------------------


def _install_fake_cache(cache: Path) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    (cache / f"{CACHE_BASENAME}.parquet").write_bytes(b"stand-in")
    (cache / f"{CACHE_BASENAME}.meta.json").write_text(
        json.dumps(
            {
                "snapshot_version": 783,
                "rows": 2,
                "columns": ["pre_root_id"],
                "source": "test",
                "fetched_at": "2026",
            }
        ),
        encoding="utf-8",
    )


def test_remove_reports_a_locked_file_as_a_fix_not_a_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Regression: unlink() was unguarded and main() caught only CaveMcpError.

    The sharing violation the removal ORDER is written for - a cache directory
    synced by OneDrive - therefore surfaced as the traceback this command
    promises never to show.
    """
    cache = tmp_path / "cache"
    _install_fake_cache(cache)

    def refuse(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError(32, "The process cannot access the file")

    monkeypatch.setattr(Path, "unlink", refuse)

    code = setup_connections.main(["--remove", "--cache-dir", str(cache)])

    assert code == 1
    out = capsys.readouterr().out
    assert "Could not remove the connections mirror" in out
    assert "OneDrive" in out


def test_remove_deletes_meta_before_the_parquet(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    _install_fake_cache(cache)
    order: list[str] = []
    real_unlink = Path.unlink

    def record(self: Path, missing_ok: bool = False) -> None:
        order.append(self.name)
        real_unlink(self, missing_ok=missing_ok)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Path, "unlink", record)
        assert setup_connections.main(["--remove", "--cache-dir", str(cache)]) == 0

    assert order == [f"{CACHE_BASENAME}.meta.json", f"{CACHE_BASENAME}.parquet"]
    assert not ConnectionsMirror(Settings(cache_dir=cache)).is_cached()


def test_remove_is_a_no_op_when_nothing_is_installed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert setup_connections.main(["--remove", "--cache-dir", str(tmp_path)]) == 0
    assert "Nothing to remove" in capsys.readouterr().out


def test_status_reports_an_uninstalled_mirror(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert setup_connections.main(["--status", "--cache-dir", str(tmp_path)]) == 0
    assert "NOT installed" in capsys.readouterr().out


def test_status_never_raises_on_a_meta_file_missing_its_row_count(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`f'{None:,}'` is a TypeError; describe() formats rows defensively."""
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / f"{CACHE_BASENAME}.parquet").write_bytes(b"stand-in")
    (cache / f"{CACHE_BASENAME}.meta.json").write_text(
        json.dumps({"snapshot_version": 783}), encoding="utf-8"
    )

    assert setup_connections.main(["--status", "--cache-dir", str(cache)]) == 0
    assert "rows             : unknown" in capsys.readouterr().out


def test_install_refuses_to_guess_a_snapshot_version_without_a_terminal(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unstamped file is never ingested: the version IS the claim that makes
    the mirror usable, so a non-interactive run without it has to refuse."""
    monkeypatch.setattr(setup_connections, "_current_materialization", lambda s: None)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)

    code = setup_connections.main(
        ["--yes", "--file", str(tmp_path / "absent.csv"), "--cache-dir", str(tmp_path)]
    )

    assert code == 1
    assert "stdin is not a terminal" in capsys.readouterr().out


def test_install_reports_a_missing_export_file_as_a_fix(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = setup_connections.main(
        [
            "--yes",
            "--snapshot-version",
            "783",
            "--cache-dir",
            str(tmp_path),
            "--file",
            str(tmp_path / "absent.csv"),
        ]
    )

    assert code == 1
    out = capsys.readouterr().out
    assert "Could not install the connections mirror" in out
    assert "Codex" in out


# --- cave-mcp-check ----------------------------------------------------------


def test_check_python_accepts_the_running_interpreter() -> None:
    assert "Python" in check_setup.check_python()


def test_check_token_reports_a_malformed_secrets_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secrets = tmp_path / "cave-secret.json"
    secrets.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(check_setup, "SECRETS_FILE", secrets)

    with pytest.raises(check_setup.Failure) as excinfo:
        check_setup.check_token()
    assert "not valid JSON" in excinfo.value.problem


def test_check_token_reports_a_secrets_file_with_no_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secrets = tmp_path / "cave-secret.json"
    secrets.write_text(json.dumps({"other": "value"}), encoding="utf-8")
    monkeypatch.setattr(check_setup, "SECRETS_FILE", secrets)

    with pytest.raises(check_setup.Failure) as excinfo:
        check_setup.check_token()
    assert "no 'token' entry" in excinfo.value.problem


def test_check_token_never_echoes_the_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secrets = tmp_path / "cave-secret.json"
    secrets.write_text(json.dumps({"token": "sup3r-s3cret"}), encoding="utf-8")
    monkeypatch.setattr(check_setup, "SECRETS_FILE", secrets)

    assert "sup3r-s3cret" not in check_setup.check_token()


def test_check_main_skips_later_checks_after_the_first_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The report names ONE fix. A cascade of failures from a single root cause
    would bury it."""
    ran: list[str] = []

    def ok() -> str:
        ran.append("ok")
        return "fine"

    def bad() -> str:
        raise check_setup.Failure("the thing is broken", "do the fix")

    monkeypatch.setattr(check_setup, "CHECKS", (("first", ok), ("second", bad), ("third", ok)))

    assert check_setup.main() == 1
    out = capsys.readouterr().out
    assert ran == ["ok"]
    assert "skipped (fix the problem above first)" in out
    assert "do the fix" in out


def test_check_main_returns_zero_when_every_check_passes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(check_setup, "CHECKS", (("only", lambda: "fine"),))
    assert check_setup.main() == 0
    assert "Everything works" in capsys.readouterr().out


def test_check_turns_an_unexpected_exception_into_a_message(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def explode() -> str:
        raise RuntimeError("something nobody anticipated")

    monkeypatch.setattr(check_setup, "CHECKS", (("boom", explode),))

    assert check_setup.main() == 1
    out = capsys.readouterr().out
    assert "unexpected problem: RuntimeError" in out
    assert "Traceback" not in out
