"""Utility script to verify server prerequisites."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# The target datastack for checks.
DATASET = "flywire_fafb_public"
TOKEN_PAGE = "https://global.daf-apis.com/sticky_auth/settings/tokens"
SECRETS_FILE = Path.home() / ".cloudvolume" / "secrets" / "cave-secret.json"

PASS, FAIL, WARN = "[ OK ]", "[FAIL]", "[WARN]"


class Failure(Exception):
    """Represents a check failure, containing the suggested fix instead of a stack trace."""

    def __init__(self, problem: str, fix: str) -> None:
        super().__init__(problem)
        self.problem = problem
        self.fix = fix


def check_python() -> str:
    v = sys.version_info
    if (v.major, v.minor) < (3, 11):
        raise Failure(
            f"Python {v.major}.{v.minor} is too old (3.11 or newer is required).",
            "Install Python 3.12 from https://www.python.org/downloads/ and "
            "recreate the environment (see Install in the README).",
        )
    return f"Python {v.major}.{v.minor}.{v.micro}"


def check_package() -> str:
    try:
        import cave_mcp
    except ImportError as exc:
        raise Failure(
            f"The cave_mcp package is not installed in this Python ({exc}).",
            'Run:  pip install -e ".[dev]"  from inside the flywire-cave-mcp '
            "folder, with your environment activated (see Install in the README).",
        ) from exc
    return f"flywire-cave-mcp {cave_mcp.__version__} installed"


def check_token() -> str:
    if not SECRETS_FILE.exists():
        raise Failure(
            f"No CAVE token found at {SECRETS_FILE}.",
            f"Get one at {TOKEN_PAGE}, then save it (see Install in the README).",
        )
    try:
        keys = json.loads(SECRETS_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise Failure(
            f"{SECRETS_FILE} is not valid JSON ({exc}).",
            'The file should look exactly like:  {"token": "your-token-here"}',
        ) from exc
    if not keys.get("token"):
        raise Failure(
            f"{SECRETS_FILE} has no 'token' entry.",
            'The file should look exactly like:  {"token": "your-token-here"}',
        )
    # Ensure the token is not printed out.
    return f"CAVE token found ({SECRETS_FILE})"


def check_cave() -> str:
    from cave_mcp.config import Settings
    from cave_mcp.errors import CaveMcpError
    from cave_mcp.services.backend import LiveCaveBackend
    from cave_mcp.services.versions import VersionService

    settings = Settings()
    key, cfg = settings.resolve_dataset(DATASET)
    service = VersionService(settings=settings, backend=LiveCaveBackend(settings))
    try:
        stamp = service.resolve(key, cfg)
    except CaveMcpError as exc:
        raise Failure(
            f"Could not reach CAVE: {exc.message}",
            "If this mentions authentication, your token is wrong or expired - get "
            f"a new one at {TOKEN_PAGE}. Otherwise check your internet connection; "
            "CAVE may also be briefly down.",
        ) from exc
    return f"CAVE reachable - {DATASET} at materialization v{stamp.materialization_version}"


def check_mirror() -> str:
    from cave_mcp.config import Settings
    from cave_mcp.errors import CaveMcpError
    from cave_mcp.services.annotations_mirror import AnnotationMirror

    settings = Settings()
    cached = (settings.cache_dir / "flywire_annotations.parquet").exists()
    if not cached:
        print("        (first run: downloading the annotation table, ~30s)")
    try:
        mirror = AnnotationMirror(settings)
        rows = len(mirror.df)
    except CaveMcpError as exc:
        raise Failure(
            f"Could not load the neuron annotation table: {exc.message}",
            "This is a one-time download from GitHub. Check your internet "
            "connection, or a proxy/firewall blocking github.com.",
        ) from exc
    return f"Annotation table ready ({rows:,} neurons, cached in {settings.cache_dir})"


def check_query() -> str:
    import asyncio

    from cave_mcp.server import create_server

    async def run() -> dict[str, Any]:
        server = create_server()
        res: Any = await server.call_tool("find_neurons", {"dataset": DATASET, "type": "DNp01"})
        if isinstance(res, tuple):
            res = res[0]
        text = next(getattr(b, "text", "") for b in res if getattr(b, "type", "") == "text")
        payload: dict[str, Any] = json.loads(text)
        return payload

    out = asyncio.run(run())
    if out.get("status", "").startswith("error"):
        raise Failure(
            f"A test query failed: {out['error']['message']}",
            "; ".join(out["error"].get("suggestions", [])) or "See the message above.",
        )
    # An "ok_empty" result still indicates a successful pipeline execution, avoiding a KeyError traceback.
    found = out.get("result", {}).get("total_matched", 0)
    return f"Test query works - found {found} DNp01 neuron(s)"


def check_connections() -> str:
    """Informational check for the optional fast path; never fails."""
    from cave_mcp.config import Settings
    from cave_mcp.services.connections_mirror import ConnectionsMirror

    settings = Settings()
    mirror = ConnectionsMirror(settings)
    if not mirror.is_available():
        return (
            "not installed - population queries (a whole cell type) go to CAVE "
            "and take minutes.\n"
            "        Optional: run `cave-mcp-connections` to answer them locally "
            "in under a second (~280MB)."
        )
    status = mirror.status()
    # Prevent TypeError on informational checks by guarding against missing row counts.
    rows = status["rows"]
    return (
        f"installed - {f'{rows:,}' if rows else 'an unknown number of'} edges, "
        f"snapshot v{status['snapshot_version']}"
    )


CHECKS = (
    ("Python version", check_python),
    ("Server installed", check_package),
    ("CAVE token", check_token),
    ("CAVE connection", check_cave),
    ("Annotation table", check_mirror),
    ("Test query", check_query),
    ("Connections mirror", check_connections),
)


def main() -> int:
    print("Checking your flywire-cave-mcp setup...\n")
    failures: list[tuple[str, Failure]] = []
    for name, check in CHECKS:
        if failures:
            print(f"{WARN} {name:20} skipped (fix the problem above first)")
            continue
        try:
            print(f"{PASS} {name:20} {check()}")
        except Failure as exc:
            print(f"{FAIL} {name:20} {exc.problem}")
            failures.append((name, exc))
        except Exception as exc:  # avoid displaying tracebacks to users
            print(f"{FAIL} {name:20} unexpected problem: {type(exc).__name__}: {exc}")
            failures.append((name, Failure(str(exc), "Report this message as an issue.")))

    print()
    if not failures:
        print(
            "Everything works. Connect the server to your assistant using the "
            "configuration in the README, then restart the app."
        )
        return 0
    name, failure = failures[0]
    print(f"Setup is not complete - '{name}' failed.\n\nWhat to do:\n  {failure.fix}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
