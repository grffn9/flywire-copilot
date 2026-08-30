"""Definitions for structured, actionable error payloads."""

from __future__ import annotations

import functools
import inspect
import logging
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

logger = logging.getLogger(__name__)


class CaveMcpError(Exception):
    """Base exception class for expected errors, categorized by `kind`."""

    kind = "error"

    def __init__(
        self,
        message: str,
        *,
        suggestions: list[str] | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.suggestions = suggestions or []
        self.details = details or {}

    def payload(self, query_echo: dict[str, Any] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": "error",
            "error": {
                "kind": self.kind,
                "message": self.message,
                "suggestions": self.suggestions,
            },
        }
        if self.details:
            out["error"]["details"] = self.details
        if query_echo is not None:
            out["query_echo"] = query_echo
        return out


class InputError(CaveMcpError):
    """Raised when a request contains invalid parameters like a bad ID or unknown dataset."""

    kind = "invalid_input"


class TruncationError(CaveMcpError):
    """Triggered when a query exceeds the server row limit. Requires narrowing the query rather than silently truncating or paging."""

    kind = "truncated"


class RefusalError(CaveMcpError):
    """Raised when the server refuses a query (e.g., due to cost guards or scope limits) and provides an alternative."""

    kind = "refused"


class UpstreamError(CaveMcpError):
    """Indicates an upstream failure in CAVE or the annotation mirror."""

    kind = "upstream_failure"


F = TypeVar("F", bound=Callable[..., Awaitable[dict[str, Any]]])


def tool_guard(fn: F) -> F:
    """Decorator for async tools to return structured payloads on expected errors rather than opaque FastMCP error strings."""

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        echo = _echo(fn, args, kwargs)
        try:
            return await fn(*args, **kwargs)
        except CaveMcpError as exc:
            return exc.payload(query_echo=echo)
        except Exception as exc:
            logger.exception("unexpected failure in tool %s", fn.__name__)
            return UpstreamError(
                f"Unexpected {type(exc).__name__} inside tool '{fn.__name__}': {exc}",
                suggestions=[
                    "This is a server-side bug or an upstream CAVE outage, not a problem "
                    "with your request. Retry once; if it persists, report the query_echo.",
                ],
            ).payload(query_echo=echo)

    return wrapper  # type: ignore[return-value]


def _echo(fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Reconstructs the original tool call for inclusion in query echoes."""
    try:
        bound = inspect.signature(fn).bind_partial(*args, **kwargs)
        return {"tool": fn.__name__, "arguments": dict(bound.arguments)}
    except Exception:
        return {"tool": fn.__name__}
