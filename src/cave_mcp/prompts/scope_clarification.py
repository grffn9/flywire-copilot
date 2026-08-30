"""Provides prompts for clarifying ambiguous scope requests."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP


def register(mcp: FastMCP) -> None:
    @mcp.prompt(title="Clarify an ambiguous population request")
    def clarify_scope(request: str) -> str:
        """Use when a population request is ambiguous (a behavior or circuit
        word rather than a nomenclature term). Enumerates candidate scopes with
        counts BEFORE running expensive queries, then asks one clarifying
        question."""
        return f"""A user asked for a neuron population: "{request}"

Before running any expensive query, establish what they mean:

1. Call resolve_entity with the key term(s) from the request. It returns
   candidate (field, value, live_count) triples even when nothing matches
   exactly - never assume the first hit is the intended scope.
2. If the candidates span multiple distinct populations (different cell types,
   classes, or hierarchy levels), list them to the user with their counts and
   ask ONE clarifying question: which of these scopes do they intend, or all
   of them? Behavioral terms (e.g. "oviposition neurons") routinely fan out
   into type families plus sensory and motor periphery - users often mean a
   specific subset.
3. Only after scope is confirmed, proceed to find_neurons and downstream
   connectivity tools.
4. If nothing plausible matches, say so and show the near-misses; do not
   substitute a guess silently."""
