"""The two neurotransmitter vocabularies, in one place."""

from __future__ import annotations

# Neurotransmitter probability column names from the synapse table.
NT_COLUMNS = ("gaba", "ach", "glut", "oct", "ser", "da")

# Mapping between synapse table columns and mirror top_nt values.
COLUMN_TO_MIRROR = {
    "ach": "acetylcholine",
    "glut": "glutamate",
    "gaba": "gaba",
    "oct": "octopamine",
    "ser": "serotonin",
    "da": "dopamine",
}
MIRROR_TO_COLUMN = {v: k for k, v in COLUMN_TO_MIRROR.items()}


def canonical_nt_column(value: str) -> str | None:
    """Normalizes a vocabulary term to a synapse-table column name, or returns None."""
    v = value.strip().lower()
    if v in NT_COLUMNS:
        return v
    return MIRROR_TO_COLUMN.get(v)


def canonical_nt_value(value: str) -> str:
    """Normalizes a vocabulary term to an annotation-mirror `top_nt` value.

    Unrecognized terms are passed through to allow for near-miss handling.
    """
    col = canonical_nt_column(value)
    return COLUMN_TO_MIRROR[col] if col is not None else value


def known_nt_terms() -> list[str]:
    """Provides a sorted list of all valid neurotransmitter term spellings."""
    return sorted({*NT_COLUMNS, *MIRROR_TO_COLUMN})
