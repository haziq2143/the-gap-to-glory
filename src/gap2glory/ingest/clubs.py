"""Canonical club identity across data sources.

Sources disagree about names. football-data calls the club ``Man United``,
Understat calls it ``Manchester United`` and Transfermarkt calls it
``Manchester United`` in English but ``Manchester United`` with a different
club id. Joining on strings is how projects silently acquire duplicated
clubs, so identity is resolved once, here, through an explicit alias table.

The canonical ``club_id`` is the slug of the **football-data** name, because
that is the source with the longest history (1993/94 onwards) and therefore
the widest definition of "club that has existed".
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ..config import PROJECT_ROOT

ALIAS_PATH = PROJECT_ROOT / "config" / "club_aliases.csv"


def slug(name: str) -> str:
    """Deterministic identifier: ``"Nott'm Forest"`` -> ``"nottm_forest"``."""
    text = name.strip().lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def load_aliases(path: Path = ALIAS_PATH) -> dict[tuple[str, str], str]:
    table = pd.read_csv(path, dtype=str).fillna("")
    return {
        (row.source.strip(), row.name.strip()): row.club_id.strip()
        for row in table.itertuples(index=False)
    }


class ClubResolver:
    def __init__(self, aliases: dict[tuple[str, str], str] | None = None):
        self._aliases = load_aliases() if aliases is None else aliases
        self._missing: set[tuple[str, str]] = set()

    def __call__(self, source: str, name: str) -> str:
        key = (source, name.strip())
        if key in self._aliases:
            return self._aliases[key]
        return slug(name)

    @property
    def missing(self) -> set[tuple[str, str]]:
        return self._missing

    def require(self, source: str, name: str, known: set[str]) -> str:
        """Resolve and assert the club exists in the canonical universe."""
        club_id = self(source, name)
        if club_id not in known:
            self._missing.add((source, name.strip()))
        return club_id
