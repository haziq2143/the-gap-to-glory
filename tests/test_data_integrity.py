"""Integration checks against the real archive.

These are skipped automatically when ``data/processed`` is empty, so a fresh
clone can run ``pytest`` before downloading anything.
"""

from pathlib import Path

import pandas as pd
import pytest

from gap2glory.config import PROCESSED_DIR
from gap2glory.features.standings import league_table

DATA_READY = (PROCESSED_DIR / "matches.parquet").exists()

pytestmark = pytest.mark.skipif(not DATA_READY, reason="run `python -m gap2glory ingest` first")


def test_premier_league_2023_24_final_table_is_exact():
    matches = pd.read_parquet(PROCESSED_DIR / "matches.parquet")
    subset = matches[(matches["season"] == "2023-24") & (matches["league"] == "eng.1")]
    table = league_table(subset).set_index("team")

    assert len(table) == 20
    assert len(subset) == 380
    assert table.loc["Man City", "points"] == 91
    assert table.loc["Arsenal", "points"] == 89
    assert table.loc["Sheffield United", "points"] == 16


def test_bundesliga_season_has_eighteen_teams():
    matches = pd.read_parquet(PROCESSED_DIR / "matches.parquet")
    subset = matches[(matches["season"] == "2023-24") & (matches["league"] == "de.1")]

    assert len(subset) == 306
    assert len(league_table(subset)) == 18
