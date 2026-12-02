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


UNDERSTAT_READY = (PROCESSED_DIR / "understat_matches.parquet").exists()

understat_only = pytest.mark.skipif(
    not UNDERSTAT_READY, reason="run `python -m gap2glory ingest-understat` first"
)


@understat_only
def test_understat_seasons_are_well_formed():
    """Each league-season must be a complete double round-robin.

    Regression test: a calendar-based season boundary once mislabelled the
    COVID-extended 2019/20 run-in, creating phantom six-game "seasons" for
    clubs that had actually been relegated.
    """
    matches = pd.read_parquet(PROCESSED_DIR / "understat_matches.parquet")
    counts = matches.groupby(["league", "season"]).size()

    teams = (
        pd.concat(
            [
                matches[["league", "season", "home_club"]].rename(columns={"home_club": "club"}),
                matches[["league", "season", "away_club"]].rename(columns={"away_club": "club"}),
            ]
        )
        .groupby(["league", "season"])["club"]
        .nunique()
    )

    expected = teams * (teams - 1)
    # Ligue 1 2019/20 was abandoned with 279 matches played; every other
    # Big-5 campaign is complete.
    abandoned = ("fr.1", "2019-20")
    complete = counts.drop(abandoned)
    assert (complete == expected.drop(abandoned)).all(), (
        complete - expected.drop(abandoned)
    )[complete != expected.drop(abandoned)]
    assert counts.loc[abandoned] == 279

    # Ligue 1 shrank to 18 clubs in 2023/24; every other season is 20-team.
    assert teams.loc[("eng.1", "2019-20")] == 20
    assert teams.loc[("it.1", "2019-20")] == 20


@understat_only
def test_understat_expected_goals_are_physically_plausible():
    """No single match can produce hundreds of expected goals.

    Regression test: seven cells in the Kaggle archive carry values between 364
    and 983, apparently a column shift in the original scrape. One of them gave
    Tottenham 2014/15 an xGF of 915, which then propagated into the panel as
    ``xgd_pg_prev = 23.2`` and inflated the feature's standard deviation by a
    factor of five.
    """
    matches = pd.read_parquet(PROCESSED_DIR / "understat_matches.parquet")
    xg = pd.concat([matches["xg_home"], matches["xg_away"]]).dropna()

    assert xg.between(0, 10).all()
    # The largest genuine single-match figure in the archive is 6.9.
    assert xg.max() < 8
    # Dropping seven cells should not cost meaningful coverage.
    assert matches["xg_home"].notna().mean() > 0.999


PANEL_READY = (PROCESSED_DIR / "panel.parquet").exists()


@pytest.mark.skipif(not PANEL_READY, reason="run `python -m gap2glory panel` first")
def test_panel_expected_goal_differences_are_per_game():
    panel = pd.read_parquet(PROCESSED_DIR / "panel.parquet")
    observed = panel.dropna(subset=["xgd_pg"])

    assert observed["xgd_pg"].abs().max() < 3
    assert observed["xgf_pg"].between(0, 4).all()
    assert observed["xga_pg"].between(0, 4).all()


@understat_only
def test_relegated_clubs_do_not_reappear_in_the_wrong_season():
    matches = pd.read_parquet(PROCESSED_DIR / "understat_matches.parquet")
    clubs = set(matches["home_club"]) | set(matches["away_club"])
    english_2020_21 = matches[
        (matches["league"] == "eng.1") & (matches["season"] == "2020-21")
    ]
    present = set(english_2020_21["home_club"]) | set(english_2020_21["away_club"])

    # Watford and Norwich were relegated in 2019/20 and spent 2020/21 in the
    # Championship. Their presence would mean the season boundary slipped.
    assert {"watford", "norwich"}.isdisjoint(present)
    assert clubs  # the archive is non-empty


RECENT_READY = (PROCESSED_DIR / "epl_recent.parquet").exists()


@pytest.mark.skipif(not RECENT_READY, reason="run `python -m gap2glory ingest-recent` first")
def test_recent_premier_league_seasons_are_complete():
    recent = pd.read_parquet(PROCESSED_DIR / "epl_recent.parquet")
    counts = recent.groupby("season").size()
    teams = (
        pd.concat(
            [
                recent[["season", "home_club"]].rename(columns={"home_club": "club"}),
                recent[["season", "away_club"]].rename(columns={"away_club": "club"}),
            ]
        )
        .groupby("season")["club"]
        .nunique()
    )

    assert (teams == 20).all()
    # 2024/25 and 2025/26 are finished; 2026/27 is a partial snapshot.
    assert counts.loc["2024-25"] == 380
    assert counts.loc["2025-26"] == 380
    assert 0 < counts.loc["2026-27"] < 380
