"""Checks on the modelling panel and the Transfermarkt join.

The tests that matter here are the ones that catch *silent* errors: a club
mapped to the wrong identity, or a feature that accidentally contains
information from the season it is supposed to predict.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gap2glory.config import PROCESSED_DIR
from gap2glory.features.panel import FEATURES, _next_season, feature_matrix

PANEL_READY = (PROCESSED_DIR / "panel.parquet").exists()
FINANCE_READY = (PROCESSED_DIR / "club_financials.parquet").exists()


def test_next_season_rolls_the_century():
    assert _next_season("2015-16") == "2016-17"
    assert _next_season("2099-00") == "2100-01"


@pytest.mark.skipif(not FINANCE_READY, reason="run `python -m gap2glory ingest-transfermarkt`")
def test_club_map_is_one_to_one_within_each_league_season():
    mapping = pd.read_parquet(PROCESSED_DIR / "tm_club_map.parquet")

    per_season = mapping.groupby(["league", "season"])
    assert not per_season["club"].apply(lambda s: s.duplicated().any()).any()
    assert not per_season["tm_club_id"].apply(lambda s: s.duplicated().any()).any()
    # A 20-team league should map 20 clubs; allow 18 for the Bundesliga.
    sizes = per_season.size()
    assert sizes.between(18, 20).all()


@pytest.mark.skipif(not FINANCE_READY, reason="run `python -m gap2glory ingest-transfermarkt`")
def test_squad_values_are_positive_and_plausible():
    finance = pd.read_parquet(PROCESSED_DIR / "club_financials.parquet").dropna(
        subset=["squad_value"]
    )
    assert finance["squad_value"].gt(0).all()
    # No club-season should be worth less than a single player, or more than
    # the entire league put together.
    assert finance["squad_value"].min() > 5e6
    assert finance["squad_value"].max() < 2e9
    # The richest club in a league can be an order of magnitude above the
    # median (Real Madrid 2014/15 was 11.5x), so the bound is deliberately wide.
    assert finance["squad_value_rel"].between(0.02, 20).all()


@pytest.mark.skipif(not FINANCE_READY, reason="run `python -m gap2glory ingest-transfermarkt`")
def test_thin_valued_squads_are_discarded_not_summed():
    finance = pd.read_parquet(PROCESSED_DIR / "club_financials.parquet")
    usable = finance.dropna(subset=["squad_value"])
    # Three 2014/15 club-seasons have almost no valuation history; they must be
    # null rather than silently understated.
    assert usable["squad_size"].min() >= 15


@pytest.mark.skipif(not PANEL_READY, reason="run `python -m gap2glory panel` first")
def test_panel_has_one_row_per_club_season():
    panel = pd.read_parquet(PROCESSED_DIR / "panel.parquet")
    assert not panel.duplicated(["season", "league", "club"]).any()
    assert panel["season"].nunique() == 9
    assert set(FEATURES).issubset(panel.columns)


@pytest.mark.skipif(
    not (PANEL_READY and FINANCE_READY),
    reason="run `python -m gap2glory panel` first",
)
def test_market_features_are_lagged_not_contemporaneous():
    """A row for season N must carry season N-1's valuation."""
    panel = pd.read_parquet(PROCESSED_DIR / "panel.parquet")
    finance = pd.read_parquet(PROCESSED_DIR / "club_financials.parquet")
    by_season = finance.set_index(["season", "club"])["squad_value_rel"]

    sample = panel.dropna(subset=["squad_value_rel_prev"])
    for row in sample.sample(min(200, len(sample)), random_state=0).itertuples():
        previous = by_season.loc[(_previous(row.season), row.club)]
        assert np.isclose(row.squad_value_rel_prev, previous)


@pytest.mark.skipif(not PANEL_READY, reason="run `python -m gap2glory panel` first")
def test_promoted_clubs_have_no_prior_season():
    panel = pd.read_parquet(PROCESSED_DIR / "panel.parquet")
    promoted = panel[panel["promoted"] == 1]
    assert promoted["ppg_prev"].isna().all()
    assert promoted["elo_start"].notna().all()


@pytest.mark.skipif(not PANEL_READY, reason="run `python -m gap2glory panel` first")
def test_feature_matrix_is_numeric_and_complete():
    panel = pd.read_parquet(PROCESSED_DIR / "panel.parquet")
    matrix = feature_matrix(panel)
    assert list(matrix.columns) == FEATURES

    # The rating never depends on history, so it must always be present.
    assert matrix["elo_start"].notna().all()

    # A club with no previous season is promoted, and only promoted clubs can
    # lack the previous-season features.
    promoted = panel["promoted"].to_numpy().astype(bool)
    for column in ("ppg_prev", "gd_pg_prev", "xgf_pg_prev", "position_prev"):
        assert np.array_equal(matrix[column].isna().to_numpy(), promoted)

    # Market value is missing for promoted clubs, plus a few 2014/15 squads
    # with too little valuation history to be trusted.
    market_missing = int(matrix["squad_value_rel_prev"].isna().sum())
    assert market_missing <= int(panel["promoted"].sum()) + 5

    # `delta_ppg` needs two seasons of history, so it is missing for clubs that
    # had no top-flight campaign two years earlier.
    assert matrix["delta_ppg"].notna().mean() > 0.75


def _previous(season: str) -> str:
    start = int(season[:4]) - 1
    return f"{start}-{(start + 1) % 100:02d}"


LIVE_READY = (PROCESSED_DIR / "panel_live.parquet").exists()


@pytest.mark.skipif(not LIVE_READY, reason="run `python -m gap2glory panel --live` first")
def test_live_panel_extends_the_training_panel_without_changing_it():
    train = pd.read_parquet(PROCESSED_DIR / "panel.parquet")
    live = pd.read_parquet(PROCESSED_DIR / "panel_live.parquet")

    assert set(train["season"]).issubset(set(live["season"]))
    assert live["season"].max() > train["season"].max()
    # The historical rows must be identical: the forward test is only credible
    # if the live panel did not quietly rebuild history differently.
    shared = live[live["season"].isin(train["season"])]
    left = train.sort_values(["season", "league", "club"]).reset_index(drop=True)
    right = shared.sort_values(["season", "league", "club"]).reset_index(drop=True)
    assert len(left) == len(right)
    assert np.allclose(left["elo_start"], right["elo_start"])
    assert np.array_equal(left["is_contender"], right["is_contender"])
