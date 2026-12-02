"""Checks on the rival-response surface.

The load-bearing test is the invariance one: because the simulation depends only
on Elo *differences*, a uniform boost to every rival must be exactly equivalent
to reducing United's own boost by the same amount. If that ever fails, the
surface is measuring absolute ratings rather than relative strength, and the
"rival response" story is wrong.
"""

import numpy as np
import pandas as pd
import pytest

from gap2glory.config import PROCESSED_DIR
from gap2glory.models.goal_model import GoalModel
from gap2glory.models.response_surface import (
    elo_surface,
    rival_clubs,
    surface_matrix,
    value_elasticity,
)

GOAL_MODEL = GoalModel(intercept=0.0911, slope=0.4521, total_goals=2.65)


@pytest.fixture()
def team_elos() -> pd.Series:
    clubs = ["man_united"] + [f"club_{i}" for i in range(1, 20)]
    ratings = np.linspace(1900.0, 1400.0, 20)
    return pd.Series(ratings, index=clubs)


def test_rival_clubs_are_ranked_and_exclude_the_club(team_elos):
    top = rival_clubs(team_elos, "man_united", "top6", 6)
    assert len(top) == 6
    assert "man_united" not in top
    assert team_elos[top].is_monotonic_decreasing

    everyone = rival_clubs(team_elos, "man_united", "all")
    assert len(everyone) == 19


def test_uniform_rival_response_is_a_pure_relative_shift(team_elos):
    boosts = [0.0, 100.0]
    surface = elo_surface(
        team_elos,
        "man_united",
        boosts,
        boosts,
        GOAL_MODEL,
        rivals=rival_clubs(team_elos, "man_united", "all"),
        rival_mode="all",
        n_sims=400,
        seed=7,
    )
    matrix = surface_matrix(surface, "p_champion")

    # United +100 with every rival +100 is the same league as nobody moving.
    assert matrix.loc[100.0, 100.0] == pytest.approx(matrix.loc[0.0, 0.0])


def test_top_rivals_responding_reduces_title_probability(team_elos):
    surface = elo_surface(
        team_elos,
        "man_united",
        [100.0],
        [0.0, 100.0],
        GOAL_MODEL,
        rivals=rival_clubs(team_elos, "man_united", "top6"),
        rival_mode="top6",
        n_sims=2000,
        seed=3,
    )
    matrix = surface_matrix(surface, "p_champion")

    assert matrix.loc[100.0, 100.0] < matrix.loc[100.0, 0.0]


def test_more_united_elo_never_hurts(team_elos):
    surface = elo_surface(
        team_elos,
        "man_united",
        [0.0, 50.0, 100.0, 150.0],
        [0.0],
        GOAL_MODEL,
        rivals=rival_clubs(team_elos, "man_united", "top6"),
        rival_mode="top6",
        n_sims=1500,
        seed=11,
    )
    probabilities = surface.sort_values("united_boost")["p_champion"].to_numpy()
    assert probabilities[-1] > probabilities[0]
    # Monte Carlo noise is allowed, a downward trend is not.
    assert np.all(np.diff(probabilities) >= -0.01)


def test_surface_matrix_is_boost_by_boost(team_elos):
    surface = elo_surface(
        team_elos,
        "man_united",
        [0.0, 100.0],
        [0.0, 50.0, 100.0],
        GOAL_MODEL,
        rivals=rival_clubs(team_elos, "man_united", "top6"),
        rival_mode="top6",
        n_sims=300,
        seed=1,
    )
    matrix = surface_matrix(surface, "p_band")
    assert matrix.shape == (2, 3)
    assert list(matrix.columns) == [0.0, 50.0, 100.0]


PANEL_READY = (PROCESSED_DIR / "panel.parquet").exists()
FINANCE_READY = (PROCESSED_DIR / "club_financials.parquet").exists()


@pytest.mark.skipif(
    not (PANEL_READY and FINANCE_READY),
    reason="run `python -m gap2glory panel` first",
)
def test_value_elasticity_is_positive_and_honestly_weak():
    panel = pd.read_parquet(PROCESSED_DIR / "panel.parquet")
    financials = pd.read_parquet(PROCESSED_DIR / "club_financials.parquet")

    elasticity = value_elasticity(panel, financials)
    assert elasticity.slope > 0
    assert 0 <= elasticity.r_squared < 0.5
    assert elasticity.elo_for_multiplier(1.5) > 0
    assert elasticity.multiplier_for_elo(elasticity.elo_for_multiplier(1.5)) == pytest.approx(1.5)
