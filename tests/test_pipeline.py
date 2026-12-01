import numpy as np
import pandas as pd

from gap2glory.features.elo import EloConfig, compute_elo, goal_multiplier
from gap2glory.features.standings import league_table
from gap2glory.models.goal_model import GoalModel
from gap2glory.simulate.monte_carlo import fixture_grid, simulate_season


def _synthetic_season(n_teams: int = 4, season: str = "2020-21") -> pd.DataFrame:
    """A tiny round-robin where the home side always wins 2-0."""
    rows = []
    for home in range(n_teams):
        for away in range(n_teams):
            if home == away:
                continue
            rows.append(
                {
                    "season": season,
                    "league": "test.1",
                    "date": pd.Timestamp("2020-09-01") + pd.Timedelta(days=len(rows)),
                    "home_team": f"Team {home}",
                    "away_team": f"Team {away}",
                    "home_goals": 2,
                    "away_goals": 0,
                }
            )
    return pd.DataFrame(rows)


def test_goal_multiplier_follows_elo_convention():
    assert goal_multiplier(0) == 1.0
    assert goal_multiplier(1) == 1.0
    assert goal_multiplier(2) == 1.5
    assert goal_multiplier(3) == 1.75
    assert goal_multiplier(5) == 2.0


def _lopsided_season(season: str = "2020-21") -> pd.DataFrame:
    """A mini-league where A beats everyone and C loses to everyone."""
    fixtures = [
        ("A", "B", 3, 0),
        ("B", "A", 0, 2),
        ("A", "C", 4, 0),
        ("C", "A", 0, 3),
        ("B", "C", 2, 0),
        ("C", "B", 0, 1),
    ]
    return pd.DataFrame(
        {
            "season": season,
            "league": "test.1",
            "date": [pd.Timestamp("2020-09-01") + pd.Timedelta(days=i) for i in range(len(fixtures))],
            "home_team": [f[0] for f in fixtures],
            "away_team": [f[1] for f in fixtures],
            "home_goals": [f[2] for f in fixtures],
            "away_goals": [f[3] for f in fixtures],
        }
    )


def test_elo_rewards_winners_and_is_zero_sum():
    matches = _lopsided_season()
    with_elo, snapshots = compute_elo(matches, EloConfig(k=20, hfa=60))

    final = snapshots.set_index("team")["elo_end"]
    assert final["A"] > 1500 > final["C"]
    # Every update is a symmetric transfer, so the total is conserved.
    assert abs(final.sum() - 3 * 1500) < 1e-6


def test_pre_match_elo_is_recorded_before_the_update():
    matches = _synthetic_season()
    with_elo, _ = compute_elo(matches, EloConfig(k=20, hfa=60))

    first_match = with_elo.sort_values("date").iloc[0]
    assert first_match["elo_home_pre"] == 1500.0
    assert first_match["elo_away_pre"] == 1500.0


def test_standings_apply_points_and_tiebreaks():
    matches = pd.DataFrame(
        {
            "home_team": ["A", "B", "A", "C", "B", "C"],
            "away_team": ["B", "A", "C", "A", "C", "B"],
            "home_goals": [2, 1, 0, 0, 2, 2],
            "away_goals": [0, 1, 3, 0, 1, 2],
        }
    )
    table = league_table(matches).set_index("team")

    # A: win over B, draws with B (away) and C (away), loss to C (home).
    assert table.loc["A", "played"] == 4
    assert table.loc["A", "won"] == 1
    assert table.loc["A", "drawn"] == 2
    assert table.loc["A", "lost"] == 1
    assert table.loc["A", "points"] == 5
    assert table.loc["A", "gd"] == -1

    # All three finish on five points; C tops the table on goal difference (+2).
    assert table["points"].unique().tolist() == [5]
    assert table.index[0] == "C"


def test_fixture_grid_is_a_double_round_robin():
    home_idx, away_idx = fixture_grid(20)
    assert len(home_idx) == 380
    assert not np.any(home_idx == away_idx)
    # Every ordered pair appears exactly once.
    assert len(set(zip(home_idx, away_idx))) == 380


def test_simulation_conserves_points_and_normalises_probabilities():
    teams = pd.Series({f"Team {i}": 1500.0 + 25 * i for i in range(6)})
    model = GoalModel(intercept=0.09, slope=0.45, total_goals=2.7)

    sim = simulate_season(teams, model, hfa=60, n_sims=2_000, seed=7)

    assert sim.points.shape == (2_000, 6)
    assert abs(sim.summary["p_champion"].sum() - 1.0) < 1e-9

    matches_per_team = 2 * (6 - 1)
    totals = sim.points.sum(axis=1)
    # Each match awards 2 points (draw) or 3 (decisive result).
    assert np.all(totals >= 2 * 6 * matches_per_team / 2 - 1e-6)
    assert np.all(totals <= 3 * 6 * matches_per_team / 2 + 1e-6)


def test_stronger_team_is_more_likely_to_win_the_title():
    teams = pd.Series({"Strong": 1900.0, "Mid": 1600.0, "Weak": 1400.0, "Awful": 1300.0})
    model = GoalModel(intercept=0.09, slope=0.45, total_goals=2.7)

    sim = simulate_season(teams, model, hfa=60, n_sims=4_000, seed=1)

    assert sim.summary.iloc[0]["team"] == "Strong"
    assert sim.team("Strong")["p_champion"] > 0.9
