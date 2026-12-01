"""Convert an Elo gap into expected goals, then into a scoreline distribution.

The model is deliberately small:

    x     = (elo_home + HFA - elo_away) / 100      # Elo gap in "hundreds"
    sup   = a + b * x                              # expected goal difference
    total = c                                      # expected goals in the match
    lambda_home = (total + sup) / 2
    lambda_away = (total - sup) / 2

``a`` (the home baseline) and ``b`` (goals per 100 Elo) are fitted by ordinary
least squares on 20 seasons of Big-5 results, using only pre-match ratings, so
the fit is leak-free.

Limitation: home and away goals are drawn from independent Poisson
distributions. That slightly under-represents 0-0 and 1-1 scorelines relative
to a Dixon-Coles model. The bias is small (~1-2 percentage points on draws) and
is left uncorrected in v1 so that the assumptions stay auditable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GoalModel:
    intercept: float
    slope: float
    total_goals: float
    r_squared: float = float("nan")
    n_matches: int = 0

    def supremacy(self, elo_home, elo_away, hfa: float):
        """Expected (home goals - away goals) for a fixture."""
        elo_home = np.asarray(elo_home, dtype="float64")
        elo_away = np.asarray(elo_away, dtype="float64")
        return self.intercept + self.slope * (elo_home + hfa - elo_away) / 100.0

    def expected_goals(self, elo_home, elo_away, hfa: float) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(lambda_home, lambda_away)`` clipped away from zero."""
        sup = self.supremacy(elo_home, elo_away, hfa)
        lam_home = np.clip((self.total_goals + sup) / 2.0, 0.15, None)
        lam_away = np.clip((self.total_goals - sup) / 2.0, 0.15, None)
        return lam_home, lam_away

    def to_dict(self) -> dict:
        return {
            "intercept": self.intercept,
            "slope": self.slope,
            "total_goals": self.total_goals,
            "r_squared": self.r_squared,
            "n_matches": self.n_matches,
        }


def fit_goal_model(matches_with_elo: pd.DataFrame, hfa: float = 60.0) -> GoalModel:
    """Least-squares fit of goal difference on the pre-match Elo gap."""
    frame = matches_with_elo.dropna(
        subset=["elo_home_pre", "elo_away_pre", "home_goals", "away_goals"]
    )

    x = (frame["elo_home_pre"] + hfa - frame["elo_away_pre"]).to_numpy() / 100.0
    y = (frame["home_goals"] - frame["away_goals"]).to_numpy(dtype="float64")

    design = np.column_stack([np.ones_like(x), x])
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)

    fitted = design @ coefficients
    residual = y - fitted
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))

    return GoalModel(
        intercept=float(coefficients[0]),
        slope=float(coefficients[1]),
        total_goals=float((frame["home_goals"] + frame["away_goals"]).mean()),
        r_squared=1.0 - ss_res / ss_tot if ss_tot else float("nan"),
        n_matches=len(frame),
    )


def implied_probabilities(lam_home: float, lam_away: float, max_goals: int = 10) -> tuple[float, float, float]:
    """Exact home/draw/away probabilities under independent Poisson."""
    from scipy.stats import poisson

    goals = np.arange(max_goals + 1)
    home_pmf = poisson.pmf(goals, lam_home)
    away_pmf = poisson.pmf(goals, lam_away)
    grid = np.outer(home_pmf, away_pmf)

    home_win = float(np.tril(grid, -1).sum())
    draw = float(np.trace(grid))
    away_win = float(np.triu(grid, 1).sum())
    return home_win, draw, away_win
