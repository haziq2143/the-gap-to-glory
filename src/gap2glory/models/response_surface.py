"""What-if surfaces with a rival response, so transfers are not judged alone.

The project's original sin would be to ask "what does a +100 Elo signing do to
United's title probability?" and hold the other nineteen clubs still. That is
not a transfer question; it is a question about a league that politely declines
to react. This module builds the two-dimensional answer:

    P(title) = f(United's gain, rivals' gain)

with the rival axis applied to the clubs United actually has to beat. Applying
it to *every* other club instead is mathematically degenerate: the simulation
depends only on Elo differences, so a uniform boost to the whole league is the
same as no boost at all. That is not a bug, it is the point — only *relative*
improvement matters — and the module exposes both modes so the difference is
visible rather than asserted.

Money enters through one estimated bridge. Across 756 club-seasons, a 1.0
increase in log squad value is associated with about 75 Elo points of
in-season rating change, but the relationship is weak (R^2 = 0.07). The surface
is therefore quoted in Elo, and the euro figure is shown as a rough
equivalence, never as a promise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..simulate.monte_carlo import simulate_season


@dataclass(frozen=True)
class Elasticity:
    slope: float
    r_squared: float
    n_observations: int

    def elo_for_multiplier(self, multiplier: float) -> float:
        """Elo points associated with scaling a squad's value by ``multiplier``."""
        return self.slope * float(np.log(multiplier))

    def multiplier_for_elo(self, elo: float) -> float:
        return float(np.exp(elo / self.slope))

    def to_dict(self) -> dict:
        return {
            "slope_elo_per_log_value": float(self.slope),
            "r_squared": float(self.r_squared),
            "n_observations": int(self.n_observations),
            "elo_per_50pct_value": float(self.elo_for_multiplier(1.5)),
        }


def rival_clubs(
    team_elos: pd.Series, club: str, mode: str = "top6", size: int = 6
) -> list[str]:
    """The clubs whose response the surface models.

    ``top6`` is the realistic case: the clubs United must finish above. ``all``
    is the degenerate case, included to demonstrate that a league-wide rise
    cancels out.
    """
    if mode not in {"top6", "all"}:
        raise ValueError("mode must be 'top6' or 'all'")
    others = team_elos.drop(index=club).sort_values(ascending=False)
    if mode == "all":
        return list(others.index)
    return list(others.index[:size])


def elo_surface(
    team_elos: pd.Series,
    club: str,
    united_boosts,
    rival_boosts,
    goal_model,
    *,
    rivals: list[str],
    rival_mode: str,
    hfa: float = 60.0,
    n_sims: int = 4000,
    seed: int = 0,
    contender_ppg: float = 2.05,
    matches_per_season: int = 38,
) -> pd.DataFrame:
    """Simulate P(title) and P(band) for every (United, rival) boost pair.

    The same seed is used in every cell, so comparisons between cells are
    paired: the only thing that changes is the rating, not the luck of the draw.
    """
    threshold = contender_ppg * matches_per_season
    rows: list[dict] = []

    for united_boost in united_boosts:
        for rival_boost in rival_boosts:
            elos = team_elos.astype("float64").copy()
            elos[club] = elos[club] + float(united_boost)
            elos[rivals] = elos[rivals] + float(rival_boost)

            simulation = simulate_season(
                elos,
                goal_model,
                hfa=hfa,
                n_sims=n_sims,
                seed=seed,
                contender_ppg=contender_ppg,
            )
            points = simulation.points[:, simulation.teams.index(club)]
            summary = simulation.summary.set_index("team").loc[club]

            rows.append(
                {
                    "club": club,
                    "rival_mode": rival_mode,
                    "n_rivals": len(rivals),
                    "united_boost": float(united_boost),
                    "rival_boost": float(rival_boost),
                    "elo": float(elos[club]),
                    "p_champion": float(summary["p_champion"]),
                    "p_band": float((points >= threshold).mean()),
                    "p_top4": float(summary["p_top4"]),
                    "mean_points": float(points.mean()),
                    "ppg": float(points.mean() / matches_per_season),
                }
            )

    return pd.DataFrame(rows)


def value_elasticity(panel: pd.DataFrame, financials: pd.DataFrame) -> Elasticity:
    """Estimate Elo change per log change in squad value, within league-season.

    Demeaning inside each league-season removes the shared inflation in squad
    values, so the slope compares clubs that got relatively richer with clubs
    that did not. The fit is deliberately reported as weak: it is a bridge for
    the dashboard's axis label, not a causal estimate.
    """
    current = financials[["season", "club", "squad_value"]].rename(
        columns={"squad_value": "value_now"}
    )
    previous = financials[["season", "club", "squad_value"]].copy()
    previous["season"] = previous["season"].map(_next_season)
    previous = previous.rename(columns={"squad_value": "value_before"})

    frame = (
        panel[["season", "league", "club", "elo_start", "elo_end"]]
        .merge(current, on=["season", "club"], how="left")
        .merge(previous, on=["season", "club"], how="left")
        .dropna(subset=["value_now", "value_before"])
    )
    frame["dlog_value"] = np.log(frame["value_now"]) - np.log(frame["value_before"])
    frame["d_elo"] = frame["elo_end"] - frame["elo_start"]

    grouped = frame.groupby(["season", "league"])
    frame["dlog_within"] = frame["dlog_value"] - grouped["dlog_value"].transform("mean")
    frame["delo_within"] = frame["d_elo"] - grouped["d_elo"].transform("mean")

    slope, _ = np.polyfit(frame["dlog_within"], frame["delo_within"], 1)
    predicted = np.polyval([slope, 0.0], frame["dlog_within"])
    residual = frame["delo_within"] - predicted
    total = frame["delo_within"] - frame["delo_within"].mean()
    r_squared = 1.0 - float((residual**2).sum() / (total**2).sum())

    return Elasticity(
        slope=float(slope),
        r_squared=r_squared,
        n_observations=int(len(frame)),
    )


def surface_matrix(surface: pd.DataFrame, value: str = "p_champion") -> pd.DataFrame:
    """Pivot a long surface into a (United boost x rival boost) matrix."""
    return surface.pivot(
        index="united_boost", columns="rival_boost", values=value
    ).sort_index(ascending=False)


def _next_season(season: str) -> str:
    start = int(season[:4]) + 1
    return f"{start}-{(start + 1) % 100:02d}"
