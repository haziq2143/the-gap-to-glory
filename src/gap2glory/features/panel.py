"""The modelling panel: one row per club-season, with leak-free features.

Design rules
------------
1. **Everything is lagged.** A row for season *N* may only use information
   known before *N* kicked off. xG and market value are end-of-season
   snapshots, so using them to explain the same season would be leakage.
2. **Everything is league-relative.** A point is not worth the same in Ligue 1
   and the Premier League, so the target is a percentile inside the
   league-season, and the contention label is points-per-game based.
3. **Promoted clubs keep their missing values.** Roughly three clubs per
   league-season arrive without top-flight history. Rather than impute a
   guess, their lag features stay null and a ``promoted`` flag is set;
   XGBoost handles missingness natively.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .elo import EloConfig, compute_elo

CONTENDER_PPG = 2.05

FEATURES = [
    "elo_start",
    "ppg_prev",
    "gd_pg_prev",
    "position_prev",
    "delta_ppg",
    "promoted",
    "xgf_pg_prev",
    "xga_pg_prev",
    "xgd_pg_prev",
    "squad_value_rel_prev",
    "squad_value_log_prev",
]


def unify_matches(burn_in: pd.DataFrame, understat: pd.DataFrame) -> pd.DataFrame:
    """Stitch the two archives into one continuous match history.

    football-data covers 1993/94 -- 2023/24 and is used up to 2013/14 for
    Elo burn-in only. From 2014/15 the Understat archive takes over because it
    carries expected goals. The overlap (2014/15 -- 2023/24) is resolved in
    Understat's favour, exactly once, so no fixture is counted twice.
    """
    from ..ingest.clubs import ClubResolver

    resolver = ClubResolver()

    early = burn_in[burn_in["season"] <= "2013-14"].copy()
    early["home_club"] = [resolver("footballdata", n) for n in early["home_team"]]
    early["away_club"] = [resolver("footballdata", n) for n in early["away_team"]]
    early["xg_home"] = np.nan
    early["xg_away"] = np.nan

    columns = [
        "season",
        "league",
        "date",
        "home_club",
        "away_club",
        "home_goals",
        "away_goals",
        "xg_home",
        "xg_away",
    ]
    unified = pd.concat([early[columns], understat[columns]], ignore_index=True)
    return unified.sort_values(["season", "league", "date"]).reset_index(drop=True)


def season_aggregates(matches: pd.DataFrame) -> pd.DataFrame:
    """Per club-season totals, including expected goals."""
    home = pd.DataFrame(
        {
            "season": matches["season"],
            "league": matches["league"],
            "club": matches["home_club"],
            "gf": matches["home_goals"],
            "ga": matches["away_goals"],
            "xgf": matches["xg_home"],
            "xga": matches["xg_away"],
            "won": (matches["home_goals"] > matches["away_goals"]).astype(int),
            "drawn": (matches["home_goals"] == matches["away_goals"]).astype(int),
        }
    )
    away = pd.DataFrame(
        {
            "season": matches["season"],
            "league": matches["league"],
            "club": matches["away_club"],
            "gf": matches["away_goals"],
            "ga": matches["home_goals"],
            "xgf": matches["xg_away"],
            "xga": matches["xg_home"],
            "won": (matches["away_goals"] > matches["home_goals"]).astype(int),
            "drawn": (matches["home_goals"] == matches["away_goals"]).astype(int),
        }
    )

    long = pd.concat([home, away], ignore_index=True)
    long["xg_observed"] = long["xgf"].notna().astype(int)
    totals = (
        long.groupby(["season", "league", "club"], as_index=False)
        .agg(
            played=("gf", "size"),
            gf=("gf", "sum"),
            ga=("ga", "sum"),
            xgf=("xgf", "sum"),
            xga=("xga", "sum"),
            xg_observed=("xg_observed", "sum"),
            won=("won", "sum"),
            drawn=("drawn", "sum"),
        )
        .reset_index(drop=True)
    )

    totals["lost"] = totals["played"] - totals["won"] - totals["drawn"]
    totals["points"] = 3 * totals["won"] + totals["drawn"]
    totals["gd"] = totals["gf"] - totals["ga"]
    totals["xgd"] = totals["xgf"] - totals["xga"]

    # Points per game, so an 18-team Bundesliga season is comparable to a
    # 20-team Premier League season.
    totals["ppg"] = totals["points"] / totals["played"]
    totals["gd_pg"] = totals["gd"] / totals["played"]

    # Divide xG by the number of *valid* observations, not matches played. A
    # handful of fixtures carry a corrupt xG cell (see ingest/understat.py);
    # those are dropped, so dividing by 38 would quietly shave a goal off the
    # season average. For every other club the two denominators are equal.
    xg_games = totals["xg_observed"].where(totals["xg_observed"] > 0)
    totals["xgf_pg"] = totals["xgf"] / xg_games
    totals["xga_pg"] = totals["xga"] / xg_games
    totals["xgd_pg"] = totals["xgd"] / xg_games

    totals = totals.sort_values(
        ["season", "league", "points", "gd", "gf"], ascending=[True, True, False, False, False]
    )
    totals["position"] = totals.groupby(["season", "league"]).cumcount() + 1
    totals["points_pct"] = totals.groupby(["season", "league"])["points"].rank(pct=True)
    totals["is_contender"] = (totals["ppg"] >= CONTENDER_PPG).astype(int)
    return totals.reset_index(drop=True)


def build_panel(
    burn_in: pd.DataFrame,
    understat: pd.DataFrame,
    elo_config: EloConfig | None = None,
    financials: pd.DataFrame | None = None,
    recent: pd.DataFrame | None = None,
    first_season: str = "2015-16",
    last_season: str = "2023-24",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return ``(panel, aggregates, matches_with_elo)``.

    ``panel`` has one row per club-season: features are strictly lagged, targets
    are from the season itself. By default it stops at 2023/24, the end of the
    Understat snapshot. Passing ``recent`` (Premier League 2024/25 onwards) and
    a later ``last_season`` produces the live panel used for the forward test.
    """
    unified = unify_matches(burn_in, understat)
    if recent is not None and not recent.empty:
        extra = recent[unified.columns]
        unified = pd.concat([unified, extra], ignore_index=True)
        unified = unified.sort_values(["season", "league", "date"]).reset_index(drop=True)
    with_elo, snapshots = compute_elo(
        unified.rename(columns={"home_club": "home_team", "away_club": "away_team"}),
        elo_config,
    )
    with_elo = with_elo.rename(columns={"home_team": "home_club", "away_team": "away_club"})

    aggregates = season_aggregates(unified)

    entering = snapshots.rename(columns={"team": "club"})[
        ["season", "league", "club", "elo_start", "elo_end"]
    ]

    current = aggregates.merge(entering, on=["season", "league", "club"], how="left")

    previous = current[
        ["season", "league", "club", "ppg", "gd_pg", "xgf_pg", "xga_pg", "xgd_pg", "position"]
    ].copy()
    previous["season"] = previous["season"].map(_next_season)
    previous = previous.rename(
        columns={
            "ppg": "ppg_prev",
            "gd_pg": "gd_pg_prev",
            "xgf_pg": "xgf_pg_prev",
            "xga_pg": "xga_pg_prev",
            "xgd_pg": "xgd_pg_prev",
            "position": "position_prev",
        }
    )

    two_back = current[["season", "league", "club", "ppg"]].copy()
    two_back["season"] = two_back["season"].map(lambda s: _next_season(_next_season(s)))
    two_back = two_back.rename(columns={"ppg": "ppg_prev2"})

    panel = (
        current.merge(previous, on=["season", "league", "club"], how="left")
        .merge(two_back, on=["season", "league", "club"], how="left")
    )

    if financials is not None and not financials.empty:
        market = financials[
            [
                "season",
                "club",
                "squad_value_rel",
                "squad_value_log",
                "managers",
                "manager_changed",
            ]
        ].copy()
        market["season"] = market["season"].map(_next_season)
        market = market.rename(
            columns={
                "squad_value_rel": "squad_value_rel_prev",
                "squad_value_log": "squad_value_log_prev",
                "managers": "managers_prev",
                "manager_changed": "manager_changed_prev",
            }
        )
        panel = panel.merge(market, on=["season", "club"], how="left")
    else:
        for column in (
            "squad_value_rel_prev",
            "squad_value_log_prev",
            "managers_prev",
            "manager_changed_prev",
        ):
            panel[column] = np.nan

    panel["promoted"] = panel["ppg_prev"].isna().astype(int)
    panel["delta_ppg"] = panel["ppg_prev"] - panel["ppg_prev2"]

    panel = panel[
        panel["season"].between(first_season, last_season) & panel["league"].isin(
            ["eng.1", "es.1", "it.1", "de.1", "fr.1"]
        )
    ].copy()

    panel = panel.sort_values(["season", "league", "position"]).reset_index(drop=True)
    return panel, aggregates, with_elo


def _next_season(season: str) -> str:
    start = int(season[:4]) + 1
    return f"{start}-{(start + 1) % 100:02d}"


def feature_matrix(panel: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    columns = FEATURES if features is None else features
    return panel[columns].astype("float64")
