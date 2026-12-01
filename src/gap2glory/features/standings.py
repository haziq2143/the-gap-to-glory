"""Final league tables, and the league-relative targets built from them."""

from __future__ import annotations

import pandas as pd


def league_table(matches: pd.DataFrame) -> pd.DataFrame:
    """Compute final standings from a match table.

    The input must already be filtered to a single league-season.
    Ties are broken by goal difference, then goals scored, then name.
    """
    home = (
        matches.groupby("home_team", as_index=False)
        .agg(gf=("home_goals", "sum"), ga=("away_goals", "sum"))
        .rename(columns={"home_team": "team"})
    )
    away = (
        matches.groupby("away_team", as_index=False)
        .agg(gf=("away_goals", "sum"), ga=("home_goals", "sum"))
        .rename(columns={"away_team": "team"})
    )

    home_wins = (matches["home_goals"] > matches["away_goals"]).groupby(matches["home_team"]).sum()
    away_wins = (matches["away_goals"] > matches["home_goals"]).groupby(matches["away_team"]).sum()
    draws_home = (matches["home_goals"] == matches["away_goals"]).groupby(matches["home_team"]).sum()
    draws_away = (matches["home_goals"] == matches["away_goals"]).groupby(matches["away_team"]).sum()
    played_home = matches.groupby("home_team").size()
    played_away = matches.groupby("away_team").size()

    table = home.merge(away, on="team", suffixes=("_home", "_away"))

    wins = home_wins.add(away_wins, fill_value=0).astype(int)
    draws = draws_home.add(draws_away, fill_value=0).astype(int)
    played = played_home.add(played_away, fill_value=0).astype(int)

    table = table.set_index("team")
    table["played"] = played
    table["won"] = wins
    table["drawn"] = draws
    table["lost"] = table["played"] - table["won"] - table["drawn"]
    table["gf"] = table["gf_home"] + table["gf_away"]
    table["ga"] = table["ga_home"] + table["ga_away"]
    table["gd"] = table["gf"] - table["ga"]
    table["points"] = 3 * table["won"] + table["drawn"]

    table = (
        table[["played", "won", "drawn", "lost", "gf", "ga", "gd", "points"]]
        .sort_values(["points", "gd", "gf"], ascending=False)
        .reset_index()
    )
    table["position"] = range(1, len(table) + 1)
    table["ppg"] = table["points"] / table["played"]
    return table
