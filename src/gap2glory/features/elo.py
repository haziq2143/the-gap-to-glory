"""A self-contained Elo rating engine (stage 2 of the pipeline).

Why not use ClubElo?
--------------------
ClubElo is the reference implementation and its ratings are calibrated *across*
leagues using European fixtures. ``api.clubelo.com`` is not reachable from this
build environment, and no trustworthy historical mirror exists.

Rather than block the project on an external API, we compute Elo ourselves from
the match archive. This has three consequences worth stating up front:

1. Ratings are **league-internal**. A 1600 in the Premier League is not
   comparable to a 1600 in Ligue 1.
2. That is fine for this project, because every model feature and target is
   normalised *within league-season* before use (see ``features/panel.py``).
   Cross-league comparability is therefore never required.
3. The engine is fully reproducible from the committed match archive, which is
   a stronger audit story than a downloaded snapshot.

Formulation
-----------
Standard World Football Elo, with a goal-margin multiplier so that heavy wins
move ratings further than narrow ones:

    E_home = 1 / (1 + 10 ** (-(R_home + HFA - R_away) / 400))
    G      = 1            if |margin| <= 1
             1.5          if |margin| == 2
             (11+|m|)/8   if |margin| >= 3
    R'     = R + K * G * (result - E)

``result`` is 1 for a win, 0.5 for a draw, 0 for a loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class EloConfig:
    k: float = 20.0
    hfa: float = 60.0
    initial: float = 1500.0


def goal_multiplier(margin: int) -> float:
    """Weight a result by how emphatic it was (World Football Elo convention)."""
    margin = abs(int(margin))
    if margin <= 1:
        return 1.0
    if margin == 2:
        return 1.5
    return (11.0 + margin) / 8.0


def expected_home_score(rating_home: float, rating_away: float, hfa: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-(rating_home + hfa - rating_away) / 400.0))


def compute_elo(
    matches: pd.DataFrame,
    config: EloConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(matches_with_pre_match_elo, season_snapshots)``.

    ``matches_with_pre_match_elo`` adds ``elo_home_pre`` / ``elo_away_pre``:
    the ratings *entering* each fixture, which are the only leak-free ratings
    available for modelling that fixture.

    ``season_snapshots`` has one row per (season, league, team) with the rating
    at the first and last kickoff of that season.
    """
    config = config or EloConfig()

    frame = matches.sort_values(["season", "league", "date"]).reset_index(drop=True)
    ratings: dict[tuple[str, str], float] = {}

    home_pre = [0.0] * len(frame)
    away_pre = [0.0] * len(frame)

    start_rows: list[dict] = []
    end_rows: list[dict] = []

    for season, season_frame in frame.groupby("season", sort=True):
        played_season: dict[tuple[str, str], int] = {}
        participants = {
            (league, team)
            for league, home, away in zip(
                season_frame["league"], season_frame["home_team"], season_frame["away_team"]
            )
            for team in (home, away)
        }

        # Snapshot entering the season, before any match is played.
        season_start = {key: ratings.get(key, config.initial) for key in participants}
        for (league, team), rating in sorted(season_start.items()):
            start_rows.append(
                {"season": season, "league": league, "team": team, "elo_start": rating}
            )

        for row in season_frame.itertuples():
            home_key = (row.league, row.home_team)
            away_key = (row.league, row.away_team)

            r_home = ratings.get(home_key, config.initial)
            r_away = ratings.get(away_key, config.initial)

            home_pre[row.Index] = r_home
            away_pre[row.Index] = r_away

            margin = int(row.home_goals) - int(row.away_goals)
            if margin > 0:
                result_home = 1.0
            elif margin < 0:
                result_home = 0.0
            else:
                result_home = 0.5

            expected = expected_home_score(r_home, r_away, config.hfa)
            shift = config.k * goal_multiplier(margin) * (result_home - expected)

            ratings[home_key] = r_home + shift
            ratings[away_key] = r_away - shift

            played_season[home_key] = played_season.get(home_key, 0) + 1
            played_season[away_key] = played_season.get(away_key, 0) + 1

        for (league, team) in sorted(participants):
            end_rows.append(
                {
                    "season": season,
                    "league": league,
                    "team": team,
                    "elo_end": ratings[(league, team)],
                    "matches": played_season.get((league, team), 0),
                }
            )

    frame["elo_home_pre"] = home_pre
    frame["elo_away_pre"] = away_pre

    snapshots = pd.DataFrame(start_rows).merge(
        pd.DataFrame(end_rows), on=["season", "league", "team"], how="outer"
    )
    return frame, snapshots


def save_elo(matches_with_elo: pd.DataFrame, snapshots: pd.DataFrame) -> tuple[str, str]:
    from ..config import PROCESSED_DIR

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    match_path = PROCESSED_DIR / "matches_elo.parquet"
    season_path = PROCESSED_DIR / "season_elo.parquet"
    matches_with_elo.to_parquet(match_path, index=False)
    snapshots.to_parquet(season_path, index=False)
    return str(match_path), str(season_path)


def load_elo() -> tuple[pd.DataFrame, pd.DataFrame]:
    from ..config import PROCESSED_DIR

    match_path = PROCESSED_DIR / "matches_elo.parquet"
    season_path = PROCESSED_DIR / "season_elo.parquet"
    return pd.read_parquet(match_path), pd.read_parquet(season_path)
