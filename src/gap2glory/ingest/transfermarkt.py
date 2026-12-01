"""Transfermarkt-derived features: squad value and managerial stability.

Source
------
``davidcariboo/player-scores`` on Kaggle is a mirror of the
``dcaribou/transfermarkt-datasets`` project: clubs, games, appearances, player
valuations and transfers, all keyed on Transfermarkt's own club and player ids.

Two problems are solved here that a naive join would get wrong.

**Club identity.** Transfermarkt club names are unusable as join keys
("1.FC Köln" vs "FC Cologne" vs "FC Koln"), and fuzzy matching produces silent
mis-pairings. Instead, clubs are identified by the *fixture fingerprint* of a
league-season: for each Transfermarkt club, the set of (date, goals for, goals
against) across 38 matches is compared with every club in the Understat
archive. The best match wins. The check that matters is that the resulting map
is one-to-one within each league-season; if two Transfermarkt clubs mapped to
the same club, that would be a collision and the whole season is rejected.

**Valuation timing.** A player's market value is not a constant. Squad value for
a season is the sum of each regular player's mean valuation *during that
season*, which is then lagged by one season before it enters the panel.
"""

from __future__ import annotations

import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PROCESSED_DIR, RAW_DIR

KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/davidcariboo/player-scores"
ARCHIVE = RAW_DIR / "kaggle" / "player-scores.zip"
EXTRACT_DIR = RAW_DIR / "kaggle" / "player-scores"
NEEDED = ["clubs.csv", "games.csv", "appearances.csv", "player_valuations.csv"]

COMPETITIONS = {"GB1": "eng.1", "ES1": "es.1", "IT1": "it.1", "L1": "de.1", "FR1": "fr.1"}

# A squad value is only meaningful if most of the squad has a valuation.
MIN_VALUED_PLAYERS = 15


def ensure_extracted() -> Path:
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    missing = [name for name in NEEDED if not (EXTRACT_DIR / name).exists()]
    if not missing:
        return EXTRACT_DIR

    if not ARCHIVE.exists():
        import urllib.request

        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(KAGGLE_URL, headers={"User-Agent": "gap2glory/0.1"})
        with urllib.request.urlopen(request, timeout=900) as response:
            ARCHIVE.write_bytes(response.read())

    with zipfile.ZipFile(ARCHIVE) as archive:
        for name in missing:
            archive.extract(name, EXTRACT_DIR)
    return EXTRACT_DIR


def _season_label(start_year: int) -> str:
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def load_games() -> pd.DataFrame:
    base = ensure_extracted()
    games = pd.read_csv(
        base / "games.csv",
        usecols=[
            "game_id",
            "competition_id",
            "season",
            "date",
            "home_club_id",
            "away_club_id",
            "home_club_goals",
            "away_club_goals",
            "home_club_manager_name",
            "away_club_manager_name",
        ],
    )
    games = games[games["competition_id"].isin(COMPETITIONS)].dropna(
        subset=["home_club_goals", "away_club_goals"]
    )
    games["league"] = games["competition_id"].map(COMPETITIONS)
    games["season"] = games["season"].astype(int).map(_season_label)
    games["date"] = pd.to_datetime(games["date"])
    return games.reset_index(drop=True)


def build_club_map(understat_matches: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Resolve Transfermarkt club ids to canonical clubs by fixture fingerprint."""
    ours = understat_matches.copy()
    ours["day"] = ours["date"].dt.date

    rows: list[dict] = []
    for (league, season), group in games.groupby(["league", "season"]):
        reference = ours[(ours["league"] == league) & (ours["season"] == season)]
        if reference.empty:
            continue

        index: dict[tuple, list[tuple[str, str]]] = defaultdict(list)
        for home, away, day, hg, ag in zip(
            reference["home_club"],
            reference["away_club"],
            reference["day"],
            reference["home_goals"],
            reference["away_goals"],
        ):
            index[(day, int(hg), int(ag))].append((home, away))

        votes: dict[int, Counter] = defaultdict(Counter)
        totals: Counter = Counter()
        for home_id, away_id, day, hg, ag in zip(
            group["home_club_id"],
            group["away_club_id"],
            group["date"].dt.date,
            group["home_club_goals"],
            group["away_club_goals"],
        ):
            totals[home_id] += 1
            totals[away_id] += 1
            for home_club, away_club in index.get((day, int(hg), int(ag)), []):
                votes[home_id][home_club] += 1
                votes[away_id][away_club] += 1

        for tm_club, played in totals.items():
            if not votes[tm_club]:
                continue
            club_id, matched = votes[tm_club].most_common(1)[0]
            rows.append(
                {
                    "league": league,
                    "season": season,
                    "tm_club_id": int(tm_club),
                    "club": club_id,
                    "n_games": int(played),
                    "confidence": matched / played if played else 0.0,
                }
            )

    mapping = pd.DataFrame(rows)

    # A correct map is injective within a league-season: no two Transfermarkt
    # clubs may claim the same canonical club. A collision means the
    # fingerprinting failed, and a wrong squad value is worse than a missing
    # one, so those seasons are dropped entirely.
    duplicated = mapping.duplicated(subset=["league", "season", "club"], keep=False)
    if duplicated.any():
        bad = mapping[duplicated][["league", "season"]].drop_duplicates()
        print(f"  dropping {len(bad)} league-seasons with club collisions:")
        for row in bad.itertuples(index=False):
            print(f"    - {row.league} {row.season}")
        bad_keys = set(map(tuple, bad.to_numpy()))
        keep = ~mapping[["league", "season"]].apply(tuple, axis=1).isin(bad_keys)
        mapping = mapping[keep]

    return mapping.reset_index(drop=True)


def squad_values(games: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """Squad market value per club-season, from player valuations."""
    base = ensure_extracted()

    game_season = games[["game_id", "season"]]
    appearances = pd.read_csv(
        base / "appearances.csv", usecols=["game_id", "player_id", "player_club_id"]
    )
    appearances = appearances.merge(game_season, on="game_id", how="inner")
    if appearances.empty:
        return pd.DataFrame(columns=["season", "club", "squad_value"])

    # A player can appear for more than one club in a season (loan splits);
    # assign them to the club they played most minutes-equivalent for.
    per_player = (
        appearances.groupby(["player_id", "season", "player_club_id"], as_index=False)
        .size()
        .rename(columns={"size": "apps"})
    )
    per_player = per_player.sort_values("apps", ascending=False).drop_duplicates(
        ["player_id", "season"]
    )

    valuations = pd.read_csv(
        base / "player_valuations.csv", usecols=["player_id", "date", "market_value_in_eur"]
    )
    valuations["date"] = pd.to_datetime(valuations["date"], errors="coerce")
    valuations = valuations.dropna(subset=["date", "market_value_in_eur"])
    valuations["season"] = valuations["date"].dt.year.where(
        valuations["date"].dt.month >= 8, valuations["date"].dt.year - 1
    ).map(_season_label)

    season_value = (
        valuations.groupby(["player_id", "season"], as_index=False)["market_value_in_eur"]
        .mean()
        .rename(columns={"market_value_in_eur": "value"})
    )

    joined = per_player.merge(season_value, on=["player_id", "season"], how="left")
    joined = joined.merge(
        mapping[["league", "season", "tm_club_id", "club"]],
        left_on=["season", "player_club_id"],
        right_on=["season", "tm_club_id"],
        how="inner",
    )

    squad = (
        joined.dropna(subset=["value"])
        .groupby(["season", "club"], as_index=False)
        .agg(squad_value=("value", "sum"), squad_size=("player_id", "nunique"))
    )

    # Transfermarkt's valuation history starts thin in 2014/15: three clubs
    # have only two or three valued players that season. A "squad value" built
    # from three players is worse than no value at all, so those club-seasons
    # are discarded rather than smoothed over.
    thin = squad["squad_size"] < MIN_VALUED_PLAYERS
    if thin.any():
        print(
            f"  discarding {int(thin.sum())} club-seasons with fewer than "
            f"{MIN_VALUED_PLAYERS} valued players"
        )
        squad.loc[thin, "squad_value"] = np.nan

    squad["squad_value_log"] = np.log1p(squad["squad_value"])
    # Value relative to the league median, so Ligue 1 and the Premier League
    # are on the same scale.
    league_of = mapping.drop_duplicates("club").set_index("club")["league"]
    squad["league"] = squad["club"].map(league_of)
    median = squad.groupby(["season", "league"])["squad_value"].transform("median")
    squad["squad_value_rel"] = squad["squad_value"] / median
    return squad


def manager_stability(games: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """Count managerial changes per club-season."""
    home = games[["season", "home_club_id", "home_club_manager_name"]].rename(
        columns={"home_club_id": "tm_club_id", "home_club_manager_name": "manager"}
    )
    away = games[["season", "away_club_id", "away_club_manager_name"]].rename(
        columns={"away_club_id": "tm_club_id", "away_club_manager_name": "manager"}
    )
    long = pd.concat([home, away], ignore_index=True).dropna(subset=["manager"])

    long = long.merge(
        mapping[["season", "tm_club_id", "club"]],
        on=["season", "tm_club_id"],
        how="inner",
    )

    summary = (
        long.groupby(["season", "club"], as_index=False)
        .agg(managers=("manager", "nunique"), games=("manager", "size"))
    )
    summary["manager_changed"] = (summary["managers"] > 1).astype(int)
    return summary


def build_features(understat_matches: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    games = load_games()
    mapping = build_club_map(understat_matches, games)
    squad = squad_values(games, mapping)
    managers = manager_stability(games, mapping)

    features = squad.merge(
        managers[["season", "club", "managers", "manager_changed"]],
        on=["season", "club"],
        how="outer",
    )
    return features, mapping


def save(features: pd.DataFrame, mapping: pd.DataFrame) -> tuple[Path, Path]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    feature_path = PROCESSED_DIR / "club_financials.parquet"
    map_path = PROCESSED_DIR / "tm_club_map.parquet"
    features.to_parquet(feature_path, index=False)
    mapping.to_parquet(map_path, index=False)
    return feature_path, map_path


def load_features() -> pd.DataFrame:
    path = PROCESSED_DIR / "club_financials.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python -m gap2glory ingest-transfermarkt`")
    return pd.read_parquet(path)
