"""Premier League results from 2024/25 onwards.

The football-data archive and the Understat snapshot both stop at 2023/24, which
leaves the project unable to say anything about the present. This module fills
that gap from ``Toibinguz/epl-premier-league-dataset`` on HuggingFace, which
aggregates FBref match reports and is refreshed during the season.

Only the Premier League is needed for the forward projection: the Big-5 history
exists to give the model enough club-seasons to learn from, but the narrative
(and the dashboard) are about one club in one league.

Two things this archive provides that the older sources do not:

* **xG for 2024/25 onwards**, so the lagged expected-goals features do not go
  stale the moment the model is asked about the present.
* **Partially played current seasons**, which is what makes a live "state of the
  league" view possible.

The archive is a moving target, so the download is cached and the parser keeps
only completed fixtures.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PROCESSED_DIR, RAW_DIR
from .clubs import ClubResolver

URL = (
    "https://huggingface.co/datasets/Toibinguz/epl-premier-league-dataset"
    "/resolve/main/clean/matches.csv"
)
CACHE = RAW_DIR / "huggingface" / "epl_matches.csv"
FIRST_SEASON = "2024-25"
USER_AGENT = "the-gap-to-glory/0.1 (research pipeline)"

REQUIRED = ("season", "date", "home_team", "away_team", "home_goals", "away_goals")


def download(force: bool = False) -> Path:
    if CACHE.exists() and not force:
        return CACHE
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        CACHE.write_bytes(response.read())
    return CACHE


def _numeric(raw: pd.DataFrame, column: str) -> np.ndarray:
    if column not in raw.columns:
        return np.full(len(raw), np.nan)
    return pd.to_numeric(raw[column], errors="coerce").to_numpy()


def build_recent(force: bool = False, verbose: bool = True) -> pd.DataFrame:
    path = download(force=force)
    raw = pd.read_csv(path, low_memory=False)

    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"recent EPL archive missing columns: {missing}")

    # The archive writes seasons as "2024/25"; the rest of the project uses
    # "2024-25". Normalise once here.
    raw["season"] = raw["season"].str.replace("/", "-", regex=False)
    raw = raw[raw["season"] >= FIRST_SEASON].copy()

    # Keep only fixtures that have actually been played. A postponed or future
    # fixture carries a date but no score, and treating it as 0-0 would quietly
    # corrupt the ratings.
    played = raw["home_goals"].notna() & raw["away_goals"].notna()
    raw = raw[played].copy()

    timestamp = pd.to_datetime(raw["date"], errors="coerce")
    resolver = ClubResolver()

    frame = pd.DataFrame(
        {
            "league": "eng.1",
            "season": raw["season"].to_numpy(),
            "date": timestamp.to_numpy(),
            "home_team": raw["home_team"].str.strip().to_numpy(),
            "away_team": raw["away_team"].str.strip().to_numpy(),
            "home_goals": raw["home_goals"].astype("int16").to_numpy(),
            "away_goals": raw["away_goals"].astype("int16").to_numpy(),
            "xg_home": _numeric(raw, "home_xg"),
            "xg_away": _numeric(raw, "away_xg"),
        }
    )
    frame["home_club"] = [resolver("epl", n) for n in frame["home_team"]]
    frame["away_club"] = [resolver("epl", n) for n in frame["away_team"]]
    frame = frame.dropna(subset=["date"]).sort_values(["season", "date"]).reset_index(drop=True)

    if verbose:
        print(f"recent EPL: {len(frame):,} played matches")
        summary = frame.groupby("season").agg(
            matches=("home_goals", "size"),
            teams=("home_club", "nunique"),
            xg_coverage=("xg_home", lambda s: s.notna().mean()),
        )
        print(summary.to_string())

    return frame


def save_recent(matches: pd.DataFrame) -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / "epl_recent.parquet"
    matches.to_parquet(path, index=False)
    return path


def load_recent() -> pd.DataFrame:
    path = PROCESSED_DIR / "epl_recent.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python -m gap2glory ingest-recent`")
    return pd.read_parquet(path)
