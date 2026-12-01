"""Download and normalise Big-5 league results.

Source
------
``footballcsv/cache.footballdata`` on GitHub is a machine-readable mirror of
football-data.co.uk: one CSV per league per season, identical across 30 seasons
with the columns ``Date, Team 1, FT, HT, Team 2``.

The upstream host (football-data.co.uk) is not reachable from this build
environment, so the mirror is the source of record. Because the mirror is
pinned to a git revision, the pipeline is reproducible.
"""

from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from ..config import LEAGUES, PROCESSED_DIR, RAW_DIR, seasons_between

BASE_URL = "https://raw.githubusercontent.com/footballcsv/cache.footballdata/master"
USER_AGENT = "the-gap-to-glory/0.1 (research pipeline; contact: local)"

REQUIRED_COLUMNS = ("Date", "Team 1", "FT", "Team 2")


def cache_path(season: str, code: str) -> Path:
    return RAW_DIR / "footballdata" / season / f"{code}.csv"


def fetch_season(season: str, code: str, *, force: bool = False) -> Path:
    """Download one league-season, caching the raw bytes on disk."""
    path = cache_path(season, code)
    if path.exists() and not force:
        return path

    if code not in LEAGUES:
        raise KeyError(f"unknown league code {code!r}")

    url = f"{BASE_URL}/{season}/{code}.csv"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read()
    except urllib.error.HTTPError as exc:
        raise FileNotFoundError(f"{season} {code}: HTTP {exc.code} for {url}") from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def parse_season(season: str, code: str, path: Path) -> pd.DataFrame:
    """Turn a raw footballcsv file into a tidy match table."""
    raw = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"{season} {code}: missing columns {missing}")

    # Scores look like "2-2". Anything unparsable (abandoned / postponed) is
    # dropped rather than imputed: a match without a result carries no signal.
    scores = raw["FT"].str.extract(r"^\s*(\d+)\s*-\s*(\d+)\s*$")
    goals = scores.astype("float64")

    frame = pd.DataFrame(
        {
            "season": season,
            "league": code,
            "date": pd.to_datetime(raw["Date"], format="%a %b %d %Y", errors="coerce"),
            "home_team": raw["Team 1"].str.strip(),
            "away_team": raw["Team 2"].str.strip(),
            "home_goals": goals[0],
            "away_goals": goals[1],
        }
    )

    frame = frame.dropna(subset=["date", "home_goals", "away_goals"])
    frame["home_goals"] = frame["home_goals"].astype("int16")
    frame["away_goals"] = frame["away_goals"].astype("int16")
    return frame.reset_index(drop=True)


def build_matches(
    start: str = "1993-94",
    end: str = "2023-24",
    *,
    force: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """Download every league-season in the window and return one tidy table."""
    seasons = seasons_between(start, end)
    frames: list[pd.DataFrame] = []
    failures: list[str] = []

    for season in seasons:
        for code in LEAGUES:
            try:
                path = fetch_season(season, code, force=force)
                frames.append(parse_season(season, code, path))
            except (FileNotFoundError, ValueError) as exc:
                failures.append(f"{season}/{code}: {exc}")

    if not frames:
        raise RuntimeError("no data was ingested:\n" + "\n".join(failures))

    matches = pd.concat(frames, ignore_index=True)
    matches = matches.sort_values(["season", "league", "date"]).reset_index(drop=True)

    if verbose:
        done = len(frames)
        total = len(seasons) * len(LEAGUES)
        print(f"ingested {done}/{total} league-seasons, {len(matches):,} matches")
        if failures:
            print(f"  {len(failures)} missing:")
            for line in failures:
                print(f"    - {line}")

    return matches


def save_matches(matches: pd.DataFrame) -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / "matches.parquet"
    matches.to_parquet(path, index=False)
    return path


def load_matches() -> pd.DataFrame:
    path = PROCESSED_DIR / "matches.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python -m gap2glory ingest` first")
    return pd.read_parquet(path)
