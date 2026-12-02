"""Download and normalise Understat match data (expected goals).

Source
------
``mexwell/understat-database`` on Kaggle is a snapshot of Understat's public
match pages: every Big-5 fixture from 2014/15 to 2023/24 with ``xG`` for both
sides, plus Understat's own pre-match forecast. It is downloaded through the
anonymous Kaggle API endpoint, which requires no credentials.

The archive is deliberately used as the **primary** match source from 2014/15
onwards, because it carries results *and* expected goals in the same table.
football-data remains the source for 2005/06 -- 2013/14, which Understat does
not cover, and is used only to burn in the Elo ratings.

Quirks handled here
-------------------
The per-league CSVs are inconsistent: some are comma-separated, some
semicolon-separated, some carry a UTF-8 BOM, and one has a stray leading
delimiter in the header. The delimiter is therefore detected per file rather
than assumed.

Seven cells in the archive carry a value in the hundreds instead of an expected
goal figure (364 to 983; the real 99.9th percentile is 5.85). They look like a
column shift during the original scrape. Left in, one of them turns Tottenham's
2014/15 xGF into 915 goals. Anything outside ``[0, XG_MAX]`` is treated as
missing rather than clipped, and the per-game averages in the panel divide by
the number of valid observations instead of matches played.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from ..config import LEAGUES, PROCESSED_DIR, RAW_DIR
from .clubs import ClubResolver

KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/mexwell/understat-database"
USER_AGENT = "the-gap-to-glory/0.1 (research pipeline)"

# Understat's folder names do not follow the league codes used elsewhere.
FOLDERS = {
    "EPL": "eng.1",
    "La_Liga": "es.1",
    "Serie_A": "it.1",
    "Bundesliga": "de.1",
    "Ligue_1": "fr.1",
}

REQUIRED = ("datetime", "h_title", "a_title", "goals_h", "goals_a", "xG_h", "xG_a")

# A single match cannot plausibly produce more than ten expected goals. Values
# above this are parse errors in the source archive, not football.
XG_MAX = 10.0


def _valid_xg(series: pd.Series) -> pd.Series:
    return series.where(series.between(0.0, XG_MAX))


def download_archive(force: bool = False) -> Path:
    path = RAW_DIR / "kaggle" / "understat-database.zip"
    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(KAGGLE_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=600) as response:
        path.write_bytes(response.read())
    return path


def _read_match_csv(archive: zipfile.ZipFile, folder: str) -> pd.DataFrame:
    text = archive.read(f"understats/{folder}/match_data.csv").decode("utf-8-sig")
    header = text.split("\n", 1)[0]
    separator = ";" if header.count(";") > header.count(",") else ","
    frame = pd.read_csv(io.StringIO(text), sep=separator)

    frame.columns = [
        column.strip().lstrip(";").replace("Unnamed: 0", "_index") for column in frame.columns
    ]
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError(f"{folder}: missing columns {missing}")
    return frame


def _season_from_date(timestamp: pd.Series) -> pd.Series:
    """Fallback season label, used only for fixtures the reference cannot place."""
    start_year = timestamp.dt.year.where(timestamp.dt.month >= 8, timestamp.dt.year - 1)
    return start_year.map(lambda y: f"{y}-{(y + 1) % 100:02d}")


def _reference_seasons(reference: pd.DataFrame) -> pd.DataFrame:
    """Fixture-level season labels from the football-data archive.

    A calendar cut cannot label the 2019/20 season correctly: it was suspended,
    resumed in June 2020 and finished on 2 August 2020, so some of its fixtures
    fall on either side of any plausible month boundary. The football-data
    archive already carries the authoritative season for every one of those
    fixtures, so the season is inherited by matching the fixture itself.
    """
    resolver = ClubResolver()
    frame = reference[["league", "date", "home_team", "away_team", "season"]].copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame["home_club"] = [resolver("footballdata", n) for n in frame["home_team"]]
    frame["away_club"] = [resolver("footballdata", n) for n in frame["away_team"]]
    frame = frame.rename(columns={"season": "season_reference"})
    return frame[["league", "date", "home_club", "away_club", "season_reference"]].drop_duplicates()


def build_understat_matches(
    force: bool = False,
    verbose: bool = True,
    reference: pd.DataFrame | None = None,
) -> pd.DataFrame:
    archive_path = download_archive(force=force)
    resolver = ClubResolver()
    frames: list[pd.DataFrame] = []
    invalid_xg = 0

    with zipfile.ZipFile(archive_path) as archive:
        for folder, code in FOLDERS.items():
            raw = _read_match_csv(archive, folder)
            raw = raw[raw["isResult"].astype(str).str.lower().isin(("true", "1"))]

            timestamp = pd.to_datetime(raw["datetime"], errors="coerce")
            xg_home = pd.to_numeric(raw["xG_h"], errors="coerce")
            xg_away = pd.to_numeric(raw["xG_a"], errors="coerce")
            invalid_xg += int((xg_home > XG_MAX).sum() + (xg_away > XG_MAX).sum())

            frame = pd.DataFrame(
                {
                    "league": code,
                    "date": timestamp,
                    "season": _season_from_date(timestamp),
                    "home_team": raw["h_title"].str.strip(),
                    "away_team": raw["a_title"].str.strip(),
                    "home_goals": pd.to_numeric(raw["goals_h"], errors="coerce"),
                    "away_goals": pd.to_numeric(raw["goals_a"], errors="coerce"),
                    "xg_home": _valid_xg(xg_home),
                    "xg_away": _valid_xg(xg_away),
                }
            )
            frame = frame.dropna(subset=["date", "home_goals", "away_goals"])
            frame["home_goals"] = frame["home_goals"].astype("int16")
            frame["away_goals"] = frame["away_goals"].astype("int16")

            source = "understat"
            frame["home_club"] = [resolver(source, n) for n in frame["home_team"]]
            frame["away_club"] = [resolver(source, n) for n in frame["away_team"]]
            frames.append(frame)

    matches = pd.concat(frames, ignore_index=True)

    if reference is not None and not reference.empty:
        lookup = _reference_seasons(reference)
        key = matches.assign(date=matches["date"].dt.normalize())[
            ["league", "date", "home_club", "away_club"]
        ]
        merged = key.merge(
            lookup, on=["league", "date", "home_club", "away_club"], how="left"
        )
        matches["season_reference"] = merged["season_reference"].to_numpy()
        unmatched = int(matches["season_reference"].isna().sum())
        matches["season"] = matches["season_reference"].fillna(matches["season"])
        matches = matches.drop(columns=["season_reference"])
        if verbose and unmatched:
            print(f"  {unmatched:,} fixtures had no reference season; calendar fallback used")
    matches = matches.drop_duplicates(subset=["league", "date", "home_team", "away_team"])
    matches = matches.sort_values(["season", "league", "date"]).reset_index(drop=True)

    if verbose:
        print(f"understat: {len(matches):,} matches across {matches['season'].nunique()} seasons")
        print(f"  xG coverage: {matches['xg_home'].notna().mean():.2%}")
        if invalid_xg:
            print(f"  discarded {invalid_xg} impossible xG cells (>{XG_MAX:g})")
        if len(matches) != matches.groupby(["league", "season"]).size().sum():
            print("  warning: duplicate fixtures detected")

    return matches


def save_understat(matches: pd.DataFrame) -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / "understat_matches.parquet"
    matches.to_parquet(path, index=False)
    return path


def load_understat() -> pd.DataFrame:
    path = PROCESSED_DIR / "understat_matches.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python -m gap2glory ingest-understat` first")
    return pd.read_parquet(path)
