"""Central configuration: paths, league registry, and analysis windows."""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = DATA_DIR / "outputs"

# --------------------------------------------------------------------------
# Leagues
# --------------------------------------------------------------------------
# Codes follow the footballcsv convention (which mirrors football-data.co.uk).
LEAGUES = {
    "eng.1": {"name": "Premier League", "country": "England"},
    "es.1": {"name": "La Liga", "country": "Spain"},
    "it.1": {"name": "Serie A", "country": "Italy"},
    "de.1": {"name": "Bundesliga", "country": "Germany"},
    "fr.1": {"name": "Ligue 1", "country": "France"},
}

HOME_LEAGUE = "eng.1"

# --------------------------------------------------------------------------
# Analysis windows
# --------------------------------------------------------------------------
# Elo is burn-in sensitive: ratings are meaningless for the first few seasons.
# We therefore start the simulation from 1993/94 and only keep team-season
# features from WINDOW_START onwards, so every observation in the modelling
# panel follows at least 12 seasons of rating history.
BURN_IN_START = "1993-94"
WINDOW_START = "2005-06"
WINDOW_END = "2023-24"

# The season we project from (its end-of-season Elo seeds the forecast) and
# the season we hold out for the retrospective backtest.
BACKTEST_SEASON = "2023-24"


def seasons_between(start: str, end: str) -> list[str]:
    """Expand ``"2005-06"`` .. ``"2023-24"`` into every season in between."""
    first, last = int(start[:4]), int(end[:4])
    if last < first:
        raise ValueError(f"end season {end} precedes start season {start}")
    return [f"{year}-{(year + 1) % 100:02d}" for year in range(first, last + 1)]
