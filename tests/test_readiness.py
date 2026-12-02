"""Checks on the Title Readiness Index.

The index is only useful if its arithmetic is exact: the decomposition must add
up to the log-odds it claims to explain, and the closed-form "required value"
must actually produce the probability it promises. Those are the two things
that would silently drift if the standardisation or the log transform were
changed.
"""

import numpy as np
import pandas as pd
import pytest

from gap2glory.config import PROCESSED_DIR
from gap2glory.features.panel import FEATURES
from gap2glory.models.readiness import (
    INDEX_FEATURES,
    LOG_FEATURES,
    SENSITIVITY_FEATURES,
    cross_validate_index,
    design,
    fit_index,
    league_readiness,
    projection_row,
    source_value,
)

PANEL_READY = (PROCESSED_DIR / "panel.parquet").exists()
LIVE_READY = (PROCESSED_DIR / "panel_live.parquet").exists()

pytestmark = pytest.mark.skipif(
    not PANEL_READY, reason="run `python -m gap2glory panel` first"
)


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "panel.parquet")


@pytest.fixture(scope="module")
def index(panel: pd.DataFrame):
    return fit_index(panel)


def test_index_uses_only_declared_levers():
    assert INDEX_FEATURES == [
        "elo_start",
        "xgd_pg_prev",
        "log_squad_value_rel_prev",
        "promoted",
    ]
    assert set(SENSITIVITY_FEATURES) == set(INDEX_FEATURES) - {"promoted"}


def test_log_transform_is_exact(panel: pd.DataFrame):
    frame = design(panel.head(20))
    expected = np.log(panel.head(20)["squad_value_rel_prev"].astype(float))
    np.testing.assert_allclose(frame["log_squad_value_rel_prev"], expected)


def test_source_value_undoes_the_transform(panel: pd.DataFrame):
    row = panel.iloc[0]
    assert source_value("log_squad_value_rel_prev", row) == pytest.approx(
        row["squad_value_rel_prev"]
    )
    assert source_value("elo_start", row) == pytest.approx(row["elo_start"])


def test_probabilities_are_bounded(index, panel: pd.DataFrame):
    probability = index.probability(panel)
    assert np.isfinite(probability).all()
    assert ((probability >= 0) & (probability <= 1)).all()


def test_contributions_sum_to_log_odds(index, panel: pd.DataFrame):
    row = panel.iloc[0]
    table = index.contributions(row)
    rebuilt = table["log_odds"].sum() + float(index.model.intercept_[0])
    assert rebuilt == pytest.approx(float(index.log_odds(pd.DataFrame([row]))[0]))


def test_shares_sum_to_one(index, panel: pd.DataFrame):
    table = index.contributions(panel.iloc[0])
    assert table["share"].sum() == pytest.approx(1.0)


@pytest.mark.parametrize("feature", SENSITIVITY_FEATURES)
@pytest.mark.parametrize("target", [0.10, 0.25])
def test_required_value_reaches_the_target(index, panel: pd.DataFrame, feature, target):
    # Pick a club-season that starts well below the target, so the inversion
    # has to move the feature upward rather than reporting a value in the past.
    probability = index.probability(panel)
    row = panel.iloc[int(np.argmin(np.abs(probability - 0.05)))]
    assert float(index.probability(pd.DataFrame([row]))[0]) < target

    required = index.required_value(row, feature, target)
    assert np.isfinite(required)

    moved = row.copy()
    if feature in LOG_FEATURES:
        moved[LOG_FEATURES[feature]] = required
    else:
        moved[feature] = required

    achieved = float(index.probability(pd.DataFrame([moved]))[0])
    assert achieved == pytest.approx(target, abs=1e-6)


def test_sensitivity_skips_the_dummy_and_stays_inside_bounds(index, panel: pd.DataFrame):
    table = index.sensitivity(panel.iloc[0])
    assert "promoted" not in set(table["feature"])
    assert np.isfinite(table["required"]).all()
    for row in table.itertuples():
        low, high = index.bounds[row.feature]
        assert low <= row.required <= high or not row.reachable


def test_coefficients_keep_their_sign_in_every_fold(panel: pd.DataFrame):
    _, metrics = cross_validate_index(panel)
    assert metrics["min_sign_stability"] == pytest.approx(1.0)
    assert metrics["unstable_features"] == []


@pytest.mark.skipif(not LIVE_READY, reason="run `python -m gap2glory panel --live`")
def test_projection_row_matches_the_panel_schema(panel: pd.DataFrame):
    live = pd.read_parquet(PROCESSED_DIR / "panel_live.parquet")
    snapshots = pd.read_parquet(PROCESSED_DIR / "elo_history.parquet")
    financials = pd.read_parquet(PROCESSED_DIR / "club_financials.parquet")

    row = projection_row(live, snapshots, financials, "man_united", "2026-27")
    assert set(FEATURES).issubset(row.index)
    assert row["promoted"] == 0
    assert row["elo_start"] > 0
    assert not pd.isna(row["squad_value_rel_prev"])


@pytest.mark.skipif(not LIVE_READY, reason="run `python -m gap2glory panel --live`")
def test_league_readiness_covers_the_whole_league(index, panel: pd.DataFrame):
    live = pd.read_parquet(PROCESSED_DIR / "panel_live.parquet")
    snapshots = pd.read_parquet(PROCESSED_DIR / "elo_history.parquet")
    financials = pd.read_parquet(PROCESSED_DIR / "club_financials.parquet")
    current = pd.read_parquet(PROCESSED_DIR / "elo_current.parquet")

    table = league_readiness(
        index, live, snapshots, financials, current, "2026-27"
    )
    assert len(table) == len(current)
    assert table["probability"].between(0, 1).all()
    assert table["readiness"].is_monotonic_decreasing
    assert "man_united" in set(table["club"])


@pytest.mark.skipif(not LIVE_READY, reason="run `python -m gap2glory panel --live`")
def test_projection_row_keeps_promoted_clubs_null_not_invented(panel: pd.DataFrame):
    live = pd.read_parquet(PROCESSED_DIR / "panel_live.parquet")
    snapshots = pd.read_parquet(PROCESSED_DIR / "elo_history.parquet")
    financials = pd.read_parquet(PROCESSED_DIR / "club_financials.parquet")

    # Coventry were outside the Premier League in 2025/26.
    row = projection_row(live, snapshots, financials, "coventry", "2026-27")
    assert row["promoted"] == 1
    assert pd.isna(row["ppg_prev"])
    assert pd.isna(row["xgd_pg_prev"])
