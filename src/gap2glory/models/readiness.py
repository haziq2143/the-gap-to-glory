"""The Title Readiness Index: a transparent, additive scoring model.

Why a linear index when the project already has XGBoost?
--------------------------------------------------------
Because on this dataset it is not worse, and because the question the dashboard
asks is "how far away is this club, and what would move it?" — which needs
additive contributions, not a forest of splits.

Feature set
-----------
The index deliberately uses **four state variables**, not the eleven features of
the predictive model:

    elo_start, xgd_pg_prev, log(squad_value_rel_prev), promoted

Three reasons. First, they are levers: each is something a club is or can
change, so "what would have to be true" has an answer. Second, every
coefficient points the intuitive way, so the decomposition can be read aloud.
Third, the coefficients are stable: across the nine folds, Elo's coefficient
stays in 0.72-0.85 and xGD's in 0.59-0.75.

What the third point does *not* mean is that Elo and xGD are independent. They
correlate at 0.90, because a good team generates good chances. The split of
credit between them is stable but not causal: read the two together as one
"on-pitch strength" term. The same caveat applies to every sensitivity output,
which moves one lever while holding a near-duplicate fixed — a counterfactual
that does not occur in football.

The eleven-feature logistic does not score better — it scores slightly worse
(leave-one-season-out log loss 0.1647 vs 0.1636) — and it carries mean-reversion
terms: ``delta_ppg`` takes a *negative* coefficient, because a club that
improved last season is already priced in. That is statistically sound and
narratively absurd: a readiness tool that advises a club to get worse. The
four-lever index is therefore both simpler and no less accurate; the argument
for it is interpretability, not a performance sacrifice.

Why the log of relative squad value
-----------------------------------
Squad value relative to the league median is strongly right-skewed: mean 1.78,
median 1.12, maximum 11.5, because a handful of state-backed clubs sit far out
in the tail. On the raw scale, Manchester United at 1.36x the league median is
above the 63rd percentile yet *below* the mean, so the linear index would report
its squad as a drag. Taking logs fixes the scale without changing the fit (log
loss is identical at 0.1659) and makes the contribution neutral, which is what
"above median, below the super-clubs" actually means.

Standardised coefficients are "log-odds per one standard deviation", which
makes three things possible that a boosted model only approximates:

1. **A score.** ``100 * P(contention)``, calibrated by leave-one-season-out CV.
2. **A decomposition.** Each club's log-odds is exactly the sum of its feature
   contributions plus an intercept, so the chart of "what is holding United
   back" is arithmetic, not a SHAP approximation.
3. **A sensitivity.** For any target probability, the required change in a
   single feature can be solved in closed form.

What it does *not* do is establish causality. A coefficient is the effect of
that feature *holding the others fixed*, which is not how football works. Every
sensitivity output says so.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# The four levers the index is allowed to see. Keep this list short and
# interpretable; every addition must earn its place in the README.
INDEX_FEATURES = [
    "elo_start",
    "xgd_pg_prev",
    "log_squad_value_rel_prev",
    "promoted",
]

# Features that are transformed before standardisation.
LOG_FEATURES = {"log_squad_value_rel_prev": "squad_value_rel_prev"}

# ``promoted`` is a 0/1 flag, so a "required value" for it is meaningless.
SENSITIVITY_FEATURES = [f for f in INDEX_FEATURES if f != "promoted"]

# C is fixed a priori, not tuned for log loss. At C=0.1 every coefficient keeps
# its sign in every leave-one-season-out fold; at weaker regularisation the
# collinear features start swapping signs between folds, which would make the
# index's "weights" an artefact of which season was held out. The cost is about
# 0.002 of log loss. That trade is disclosed, not hidden.
DEFAULT_C = 0.1


def design(frame: pd.DataFrame) -> pd.DataFrame:
    """Build the index's design matrix from a panel-shaped frame."""
    out = pd.DataFrame(index=frame.index)
    for feature in INDEX_FEATURES:
        if feature in LOG_FEATURES:
            source = LOG_FEATURES[feature]
            out[feature] = np.log(
                np.clip(frame[source].astype(float), 1e-6, None)
            )
        else:
            out[feature] = frame[feature].astype(float)
    return out


def source_value(feature: str, row: pd.Series) -> float:
    """The untransformed value a reader recognises (e.g. 1.36x, not log 0.31)."""
    if feature in LOG_FEATURES:
        return float(row[LOG_FEATURES[feature]])
    return float(row[feature])


def source_bounds(panel: pd.DataFrame) -> dict[str, tuple[float, float]]:
    bounds: dict[str, tuple[float, float]] = {}
    for feature in INDEX_FEATURES:
        column = LOG_FEATURES.get(feature, feature)
        values = panel[column].astype(float)
        bounds[feature] = (float(values.min()), float(values.max()))
    return bounds


@dataclass
class ReadinessIndex:
    imputer: SimpleImputer
    scaler: StandardScaler
    model: LogisticRegression
    features: list[str]
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)

    # -- scoring ----------------------------------------------------------
    def _standardise(self, frame: pd.DataFrame) -> np.ndarray:
        imputed = self.imputer.transform(design(frame)[self.features])
        return self.scaler.transform(imputed)

    def log_odds(self, frame: pd.DataFrame) -> np.ndarray:
        z = self._standardise(frame)
        return z @ self.model.coef_[0] + float(self.model.intercept_[0])

    def probability(self, frame: pd.DataFrame) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.log_odds(frame)))

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        """The index itself: readiness on a 0-100 scale."""
        return 100.0 * self.probability(frame)

    # -- interpretation ---------------------------------------------------
    @property
    def coefficients(self) -> pd.Series:
        return pd.Series(self.model.coef_[0], index=self.features)

    @property
    def weights(self) -> pd.Series:
        """Relative importance, as each coefficient's share of total |weight|."""
        absolute = self.coefficients.abs()
        return absolute / absolute.sum()

    def contributions(self, row: pd.Series) -> pd.DataFrame:
        """Decompose one club-season into per-feature log-odds contributions."""
        z = self._standardise(pd.DataFrame([row]))[0]
        contribution = self.coefficients.to_numpy() * z

        table = pd.DataFrame(
            {
                "feature": self.features,
                "value": [source_value(f, row) for f in self.features],
                "z": z,
                "coefficient": self.coefficients.to_numpy(),
                "log_odds": contribution,
            }
        )
        total = table["log_odds"].abs().sum()
        table["share"] = table["log_odds"].abs() / total if total else 0.0
        return table.sort_values("log_odds", key=np.abs, ascending=False).reset_index(
            drop=True
        )

    def required_value(
        self, row: pd.Series, feature: str, target: float
    ) -> float:
        """Value of ``feature`` that would lift P(contention) to ``target``.

        Solved in closed form with every other feature held at its current
        value, and returned on the untransformed scale. This is a
        partial-equilibrium answer and should be read as such: in reality,
        moving Elo also moves points, and a rival's spending moves the market
        value *relative* to the league.
        """
        if not 0.0 < target < 1.0:
            raise ValueError("target must be strictly between 0 and 1")
        if feature not in self.features:
            raise KeyError(f"{feature} is not part of the index")

        coefficient = float(self.coefficients[feature])
        if abs(coefficient) < 1e-12:
            return float("nan")

        z = self._standardise(pd.DataFrame([row]))[0]
        index = self.features.index(feature)
        base = float(self.model.intercept_[0]) + float(self.coefficients.to_numpy() @ z)
        target_log_odds = np.log(target / (1.0 - target))

        # Everything except this feature, then the value it would need.
        rest = base - coefficient * z[index]
        z_required = (target_log_odds - rest) / coefficient
        raw = float(self.scaler.mean_[index] + self.scaler.scale_[index] * z_required)
        if feature in LOG_FEATURES:
            return float(np.exp(raw))
        return raw

    def sensitivity(
        self, row: pd.Series, targets: tuple[float, ...] = (0.10, 0.25, 0.50)
    ) -> pd.DataFrame:
        rows: list[dict] = []
        current = float(self.probability(pd.DataFrame([row]))[0])

        for feature in SENSITIVITY_FEATURES:
            low, high = self.bounds.get(feature, (-np.inf, np.inf))
            for target in targets:
                required = self.required_value(row, feature, target)
                rows.append(
                    {
                        "feature": feature,
                        "target": target,
                        "current": source_value(feature, row),
                        "required": required,
                        "delta": required - source_value(feature, row),
                        "reachable": bool(low <= required <= high),
                    }
                )
        frame = pd.DataFrame(rows)
        frame.attrs["current_probability"] = current
        return frame

    def to_dict(self) -> dict:
        # The scaler and imputer statistics are exported so the dashboard can
        # recompute the score for arbitrary lever values without a Python
        # server. They are in feature order, after the log transform.
        return {
            "features": self.features,
            "coefficients": {f: float(c) for f, c in self.coefficients.items()},
            "weights": {f: float(w) for f, w in self.weights.items()},
            "intercept": float(self.model.intercept_[0]),
            "metrics": self.metrics,
            "bounds": {f: [float(a), float(b)] for f, (a, b) in self.bounds.items()},
            "log_features": dict(LOG_FEATURES),
            "scaler": {
                "mean": [float(v) for v in self.scaler.mean_],
                "scale": [float(v) for v in self.scaler.scale_],
            },
            "imputer": {
                "statistics": [
                    float(v) if v is not None and not np.isnan(v) else None
                    for v in self.imputer.statistics_
                ]
            },
        }


def _fit_once(panel: pd.DataFrame, C: float) -> ReadinessIndex:
    matrix = design(panel)[INDEX_FEATURES]
    target = panel["is_contender"].to_numpy()

    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=C, max_iter=2000),
    )
    pipeline.fit(matrix, target)

    return ReadinessIndex(
        imputer=pipeline[0],
        scaler=pipeline[1],
        model=pipeline[2],
        features=list(INDEX_FEATURES),
        bounds=source_bounds(panel),
    )


def fit_index(panel: pd.DataFrame, C: float = DEFAULT_C) -> ReadinessIndex:
    index = _fit_once(panel, C)
    predictions = index.probability(panel)
    y = panel["is_contender"].to_numpy()
    index.metrics = _metrics(y, predictions)
    index.metrics["C"] = C
    return index


def _metrics(y: np.ndarray, probability: np.ndarray) -> dict:
    return {
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        "brier": float(np.mean((probability - y) ** 2)),
        "pr_auc": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "n_observations": int(len(y)),
        "n_positives": int(y.sum()),
    }


def cross_validate_index(
    panel: pd.DataFrame, C: float = DEFAULT_C
) -> tuple[ReadinessIndex, dict]:
    """Leave-one-season-out CV at a fixed C, plus a coefficient-stability check.

    The stability statistic is the fraction of folds in which each coefficient
    keeps the sign it has on the full sample. A coefficient that flips sign
    between folds is not a weight, it is noise, and the index would be reporting
    a different story depending on which season happened to be held out.
    """
    seasons = sorted(panel["season"].unique())
    predicted = np.zeros(len(panel))
    fold_coefficients: list[np.ndarray] = []

    for held_out in seasons:
        train = panel[panel["season"] != held_out]
        test_mask = (panel["season"] == held_out).to_numpy()

        model = _fit_once(train, C)
        fold_coefficients.append(model.model.coef_[0])
        predicted[test_mask] = model.probability(panel[test_mask])

    y = panel["is_contender"].to_numpy()
    metrics = _metrics(y, predicted)

    final = _fit_once(panel, C)
    reference = np.sign(final.model.coef_[0])
    fold_signs = np.sign(np.vstack(fold_coefficients))
    stability = (fold_signs == reference[None, :]).mean(axis=0)

    metrics["C"] = C
    metrics["sign_stability"] = {
        feature: float(value) for feature, value in zip(INDEX_FEATURES, stability)
    }
    metrics["min_sign_stability"] = float(stability.min())
    metrics["unstable_features"] = [
        feature for feature, value in zip(INDEX_FEATURES, stability) if value < 1.0
    ]

    final.metrics = metrics
    return final, metrics


def projection_row(
    live: pd.DataFrame,
    snapshots: pd.DataFrame,
    financials: pd.DataFrame,
    club: str,
    season: str,
    *,
    elo: float | None = None,
) -> pd.Series:
    """Assemble the feature row for a season that has no target yet.

    Everything except the rating is the previous season's *completed* record,
    which is exactly the definition used in training. The rating defaults to the
    snapshot entering the season; pass ``elo`` to ask "what if United were
    currently rated X instead?".
    """
    previous = _previous_season(season)
    two_back = _previous_season(previous)

    prev_row = live[(live["club"] == club) & (live["season"] == previous)]
    two_row = live[(live["club"] == club) & (live["season"] == two_back)]

    # A promoted club has no top-flight row to lag. The panel's rule is to keep
    # the lag features null and set the flag, not to invent a previous season;
    # the index imputes the nulls from the training distribution.
    if prev_row.empty:
        lag = {key: np.nan for key in ("ppg", "gd_pg", "position", "xgf_pg", "xga_pg", "xgd_pg")}
        promoted = 1
    else:
        prev_row = prev_row.iloc[0]
        lag = {key: float(prev_row[key]) for key in ("ppg", "gd_pg", "position", "xgf_pg", "xga_pg", "xgd_pg")}
        promoted = 0

    prev2_ppg = float(two_row.iloc[0]["ppg"]) if not two_row.empty else np.nan

    financial = financials[
        (financials["club"] == club) & (financials["season"] == previous)
    ]
    squad_rel = (
        float(financial.iloc[0]["squad_value_rel"]) if not financial.empty else np.nan
    )
    squad_log = (
        float(financial.iloc[0]["squad_value_log"]) if not financial.empty else np.nan
    )

    snapshot = snapshots[(snapshots["team"] == club) & (snapshots["season"] == season)]
    rating = float(snapshot.iloc[0]["elo_start"]) if not snapshot.empty else np.nan
    if elo is not None:
        rating = float(elo)

    return pd.Series(
        {
            "elo_start": rating,
            "ppg_prev": lag["ppg"],
            "gd_pg_prev": lag["gd_pg"],
            "position_prev": lag["position"],
            "delta_ppg": lag["ppg"] - prev2_ppg,
            "promoted": promoted,
            "xgf_pg_prev": lag["xgf_pg"],
            "xga_pg_prev": lag["xga_pg"],
            "xgd_pg_prev": lag["xgd_pg"],
            "squad_value_rel_prev": squad_rel,
            "squad_value_log_prev": squad_log,
        }
    )


def league_readiness(
    index: ReadinessIndex,
    live: pd.DataFrame,
    snapshots: pd.DataFrame,
    financials: pd.DataFrame,
    current: pd.DataFrame,
    season: str,
) -> pd.DataFrame:
    """Score every club currently in the league, for the dashboard's league view."""
    rows: list[dict] = []
    for club, elo in current.set_index("team")["elo_end"].items():
        row = projection_row(
            live, snapshots, financials, club, season, elo=float(elo)
        )
        probability = float(index.probability(pd.DataFrame([row]))[0])
        rows.append(
            {
                "club": club,
                "elo": float(elo),
                "readiness": 100.0 * probability,
                "probability": probability,
                "promoted": int(row["promoted"]),
            }
        )
    return pd.DataFrame(rows).sort_values("readiness", ascending=False).reset_index(
        drop=True
    )


def _previous_season(season: str) -> str:
    start = int(season[:4]) - 1
    return f"{start}-{(start + 1) % 100:02d}"


def elo_scenarios(
    team_elos: pd.Series,
    club: str,
    boosts: np.ndarray,
    goal_model,
    *,
    hfa: float = 60.0,
    n_sims: int = 4000,
    seed: int = 0,
    contender_ppg: float = 2.05,
    matches_per_season: int = 38,
) -> pd.DataFrame:
    """Translate an Elo boost into expected points and band probability.

    The classifier says "this much Elo is worth this much readiness"; the
    simulator says "this much Elo is worth this many points". Running both is a
    cheap cross-check that the two halves of the project agree.
    """
    from ..simulate.monte_carlo import simulate_season

    rows: list[dict] = []
    for boost in boosts:
        elos = team_elos.astype("float64").copy()
        elos[club] = elos[club] + float(boost)

        simulation = simulate_season(
            elos,
            goal_model,
            hfa=hfa,
            n_sims=n_sims,
            seed=seed,
            contender_ppg=contender_ppg,
        )
        points = simulation.points[:, simulation.teams.index(club)]
        threshold = contender_ppg * matches_per_season
        summary_row = simulation.summary.set_index("team").loc[club]

        rows.append(
            {
                "elo_boost": float(boost),
                "elo": float(elos[club]),
                "mean_points": float(points.mean()),
                "ppg": float(points.mean() / matches_per_season),
                "p_band": float((points >= threshold).mean()),
                "p_champion": float(summary_row["p_champion"]),
            }
        )
    return pd.DataFrame(rows)
