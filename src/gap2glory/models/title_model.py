"""Title-contention classifier, with the only baseline that matters.

An Elo-only logistic regression is the honest comparator. If a gradient-boosted
model on eleven features cannot beat "just use the rating", the extra features
are decoration. Every reported number here is therefore paired with the
baseline's number for the same split.

Validation is leave-one-season-out, not k-fold: club-seasons inside a season
share a fixture graph and a common title race, so a random split leaks.
Hyperparameters are chosen in an *inner* loop on the training seasons only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ..features.panel import FEATURES, feature_matrix

RANDOM_STATE = 17

# Feature blocks, used for the ablation that attributes the gain.
ELO_BLOCK = ["elo_start"]
FORM_BLOCK = [
    "ppg_prev",
    "gd_pg_prev",
    "position_prev",
    "delta_ppg",
    "promoted",
]
XG_BLOCK = ["xgf_pg_prev", "xga_pg_prev", "xgd_pg_prev"]
MARKET_BLOCK = ["squad_value_rel_prev", "squad_value_log_prev"]
MANAGER_BLOCK = ["managers_prev", "manager_changed_prev"]

BASE_PARAMS = dict(
    learning_rate=0.04,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=2.0,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=RANDOM_STATE,
    n_jobs=4,
)

PARAM_GRID = [
    dict(n_estimators=n, max_depth=d, reg_lambda=lam)
    for n in (150, 400)
    for d in (2, 3)
    for lam in (1.5, 8.0)
]


@dataclass
class CVResult:
    predictions: pd.DataFrame
    metrics: dict = field(default_factory=dict)


def _brier(y_true: np.ndarray, probability: np.ndarray) -> float:
    return float(np.mean((probability - y_true) ** 2))


def _metrics(y_true: np.ndarray, probability: np.ndarray) -> dict:
    return {
        "log_loss": float(log_loss(y_true, probability, labels=[0, 1])),
        "brier": _brier(y_true, probability),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "base_rate": float(np.mean(y_true)),
    }


def _make_xgb(**overrides) -> XGBClassifier:
    return XGBClassifier(**{**BASE_PARAMS, **overrides})


def _inner_log_loss(train: pd.DataFrame, params: dict, features: list[str]) -> float:
    """Leave-one-season-out log loss inside a training fold."""
    seasons = sorted(train["season"].unique())
    matrix = feature_matrix(train, features)
    target = train["is_contender"].to_numpy()
    predicted = np.zeros(len(train))

    for season in seasons:
        mask = (train["season"] != season).to_numpy()
        model = _make_xgb(**params)
        model.fit(matrix[mask], target[mask])
        predicted[~mask] = model.predict_proba(matrix[~mask])[:, 1]

    return float(log_loss(target, predicted, labels=[0, 1]))


def _select_params(train: pd.DataFrame, features: list[str]) -> dict:
    scored = [(_inner_log_loss(train, params, features), params) for params in PARAM_GRID]
    return min(scored, key=lambda pair: pair[0])[1]


def _fit_elo_baseline(train: pd.DataFrame) -> object:
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    model.fit(train[["elo_start"]].astype("float64"), train["is_contender"].to_numpy())
    return model


def _fit_xgb(train: pd.DataFrame, features: list[str] | None = None) -> XGBClassifier:
    columns = FEATURES if features is None else features
    model = _make_xgb(**_select_params(train, columns))
    model.fit(feature_matrix(train, columns), train["is_contender"].to_numpy())
    return model


def cross_validate(
    panel: pd.DataFrame, features: list[str] | None = None
) -> CVResult:
    """Nested leave-one-season-out CV.

    Outer loop: hold out one season. Inner loop: choose hyperparameters by
    leave-one-season-out *within the remaining seasons only*. The held-out
    season therefore never influences model selection, which is the whole
    point — tuning on the evaluation split is the most common way a small
    football dataset produces a flattering scoreline.
    """
    columns = FEATURES if features is None else features
    seasons = sorted(panel["season"].unique())
    rows: list[pd.DataFrame] = []

    for held_out in seasons:
        train = panel[panel["season"] != held_out]
        test = panel[panel["season"] == held_out].copy()
        if test.empty:
            continue

        params = _select_params(train, columns)
        xgb = _make_xgb(**params)
        xgb.fit(feature_matrix(train, columns), train["is_contender"].to_numpy())
        baseline = _fit_elo_baseline(train)

        test["p_xgb"] = xgb.predict_proba(feature_matrix(test, columns))[:, 1]
        test["p_elo"] = baseline.predict_proba(test[["elo_start"]].astype("float64"))[:, 1]
        test["p_prior"] = train["is_contender"].mean()
        test["selected_params"] = str(params)
        rows.append(
            test[
                ["season", "league", "club", "position", "ppg", "points", "is_contender",
                 "p_xgb", "p_elo", "p_prior", "selected_params"]
            ]
        )

    predictions = pd.concat(rows, ignore_index=True)
    y = predictions["is_contender"].to_numpy()

    metrics = {
        "xgboost": _metrics(y, predictions["p_xgb"].to_numpy()),
        "elo_only": _metrics(y, predictions["p_elo"].to_numpy()),
        "prior_only": _metrics(y, predictions["p_prior"].to_numpy()),
        "n_observations": int(len(predictions)),
        "n_positives": int(y.sum()),
        "n_seasons": int(predictions["season"].nunique()),
    }
    return CVResult(predictions=predictions, metrics=metrics)


def ablation(panel: pd.DataFrame) -> pd.DataFrame:
    """Attribute the gain to feature blocks, each under the same nested CV.

    Cumulative blocks answer "what does this block add on top of what came
    before"; the single-block rows answer "what can this block do alone".
    """
    blocks = {
        "elo": ELO_BLOCK,
        "form": FORM_BLOCK,
        "xg": XG_BLOCK,
        "market": MARKET_BLOCK,
        "managers": MANAGER_BLOCK,
    }
    cumulative = [
        ("elo", ["elo"]),
        ("elo+form", ["elo", "form"]),
        ("elo+form+xg", ["elo", "form", "xg"]),
        ("elo+form+xg+market", ["elo", "form", "xg", "market"]),
        ("all", ["elo", "form", "xg", "market", "managers"]),
    ]

    rows: list[dict] = []
    for label, names in cumulative:
        columns = _flatten(blocks, names)
        result = cross_validate(panel, columns)
        row = {"subset": label, "kind": "cumulative", "features": len(columns)}
        row.update(result.metrics["xgboost"])
        rows.append(row)

    for name, columns in blocks.items():
        if name == "elo":
            continue
        result = cross_validate(panel, columns)
        row = {"subset": f"only {name}", "kind": "isolated", "features": len(columns)}
        row.update(result.metrics["xgboost"])
        rows.append(row)

    columns = ["subset", "kind", "features", "log_loss", "brier", "pr_auc", "roc_auc"]
    return pd.DataFrame(rows)[columns]


def _flatten(blocks: dict[str, list[str]], names: list[str]) -> list[str]:
    columns: list[str] = []
    for name in names:
        columns.extend(blocks[name])
    return columns


def forward_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """Fit once on the training seasons and predict genuinely unseen seasons.

    This is the only test in the project where the evaluation seasons are not
    merely held out of a fold, but *later in time than every training row*. If
    the nested CV is optimistic, this is where it shows.
    """
    params = _select_params(train, FEATURES)
    model = _make_xgb(**params)
    model.fit(feature_matrix(train), train["is_contender"].to_numpy())
    baseline = _fit_elo_baseline(train)

    predictions = test.copy()
    predictions["p_model"] = model.predict_proba(feature_matrix(test))[:, 1]
    predictions["p_elo"] = baseline.predict_proba(test[["elo_start"]])[:, 1]
    predictions["p_prior"] = float(train["is_contender"].mean())

    metrics: dict = {"params": params, "by_season": {}}
    for season, group in predictions.groupby("season"):
        y = group["is_contender"].to_numpy()
        metrics["by_season"][season] = {
            "n": int(len(group)),
            "positives": int(y.sum()),
            "model": _metrics(y, group["p_model"].to_numpy()),
            "elo_only": _metrics(y, group["p_elo"].to_numpy()),
            "prior_only": _metrics(y, group["p_prior"].to_numpy()),
        }

    y = predictions["is_contender"].to_numpy()
    metrics["pooled"] = {
        "model": _metrics(y, predictions["p_model"].to_numpy()),
        "elo_only": _metrics(y, predictions["p_elo"].to_numpy()),
        "prior_only": _metrics(y, predictions["p_prior"].to_numpy()),
    }
    return predictions.sort_values(["season", "position"]).reset_index(drop=True), metrics


def calibration_table(predictions: pd.DataFrame, column: str, bins: int = 5) -> pd.DataFrame:
    """Observed contention rate against predicted probability."""
    frame = predictions.copy()
    frame["bucket"] = pd.cut(frame[column], bins=np.linspace(0, 1, bins + 1), include_lowest=True)
    table = (
        frame.groupby("bucket", observed=True)
        .agg(n=("is_contender", "size"), predicted=(column, "mean"), observed=("is_contender", "mean"))
        .reset_index()
    )
    return table


def fit_final(panel: pd.DataFrame) -> tuple[XGBClassifier, pd.DataFrame]:
    """Fit on everything, for use in forward projection."""
    model = _fit_xgb(panel)
    importance = pd.DataFrame(
        {
            "feature": FEATURES,
            "gain": model.feature_importances_,
        }
    ).sort_values("gain", ascending=False)
    return model, importance.reset_index(drop=True)
