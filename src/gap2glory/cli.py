"""Command-line entry point.

    python -m gap2glory ingest
    python -m gap2glory elo
    python -m gap2glory fit
    python -m gap2glory backtest --season 2023-24
    python -m gap2glory simulate --season 2024-25 --from-season 2023-24
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    BACKTEST_SEASON,
    HOME_LEAGUE,
    OUTPUT_DIR,
    PROCESSED_DIR,
    WINDOW_END,
    WINDOW_START,
)
from .features.elo import EloConfig, compute_elo, load_elo, save_elo
from .features.standings import league_table
from .ingest.footballdata import build_matches, load_matches, save_matches
from .models.goal_model import fit_goal_model
from .simulate.monte_carlo import simulate_season


def previous_season(season: str) -> str:
    start = int(season[:4]) - 1
    return f"{start}-{(start + 1) % 100:02d}"


def _load_or_fail() -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        return load_elo()
    except FileNotFoundError as exc:
        raise SystemExit(f"{exc}\nRun `python -m gap2glory ingest` then `... elo` first.")


def cmd_ingest(args: argparse.Namespace) -> None:
    matches = build_matches(args.start, args.end, force=args.force)
    path = save_matches(matches)
    print(f"saved {path}")


def cmd_ingest_understat(args: argparse.Namespace) -> None:
    from .ingest.understat import build_understat_matches, save_understat

    reference = load_matches()
    matches = build_understat_matches(force=args.force, reference=reference)
    path = save_understat(matches)
    print(f"saved {path}")


def cmd_ingest_transfermarkt(args: argparse.Namespace) -> None:
    from .ingest.transfermarkt import build_features, save
    from .ingest.understat import load_understat

    reference = load_understat()
    recent_path = PROCESSED_DIR / "epl_recent.parquet"
    if recent_path.exists():
        recent = pd.read_parquet(recent_path)
        reference = pd.concat([reference, recent], ignore_index=True)

    features, mapping = build_features(reference)
    feature_path, map_path = save(features, mapping)
    print(f"transfermarkt: {len(features):,} club-seasons with squad value")
    print(f"  squad value coverage: {features['squad_value'].notna().mean():.1%}")
    print(f"  seasons: {features['season'].min()} - {features['season'].max()}")
    print(f"saved {feature_path}")
    print(f"saved {map_path}")


def cmd_ingest_recent(args: argparse.Namespace) -> None:
    from .ingest.epl_recent import build_recent, save_recent

    matches = build_recent(force=args.force)
    path = save_recent(matches)
    print(f"saved {path}")


def cmd_state(args: argparse.Namespace) -> None:
    """Extend the Elo history to the present and report the current state."""
    from .features.elo import EloConfig, compute_elo
    from .features.panel import unify_matches
    from .ingest.epl_recent import load_recent

    burn_in = load_matches()
    from .ingest.understat import load_understat

    history = unify_matches(burn_in, load_understat())
    recent = load_recent()
    history = pd.concat(
        [history[history["season"] <= "2023-24"], recent[history.columns]],
        ignore_index=True,
    ).sort_values(["season", "league", "date"])

    with_elo, snapshots = compute_elo(
        history.rename(columns={"home_club": "home_team", "away_club": "away_team"}),
        EloConfig(k=args.k, hfa=args.hfa),
    )
    with_elo = with_elo.rename(columns={"home_team": "home_club", "away_team": "away_club"})

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    state_path = PROCESSED_DIR / "elo_current.parquet"
    history_path = PROCESSED_DIR / "elo_history.parquet"
    last_season = snapshots["season"].max()
    current = snapshots[snapshots["season"] == last_season].copy()
    current.to_parquet(state_path, index=False)
    snapshots.to_parquet(history_path, index=False)

    print(f"\nElo history extended to {last_season} ({len(with_elo):,} matches)")
    print(f"saved {state_path}")
    print(f"saved {history_path}")

    top = current.sort_values("elo_end", ascending=False).head(10)
    print(f"\ntop ratings ({last_season}):")
    print(top[["league", "team", "elo_end", "matches"]].to_string(index=False))

    if "man_united" in set(current["team"]):
        row = current[current["team"] == "man_united"].iloc[0]
        print(f"\nman_united: Elo {row['elo_end']:.0f} after {int(row['matches'])} matches")


def cmd_panel(args: argparse.Namespace) -> None:
    from .features.panel import build_panel

    burn_in = load_matches()
    from .ingest.understat import load_understat

    understat = load_understat()
    financials = None
    financial_path = PROCESSED_DIR / "club_financials.parquet"
    if financial_path.exists():
        financials = pd.read_parquet(financial_path)

    recent = None
    recent_path = PROCESSED_DIR / "epl_recent.parquet"
    if recent_path.exists():
        recent = pd.read_parquet(recent_path)

    panel, aggregates, _ = build_panel(burn_in, understat, financials=financials)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    panel_path = PROCESSED_DIR / "panel.parquet"
    agg_path = PROCESSED_DIR / "club_seasons.parquet"
    panel.to_parquet(panel_path, index=False)
    aggregates.to_parquet(agg_path, index=False)

    print(f"panel: {len(panel):,} club-seasons, {panel['season'].nunique()} seasons")
    print(f"  contenders: {panel['is_contender'].sum()} "
          f"({panel['is_contender'].mean():.1%})")
    print(f"  promoted without history: {panel['promoted'].sum()}")
    print(f"  xG coverage in lag features: {panel['xgf_pg_prev'].notna().mean():.1%}")
    if "squad_value_rel_prev" in panel.columns:
        print(f"  market value coverage: {panel['squad_value_rel_prev'].notna().mean():.1%}")
    print(f"saved {panel_path}")
    print(f"saved {agg_path}")

    if args.live and recent is not None:
        live, live_aggregates, _ = build_panel(
            burn_in,
            understat,
            financials=financials,
            recent=recent,
            last_season="2025-26",
        )
        live_path = PROCESSED_DIR / "panel_live.parquet"
        live.to_parquet(live_path, index=False)
        extra = live[live["season"] > "2023-24"]
        print(f"\nlive panel: {len(live):,} club-seasons, "
              f"{live['season'].min()} - {live['season'].max()}")
        print(f"  new seasons: {extra['season'].nunique()} "
              f"({len(extra)} club-seasons, {int(extra['is_contender'].sum())} contenders)")
        print(f"  market value coverage: {extra['squad_value_rel_prev'].notna().mean():.1%}")
        print(f"saved {live_path}")


def cmd_train(args: argparse.Namespace) -> None:
    from .models.title_model import calibration_table, cross_validate, fit_final

    panel = pd.read_parquet(PROCESSED_DIR / "panel.parquet")
    result = cross_validate(panel)
    metrics = result.metrics

    print(f"\n=== Leave-one-season-out CV ===")
    print(f"observations: {metrics['n_observations']:,} | "
          f"contenders: {metrics['n_positives']} ({metrics['prior_only']['base_rate']:.1%}) | "
          f"seasons: {metrics['n_seasons']}")

    header = f"{'model':<12}{'log loss':>10}{'brier':>10}{'pr-auc':>10}{'roc-auc':>10}"
    print("\n" + header)
    print("-" * len(header))
    for name, label in [("xgboost", "XGBoost"), ("elo_only", "Elo only"), ("prior_only", "Base rate")]:
        m = metrics[name]
        print(f"{label:<12}{m['log_loss']:>10.4f}{m['brier']:>10.4f}"
              f"{m['pr_auc']:>10.4f}{m['roc_auc']:>10.4f}")

    print("\ncalibration (XGBoost):")
    print(calibration_table(result.predictions, "p_xgb").to_string(index=False))
    print("\ncalibration (Elo only):")
    print(calibration_table(result.predictions, "p_elo").to_string(index=False))

    model, importance = fit_final(panel)
    print("\nfeature importance (gain):")
    print(importance.to_string(index=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result.predictions.to_csv(OUTPUT_DIR / "cv_predictions.csv", index=False)
    importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    (OUTPUT_DIR / "cv_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(f"\nsaved {OUTPUT_DIR / 'cv_predictions.csv'}")
    print(f"saved {OUTPUT_DIR / 'cv_metrics.json'}")


def cmd_ablate(args: argparse.Namespace) -> None:
    from .models.title_model import ablation

    panel = pd.read_parquet(PROCESSED_DIR / "panel.parquet")
    table = ablation(panel)
    print("\n=== Feature-block ablation (nested leave-one-season-out) ===")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / "ablation.csv"
    table.to_csv(out, index=False)
    print(f"\nsaved {out}")


def cmd_forward(args: argparse.Namespace) -> None:
    from .models.title_model import calibration_table, forward_test

    train = pd.read_parquet(PROCESSED_DIR / "panel.parquet")
    live = pd.read_parquet(PROCESSED_DIR / "panel_live.parquet")
    test = live[live["season"] > "2023-24"].copy()

    predictions, metrics = forward_test(train, test)

    print("\n=== Forward test: train on 2015/16-2023/24, predict 2024/25-2025/26 ===")
    print(f"training club-seasons: {len(train):,} "
          f"({int(train['is_contender'].sum())} contenders)")
    print(f"test club-seasons: {len(test):,} "
          f"({int(test['is_contender'].sum())} contenders)")

    for season, block in metrics["by_season"].items():
        header = f"\n{season}  ({block['positives']} contenders in {block['n']} clubs)"
        print(header)
        print(f"  {'model':<10}{'log loss':>10}{'brier':>10}{'pr-auc':>10}{'roc-auc':>10}")
        for key, label in (("model", "XGBoost"), ("elo_only", "Elo only"), ("prior_only", "Base rate")):
            m = block[key]
            print(f"  {label:<10}{m['log_loss']:>10.4f}{m['brier']:>10.4f}"
                  f"{m['pr_auc']:>10.4f}{m['roc_auc']:>10.4f}")

    pooled = metrics["pooled"]
    print("\npooled")
    print(f"  {'model':<10}{'log loss':>10}{'brier':>10}{'pr-auc':>10}{'roc-auc':>10}")
    for key, label in (("model", "XGBoost"), ("elo_only", "Elo only"), ("prior_only", "Base rate")):
        m = pooled[key]
        print(f"  {label:<10}{m['log_loss']:>10.4f}{m['brier']:>10.4f}"
              f"{m['pr_auc']:>10.4f}{m['roc_auc']:>10.4f}")

    print("\ncalibration (XGBoost, pooled):")
    print(calibration_table(predictions, "p_model").to_string(index=False))

    man = predictions[predictions["club"] == "man_united"][
        ["season", "position", "points", "ppg", "is_contender", "p_model", "p_elo"]
    ]
    if not man.empty:
        print("\nmanchester united:")
        print(man.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / "forward_predictions.csv"
    predictions.to_csv(out, index=False)
    (OUTPUT_DIR / "forward_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(f"\nsaved {out}")


def cmd_readiness(args: argparse.Namespace) -> None:
    from .models.goal_model import fit_goal_model
    from .models.readiness import (
        cross_validate_index,
        elo_scenarios,
        league_readiness,
        projection_row,
    )

    panel = pd.read_parquet(PROCESSED_DIR / "panel.parquet")
    live = pd.read_parquet(PROCESSED_DIR / "panel_live.parquet")
    financials = pd.read_parquet(PROCESSED_DIR / "club_financials.parquet")
    snapshots = pd.read_parquet(PROCESSED_DIR / "elo_history.parquet")
    current = pd.read_parquet(PROCESSED_DIR / "elo_current.parquet")
    matches_with_elo, _ = load_elo()

    index, metrics = cross_validate_index(panel)

    club = args.club
    season = args.season
    rating = current.loc[current["team"] == club, "elo_end"]
    if rating.empty:
        raise SystemExit(f"{club} is not in the current Elo table")
    rating = float(rating.iloc[0])

    row_start = projection_row(live, snapshots, financials, club, season)
    row = projection_row(live, snapshots, financials, club, season, elo=rating)
    probability_start = float(index.probability(pd.DataFrame([row_start]))[0])
    probability = float(index.probability(pd.DataFrame([row]))[0])

    print("\n=== Title Readiness Index ===")
    print(f"leave-one-season-out: log loss {metrics['log_loss']:.4f} | "
          f"Brier {metrics['brier']:.4f} | PR-AUC {metrics['pr_auc']:.4f} | "
          f"ROC-AUC {metrics['roc_auc']:.4f}")
    print(f"C = {metrics['C']} (fixed for interpretability); "
          f"min sign stability {metrics['min_sign_stability']:.0%}")
    if metrics["unstable_features"]:
        print(f"  unstable across folds: {', '.join(metrics['unstable_features'])}")

    print(f"\n{club} {season}")
    print(f"  season start (Elo {row_start['elo_start']:.0f}): "
          f"readiness {100 * probability_start:.1f}/100")
    print(f"  current form (Elo {rating:.0f}): "
          f"readiness {100 * probability:.1f}/100")
    print("  index features: " + ", ".join(index.features))
    print(f"  weights: " + ", ".join(
        f"{f}={w:.2f}" for f, w in index.weights.items()
    ))

    print("\nfeature contributions (log-odds):")
    contributions = index.contributions(row)
    display = contributions.copy()
    display["value"] = display["value"].map(lambda v: f"{v:.3f}")
    print(display[["feature", "value", "coefficient", "log_odds", "share"]].to_string(
        index=False, float_format=lambda v: f"{v:.3f}"
    ))

    sensitivity = index.sensitivity(row)
    print("\nsensitivity (one feature at a time, others held fixed):")
    for target in (0.10, 0.25, 0.50):
        block = sensitivity[sensitivity["target"] == target]
        reachable = block[block["reachable"]].sort_values(
            "delta", key=np.abs
        )
        print(f"\n  target {target:.0%}")
        for entry in reachable.head(4).itertuples():
            print(f"    {entry.feature:<24} {entry.current:>8.3f} -> "
                  f"{entry.required:>8.3f}  (change {entry.delta:+.3f})")
        blocked = block[~block["reachable"]]
        if len(blocked):
            names = ", ".join(sorted(blocked["feature"]))
            print(f"    not reachable alone: {names}")

    league = league_readiness(
        index, live, snapshots, financials, current, season
    )
    print("\nleague readiness (current Elo):")
    print(league.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\nElo -> points, via the season simulator:")
    goal_model = fit_goal_model(matches_with_elo, hfa=args.hfa)
    team_elos = current.set_index("team")["elo_end"]
    boosts = np.arange(-100, 251, 50)
    scenarios = elo_scenarios(team_elos, club, boosts, goal_model, hfa=args.hfa)
    print(scenarios.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "readiness_index.json").write_text(
        json.dumps(
            {
                "club": club,
                "season": season,
                "elo": rating,
                "readiness": 100 * probability,
                "probability": probability,
                "readiness_start": 100 * probability_start,
                "probability_start": probability_start,
                "row": {k: float(v) for k, v in row.items()},
                "row_start": {k: float(v) for k, v in row_start.items()},
                "index": index.to_dict(),
                "contributions": contributions.to_dict(orient="records"),
                "sensitivity": sensitivity.to_dict(orient="records"),
                "elo_scenarios": scenarios.to_dict(orient="records"),
                "league": league.to_dict(orient="records"),
            },
            indent=2,
            default=float,
        ),
        encoding="utf-8",
    )
    contributions.to_csv(OUTPUT_DIR / "readiness_contributions.csv", index=False)
    sensitivity.to_csv(OUTPUT_DIR / "readiness_sensitivity.csv", index=False)
    scenarios.to_csv(OUTPUT_DIR / "elo_scenarios.csv", index=False)
    league.to_csv(OUTPUT_DIR / "readiness_league.csv", index=False)
    print(f"\nsaved {OUTPUT_DIR / 'readiness_index.json'}")
    print(f"saved {OUTPUT_DIR / 'readiness_sensitivity.csv'}")
    print(f"saved {OUTPUT_DIR / 'elo_scenarios.csv'}")


def cmd_surface(args: argparse.Namespace) -> None:
    from .models.goal_model import fit_goal_model
    from .models.response_surface import (
        elo_surface,
        rival_clubs,
        surface_matrix,
        value_elasticity,
    )

    panel = pd.read_parquet(PROCESSED_DIR / "panel.parquet")
    financials = pd.read_parquet(PROCESSED_DIR / "club_financials.parquet")
    current = pd.read_parquet(PROCESSED_DIR / "elo_current.parquet")
    matches_with_elo, _ = load_elo()

    team_elos = current.set_index("team")["elo_end"]
    if args.club not in team_elos.index:
        raise SystemExit(f"{args.club} is not in the current Elo table")

    goal_model = fit_goal_model(matches_with_elo, hfa=args.hfa)
    united_boosts = np.arange(0, args.max_boost + 1, args.step)
    rival_boosts = np.arange(0, args.max_rival + 1, args.step)

    surfaces: list[pd.DataFrame] = []
    rivals_by_mode: dict[str, list[str]] = {}
    for mode in ("top6", "all"):
        rivals = rival_clubs(team_elos, args.club, mode, args.rivals)
        rivals_by_mode[mode] = rivals
        surfaces.append(
            elo_surface(
                team_elos,
                args.club,
                united_boosts,
                rival_boosts,
                goal_model,
                rivals=rivals,
                rival_mode=mode,
                hfa=args.hfa,
                n_sims=args.sims,
                seed=args.seed,
            )
        )

    surface = pd.concat(surfaces, ignore_index=True)
    elasticity = value_elasticity(panel, financials)

    for mode in ("top6", "all"):
        block = surface[surface["rival_mode"] == mode]
        print(f"\n=== P(champion): United boost x rival boost ({mode}) ===")
        print(surface_matrix(block, "p_champion").to_string(float_format=lambda v: f"{v:.3f}"))
        print(f"\n=== P(contention band): ({mode}) ===")
        print(surface_matrix(block, "p_band").to_string(float_format=lambda v: f"{v:.3f}"))

    print("\nrival sets:")
    for mode, clubs in rivals_by_mode.items():
        print(f"  {mode}: {', '.join(clubs)}")

    print("\nvalue -> Elo bridge:")
    print(f"  slope {elasticity.slope:.1f} Elo per 1.0 log squad value "
          f"(R^2 {elasticity.r_squared:.3f}, n={elasticity.n_observations})")
    print(f"  +50% squad value ~ {elasticity.elo_for_multiplier(1.5):+.0f} Elo")
    print(f"  +100 Elo ~ {elasticity.multiplier_for_elo(100):.1f}x squad value")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    surface.to_csv(OUTPUT_DIR / "response_surface.csv", index=False)
    (OUTPUT_DIR / "response_surface.json").write_text(
        json.dumps(
            {
                "club": args.club,
                "elo": float(team_elos[args.club]),
                "axes": {
                    "united_boosts": [float(v) for v in united_boosts],
                    "rival_boosts": [float(v) for v in rival_boosts],
                    "step": float(args.step),
                },
                "rivals": rivals_by_mode,
                "elasticity": elasticity.to_dict(),
                "surface": surface.to_dict(orient="records"),
            },
            indent=2,
            default=float,
        ),
        encoding="utf-8",
    )
    print(f"\nsaved {OUTPUT_DIR / 'response_surface.csv'}")
    print(f"saved {OUTPUT_DIR / 'response_surface.json'}")


def cmd_elo(args: argparse.Namespace) -> None:
    matches = load_matches()
    config = EloConfig(k=args.k, hfa=args.hfa)
    with_elo, snapshots = compute_elo(matches, config)
    match_path, season_path = save_elo(with_elo, snapshots)
    print(f"elo config: K={config.k} HFA={config.hfa}")
    print(f"saved {match_path}")
    print(f"saved {season_path}")
    print(f"seasons: {snapshots['season'].nunique()}, teams: {len(snapshots):,}")


def cmd_fit(args: argparse.Namespace) -> None:
    with_elo, _ = _load_or_fail()
    window = with_elo[
        (with_elo["season"] >= WINDOW_START) & (with_elo["season"] <= args.until)
    ]
    model = fit_goal_model(window, hfa=args.hfa)

    print(f"fitted on {model.n_matches:,} matches ({WINDOW_START} .. {args.until})")
    print(f"  intercept      {model.intercept:+.4f} goals")
    print(f"  slope          {model.slope:+.4f} goals per 100 Elo")
    print(f"  total goals    {model.total_goals:.4f}")
    print(f"  R^2            {model.r_squared:.4f}")

    lam_h, lam_a = model.expected_goals([1500.0], [1500.0], args.hfa)
    print(f"  equal teams, home side:      {lam_h[0]:.2f} - {lam_a[0]:.2f}")
    lam_h, lam_a = model.expected_goals([1650.0], [1500.0], args.hfa)
    print(f"  150 Elo stronger at home:    {lam_h[0]:.2f} - {lam_a[0]:.2f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "goal_model.json"
    path.write_text(json.dumps(model.to_dict(), indent=2), encoding="utf-8")
    print(f"saved {path}")


def _season_standings(matches: pd.DataFrame, season: str, league: str) -> pd.DataFrame:
    subset = matches[(matches["season"] == season) & (matches["league"] == league)]
    if subset.empty:
        raise SystemExit(f"no matches for {season} {league}")
    return league_table(subset).set_index("team")


def run_backtest(
    season: str,
    with_elo: pd.DataFrame,
    snapshots: pd.DataFrame,
    *,
    hfa: float = 60.0,
    sims: int = 10_000,
    seed: int = 0,
    contender_ppg: float = 2.05,
) -> tuple[dict, pd.DataFrame]:
    """Simulate one held-out season and score the forecast against reality."""
    train_until = previous_season(season)
    window = with_elo[
        (with_elo["season"] >= WINDOW_START) & (with_elo["season"] <= train_until)
    ]
    model = fit_goal_model(window, hfa=hfa)

    entering = snapshots[(snapshots["season"] == season) & (snapshots["league"] == HOME_LEAGUE)]
    if entering.empty:
        raise SystemExit(f"no Elo snapshot for {season} {HOME_LEAGUE}")
    team_elos = entering.set_index("team")["elo_start"].sort_values(ascending=False)

    simulation = simulate_season(team_elos, model, hfa=hfa, n_sims=sims, seed=seed)
    actual = _season_standings(with_elo, season, HOME_LEAGUE)

    comparison = simulation.summary.copy()
    comparison["actual_position"] = comparison["team"].map(actual["position"])
    comparison["actual_points"] = comparison["team"].map(actual["points"])
    comparison["actual_ppg"] = comparison["team"].map(actual["ppg"])

    actual_champion = actual["position"].idxmin()
    actual_contenders = actual["ppg"] >= contender_ppg

    predicted = comparison.set_index("team")["p_contender"].reindex(actual.index)
    brier = float(((predicted - actual_contenders.reindex(actual.index).astype(float)) ** 2).mean())

    favourite = comparison.iloc[0]
    row = {
        "season": season,
        "train_matches": model.n_matches,
        "model_favourite": favourite["team"],
        "favourite_prob": float(favourite["p_champion"]),
        "actual_champion": actual_champion,
        "champion_prob": float(
            comparison.loc[comparison["team"] == actual_champion, "p_champion"].iloc[0]
        ),
        "actual_champion_position_in_model": int(
            comparison.reset_index(drop=True).index[comparison["team"] == actual_champion][0] + 1
        ),
        "hit": bool(favourite["team"] == actual_champion),
        "brier_contender": brier,
        "n_contenders": int(actual_contenders.sum()),
    }
    return row, comparison


def cmd_backtest(args: argparse.Namespace) -> None:
    with_elo, snapshots = _load_or_fail()
    row, comparison = run_backtest(
        args.season,
        with_elo,
        snapshots,
        hfa=args.hfa,
        sims=args.sims,
        seed=args.seed,
        contender_ppg=args.contender_ppg,
    )

    print(f"\n=== Backtest {row['season']} ({HOME_LEAGUE}) ===")
    print(f"simulations: {args.sims:,} | seed: {args.seed}")
    print(f"model favourite: {row['model_favourite']} ({row['favourite_prob']:.1%})")
    print(f"actual champion: {row['actual_champion']} "
          f"(model gave it {row['champion_prob']:.1%}, ranked "
          f"#{row['actual_champion_position_in_model']})")
    print(f"top-1 hit: {'YES' if row['hit'] else 'NO'}")
    print(f"Brier score, contender target: {row['brier_contender']:.4f}  (lower is better)")
    print()

    display = comparison[
        ["team", "p_champion", "p_top4", "p_contender", "mean_points", "actual_points", "actual_position"]
    ].copy()
    for col in ["p_champion", "p_top4", "p_contender"]:
        display[col] = (display[col] * 100).round(1)
    display["mean_points"] = display["mean_points"].round(1)
    print(display.to_string(index=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / f"backtest_{row['season']}.csv"
    comparison.to_csv(out, index=False)
    print(f"\nsaved {out}")


def cmd_backtest_all(args: argparse.Namespace) -> None:
    from .config import seasons_between

    with_elo, snapshots = _load_or_fail()
    seasons = seasons_between(args.start, args.end)

    rows = []
    for season in seasons:
        row, _ = run_backtest(
            season,
            with_elo,
            snapshots,
            hfa=args.hfa,
            sims=args.sims,
            seed=args.seed,
            contender_ppg=args.contender_ppg,
        )
        rows.append(row)
        print(
            f"{season}  fav={row['model_favourite']:<16} {row['favourite_prob']:6.1%}  "
            f"actual={row['actual_champion']:<16} p={row['champion_prob']:6.1%}  "
            f"hit={'Y' if row['hit'] else 'n'}  brier={row['brier_contender']:.4f}"
        )

    summary = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / "backtest_summary.csv"
    summary.to_csv(out, index=False)

    print()
    print(f"hit rate: {summary['hit'].mean():.1%} ({int(summary['hit'].sum())}/{len(summary)})")
    print(f"mean Brier (contender): {summary['brier_contender'].mean():.4f}")
    print(f"mean probability given to the eventual champion: {summary['champion_prob'].mean():.1%}")
    print(f"saved {out}")


def cmd_simulate(args: argparse.Namespace) -> None:
    with_elo, snapshots = _load_or_fail()
    window = with_elo[with_elo["season"] <= args.from_season]
    model = fit_goal_model(window, hfa=args.hfa)

    reference = snapshots[
        (snapshots["season"] == args.from_season) & (snapshots["league"] == HOME_LEAGUE)
    ]
    if reference.empty:
        raise SystemExit(f"no Elo snapshot for {args.from_season} {HOME_LEAGUE}")
    team_elos = reference.set_index("team")["elo_end"].sort_values(ascending=False)

    simulation = simulate_season(
        team_elos, model, hfa=args.hfa, n_sims=args.sims, seed=args.seed
    )

    print(f"\n=== Projection for {args.season} ===")
    print(f"seeded from end-of-{args.from_season} Elo")
    print("NOTE: promoted teams are not modelled; the 2023/24 Premier League "
          "composition is assumed.\n")

    display = simulation.summary[
        ["team", "p_champion", "p_top4", "p_relegation", "p_contender", "mean_points"]
    ].copy()
    for col in ["p_champion", "p_top4", "p_relegation", "p_contender"]:
        display[col] = (display[col] * 100).round(1)
    display["mean_points"] = display["mean_points"].round(1)
    print(display.to_string(index=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / f"projection_{args.season}.csv"
    simulation.summary.to_csv(out, index=False)
    print(f"\nsaved {out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gap2glory", description=__doc__)
    parser.add_argument("--hfa", type=float, default=60.0, help="home advantage in Elo points")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="download and normalise Big-5 results")
    p.add_argument("--start", default="1993-94")
    p.add_argument("--end", default=WINDOW_END)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("elo", help="compute Elo ratings and season snapshots")
    p.add_argument("--k", type=float, default=20.0)
    p.set_defaults(func=cmd_elo)

    p = sub.add_parser("ingest-understat", help="download Big-5 xG match data")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_ingest_understat)

    p = sub.add_parser(
        "ingest-transfermarkt", help="derive squad value and manager stability"
    )
    p.set_defaults(func=cmd_ingest_transfermarkt)

    p = sub.add_parser("ingest-recent", help="download Premier League 2024/25 onwards")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_ingest_recent)

    p = sub.add_parser("state", help="extend Elo ratings to the present")
    p.add_argument("--k", type=float, default=20.0)
    p.set_defaults(func=cmd_state)

    p = sub.add_parser("panel", help="build the lagged club-season modelling panel")
    p.add_argument(
        "--live", action="store_true", help="also build panel_live.parquet through 2025/26"
    )
    p.set_defaults(func=cmd_panel)

    p = sub.add_parser("train", help="cross-validate the contention classifier")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("ablate", help="attribute model gain to feature blocks")
    p.set_defaults(func=cmd_ablate)

    p = sub.add_parser(
        "forward", help="fit on history and score the 2024/25-2025/26 seasons"
    )
    p.set_defaults(func=cmd_forward)

    p = sub.add_parser("readiness", help="score a club's title readiness and sensitivity")
    p.add_argument("--club", default="man_united")
    p.add_argument("--season", default="2026-27")
    p.set_defaults(func=cmd_readiness)

    p = sub.add_parser(
        "surface", help="what-if grid: United's gain against a rival response"
    )
    p.add_argument("--club", default="man_united")
    p.add_argument("--sims", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--step", type=float, default=25.0)
    p.add_argument("--max-boost", type=float, default=250.0, dest="max_boost")
    p.add_argument("--max-rival", type=float, default=150.0, dest="max_rival")
    p.add_argument("--rivals", type=int, default=6)
    p.set_defaults(func=cmd_surface)

    p = sub.add_parser("fit", help="fit the Elo-to-goals model")
    p.add_argument("--until", default=WINDOW_END)
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("backtest", help="simulate a held-out season and score it")
    p.add_argument("--season", default=BACKTEST_SEASON)
    p.add_argument("--sims", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--contender-ppg", type=float, default=2.05, dest="contender_ppg")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("backtest-all", help="rolling-origin backtest across seasons")
    p.add_argument("--start", default="2015-16")
    p.add_argument("--end", default=WINDOW_END)
    p.add_argument("--sims", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--contender-ppg", type=float, default=2.05, dest="contender_ppg")
    p.set_defaults(func=cmd_backtest_all)

    p = sub.add_parser("simulate", help="project a future season")
    p.add_argument("--season", required=True)
    p.add_argument("--from-season", required=True, dest="from_season")
    p.add_argument("--sims", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_simulate)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
