"use client";

import { ablation, cv, forward, type Metrics } from "@/lib/data";

const ABLATION_LABELS: Record<string, string> = {
  elo: "Elo",
  "elo+form": "+ form",
  "elo+form+xg": "+ expected goals",
  "elo+form+xg+market": "+ market value",
  all: "+ manager stability",
  "only form": "Form only",
  "only xg": "xG only",
  "only market": "Market value only",
  "only managers": "Manager stability only",
};

function best(values: number[], mode: "min" | "max"): number {
  return mode === "min" ? Math.min(...values) : Math.max(...values);
}

function MetricCells({ row, bestLogLoss }: { row: Metrics; bestLogLoss: number }) {
  return (
    <>
      <td className={`num ${row.log_loss === bestLogLoss ? "best" : ""}`}>
        {row.log_loss.toFixed(4)}
      </td>
      <td className="num">{row.brier.toFixed(4)}</td>
      <td className="num">{row.pr_auc.toFixed(4)}</td>
      <td className="num">{row.roc_auc.toFixed(4)}</td>
    </>
  );
}

export function Credibility() {
  const cvRows = [
    { label: "XGBoost (11 features)", metrics: cv.xgboost },
    { label: "Elo-only logistic", metrics: cv.elo_only },
    { label: "Base rate", metrics: cv.prior_only },
  ];
  const cvBest = best(cvRows.map((row) => row.metrics.log_loss), "min");

  const cumulative = ablation.filter((row) => row.kind === "cumulative");
  const isolated = ablation.filter((row) => row.kind === "isolated");
  const cumulativeBase = cumulative[0]?.log_loss ?? 0;
  const cvEdge = cv.elo_only.log_loss - cv.xgboost.log_loss;
  const pooledEdge = forward.pooled.elo_only.log_loss - forward.pooled.model.log_loss;
  const formRow = cumulative.find((row) => row.subset === "elo+form");
  const xgRow = cumulative.find((row) => row.subset === "elo+form+xg");
  const xgOnTop =
    formRow && xgRow ? formRow.log_loss - xgRow.log_loss : null;

  const forwardRows = [
    ...Object.entries(forward.by_season).map(([season, block]) => ({
      label: season,
      positives: block.positives,
      n: block.n,
      model: block.model,
      elo: block.elo_only,
      prior: block.prior_only,
    })),
    {
      label: "Pooled",
      positives: Object.values(forward.by_season).reduce(
        (sum, block) => sum + block.positives,
        0
      ),
      n: Object.values(forward.by_season).reduce(
        (sum, block) => sum + block.n,
        0
      ),
      model: forward.pooled.model,
      elo: forward.pooled.elo_only,
      prior: forward.pooled.prior_only,
    },
  ];

  return (
    <div className="credibility">
      <article className="card">
        <header className="card-head">
          <h3>Leave-one-season-out CV</h3>
          <p>
            {cv.n_observations} club-seasons · {cv.n_positives} contenders ·{" "}
            {cv.n_seasons} seasons
          </p>
        </header>
        <div className="table-wrap">
          <table className="data-table compact">
            <thead>
              <tr>
                <th>Model</th>
                <th className="num">Log loss</th>
                <th className="num">Brier</th>
                <th className="num">PR-AUC</th>
                <th className="num">ROC-AUC</th>
              </tr>
            </thead>
            <tbody>
              {cvRows.map((row) => (
                <tr key={row.label}>
                  <td>{row.label}</td>
                  <MetricCells row={row.metrics} bestLogLoss={cvBest} />
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="card-note">
          The forest beats the rating baseline by {cvEdge.toFixed(4)} of log
          loss. The baseline wins on ROC-AUC. With {cv.n_positives} positives,
          that is a small edge, not a coronation.
        </p>
      </article>

      <article className="card">
        <header className="card-head">
          <h3>Forward test</h3>
          <p>Trained through 2023/24, scored on two unseen seasons</p>
        </header>
        <div className="table-wrap">
          <table className="data-table compact">
            <thead>
              <tr>
                <th>Season</th>
                <th className="num">Pos.</th>
                <th className="num">XGB</th>
                <th className="num">Elo</th>
                <th className="num">Base</th>
              </tr>
            </thead>
            <tbody>
              {forwardRows.map((row) => {
                const loses = row.model.log_loss > row.elo.log_loss;
                return (
                  <tr key={row.label}>
                    <td>{row.label}</td>
                    <td className="num">{row.positives}</td>
                    <td className={`num ${loses ? "loses" : "wins"}`}>
                      {row.model.log_loss.toFixed(4)}
                    </td>
                    <td className="num">{row.elo.log_loss.toFixed(4)}</td>
                    <td className="num muted">{row.prior.log_loss.toFixed(4)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="card-note">
          The model wins 2024/25, loses 2025/26, and wins pooled. With three
          positive cases, the pooled edge of {pooledEdge.toFixed(3)} is not
          statistically meaningful. This table is the project&apos;s credibility
          test, not its victory lap.
        </p>
      </article>

      <article className="card">
        <header className="card-head">
          <h3>Feature-block ablation</h3>
          <p>Nested CV; each block added on top of the previous one</p>
        </header>
        <div className="table-wrap">
          <table className="data-table compact">
            <thead>
              <tr>
                <th>Features</th>
                <th className="num">Log loss</th>
                <th className="num">Δ vs Elo</th>
                <th className="num">PR-AUC</th>
              </tr>
            </thead>
            <tbody>
              {cumulative.map((row) => (
                <tr key={row.subset}>
                  <td>{ABLATION_LABELS[row.subset] ?? row.subset}</td>
                  <td className="num">{row.log_loss.toFixed(4)}</td>
                  <td className="num">
                    {row.log_loss === cumulativeBase
                      ? "—"
                      : `${row.log_loss - cumulativeBase > 0 ? "+" : ""}${(
                          row.log_loss - cumulativeBase
                        ).toFixed(4)}`}
                  </td>
                  <td className="num">{row.pr_auc.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="card-note">
          Market value is the only block with a real marginal gain. Once seven
          corrupt xG cells are removed, expected goals adds{" "}
          {xgOnTop === null ? "—" : xgOnTop.toFixed(4)} on top of form — form
          already contains goal difference, and xGD tracks it at 0.92. Manager
          stability makes the model worse and is excluded.
        </p>
      </article>

      <article className="card">
        <header className="card-head">
          <h3>Each block on its own</h3>
          <p>Same nested CV, no other features available</p>
        </header>
        <div className="table-wrap">
          <table className="data-table compact">
            <thead>
              <tr>
                <th>Block</th>
                <th className="num">Features</th>
                <th className="num">Log loss</th>
                <th className="num">PR-AUC</th>
              </tr>
            </thead>
            <tbody>
              {isolated.map((row) => (
                <tr key={row.subset}>
                  <td>{ABLATION_LABELS[row.subset] ?? row.subset}</td>
                  <td className="num">{row.features}</td>
                  <td className={`num ${row.log_loss > 0.25 ? "loses" : ""}`}>
                    {row.log_loss.toFixed(4)}
                  </td>
                  <td className="num">{row.pr_auc.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="card-note">
          Manager stability alone is barely better than a coin flip. A feature
          being interesting is not evidence that it predicts anything.
        </p>
      </article>
    </div>
  );
}
