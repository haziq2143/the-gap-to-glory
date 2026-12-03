"use client";

import { ablation, cv, forward, type Metrics } from "@/lib/data";

const ABLATION_LABELS: Record<string, string> = {
  elo: "Elo",
  "elo+form": "+ form",
  "elo+form+xg": "+ expected goals",
  "elo+form+xg+market": "+ nilai pasar",
  all: "+ stabilitas manajer",
  "only form": "Hanya form",
  "only xg": "Hanya xG",
  "only market": "Hanya nilai pasar",
  "only managers": "Hanya stabilitas manajer",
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
    { label: "XGBoost (11 fitur)", metrics: cv.xgboost },
    { label: "Logistik hanya-Elo", metrics: cv.elo_only },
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
          <h3>CV leave-one-season-out</h3>
          <p>
            {cv.n_observations} club-season · {cv.n_positives} kontender ·{" "}
            {cv.n_seasons} musim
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
          XGBoost mengalahkan baseline rating sebesar {cvEdge.toFixed(4)} log
          loss. Baseline menang di ROC-AUC. Dengan {cv.n_positives} positif, itu
          keunggulan kecil, bukan penobatan.
        </p>
      </article>

      <article className="card">
        <header className="card-head">
          <h3>Forward test</h3>
          <p>Dilatih sampai 2023/24, diuji pada dua musim yang belum terlihat</p>
        </header>
        <div className="table-wrap">
          <table className="data-table compact">
            <thead>
              <tr>
                <th>Musim</th>
                <th className="num">Pos.</th>
                <th className="num">XGB</th>
                <th className="num">Elo</th>
                <th className="num">Dasar</th>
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
          Model menang di 2024/25, kalah di 2025/26, dan menang secara gabungan.
          Dengan tiga kasus positif, keunggulan gabungan {pooledEdge.toFixed(3)}{" "}
          tidak signifikan secara statistik. Tabel ini adalah uji kredibilitas
          proyek, bukan lap kemenangan.
        </p>
      </article>

      <article className="card">
        <header className="card-head">
          <h3>Ablasi blok fitur</h3>
          <p>Nested CV; setiap blok ditambahkan di atas blok sebelumnya</p>
        </header>
        <div className="table-wrap">
          <table className="data-table compact">
            <thead>
              <tr>
                <th>Fitur</th>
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
          Nilai pasar adalah satu-satunya blok dengan keuntungan marginal nyata.
          Setelah tujuh sel xG rusak dihapus, expected goals menambah{" "}
          {xgOnTop === null ? "—" : xgOnTop.toFixed(4)} di atas form — form sudah
          mengandung selisih gol, dan xGD mengikutinya di 0.92. Stabilitas
          manajer membuat model lebih buruk dan dikeluarkan.
        </p>
      </article>

      <article className="card">
        <header className="card-head">
          <h3>Setiap blok sendirian</h3>
          <p>Nested CV yang sama, tanpa fitur lain</p>
        </header>
        <div className="table-wrap">
          <table className="data-table compact">
            <thead>
              <tr>
                <th>Blok</th>
                <th className="num">Fitur</th>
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
          Stabilitas manajer sendirian hampir tidak lebih baik dari koin. Sebuah
          fitur yang menarik bukan bukti bahwa ia memprediksi sesuatu.
        </p>
      </article>
    </div>
  );
}
