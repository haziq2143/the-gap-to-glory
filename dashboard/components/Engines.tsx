"use client";

import { readiness } from "@/lib/data";
import { pct } from "@/lib/format";
import { scoreIndex } from "@/lib/index-model";

const MODEL = readiness.index;

export function Engines() {
  const rows = readiness.elo_scenarios.map((scenario) => {
    const indexProbability = scoreIndex(MODEL, {
      ...readiness.row,
      elo_start: scenario.elo,
    }).probability;
    return { ...scenario, indexProbability };
  });

  return (
    <div className="engines">
      <div className="table-wrap">
        <table className="data-table engines-table">
          <thead>
            <tr>
              <th>Elo United</th>
              <th className="num">P(band) indeks</th>
              <th>Indeks</th>
              <th className="num">P(band) simulator</th>
              <th>Simulator</th>
              <th className="num">P(gelar) simulator</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr
                key={row.elo_boost}
                className={row.elo_boost === 0 ? "highlight-row" : ""}
              >
                <td>
                  {Math.round(row.elo)}{" "}
                  <span className="muted">
                    ({row.elo_boost > 0 ? "+" : ""}
                    {row.elo_boost})
                  </span>
                </td>
                <td className="num">{pct(row.indexProbability)}</td>
                <td className="bar-cell">
                  <span className="bar">
                    <span
                      className="bar-fill bar-teal"
                      style={{ width: `${Number((row.indexProbability * 100).toFixed(2))}%` }}
                    />
                  </span>
                </td>
                <td className="num">{pct(row.p_band)}</td>
                <td className="bar-cell">
                  <span className="bar">
                    <span
                      className="bar-fill bar-red"
                      style={{ width: `${Number((row.p_band * 100).toFixed(2))}%` }}
                    />
                  </span>
                </td>
                <td className="num">{pct(row.p_champion)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="engine-notes">
        <p>
          <strong>Simulator adalah ramalan.</strong> Ia bertanya: dengan hanya
          rating, seberapa sering musim 38 laga menempatkan klub ini di atas 2.05
          PPG?
        </p>
        <p>
          <strong>Indeks adalah dekomposisi.</strong> Ia juga melihat nilai
          skuad dan kualitas peluang, makanya lebih datar: lebih banyak kredit
          daripada simulator pada rating saat ini, lebih sedikit di ujung atas.
          Base rate empiris untuk klub yang masuk musim di Elo 1650–1700 adalah{" "}
          <strong>11.6%</strong> (10 dari 86), jadi tidak ada mesin yang sekadar
          &ldquo;benar&rdquo;.
        </p>
        <p>
          Keduanya ditampilkan berdampingan dan tidak pernah dirata-ratakan. Satu
          angka campuran akan menyembunyikan perbedaan alih-alih menjelaskannya.
        </p>
      </div>
    </div>
  );
}
