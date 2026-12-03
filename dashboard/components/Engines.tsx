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
              <th>United Elo</th>
              <th className="num">Index P(band)</th>
              <th>Index</th>
              <th className="num">Simulator P(band)</th>
              <th>Simulator</th>
              <th className="num">Simulator P(title)</th>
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
          <strong>The simulator is the forecast.</strong> It asks: given only
          ratings, how often does a 38-game season put this club over 2.05 PPG?
        </p>
        <p>
          <strong>The index is the decomposition.</strong> It also sees squad
          value and chance quality, which is why it is flatter: more credit than
          the simulator at the current rating, less at the top end. The
          empirical base rate for clubs entering a season at Elo 1650–1700 is{" "}
          <strong>11.6%</strong> (10 of 86), so neither engine is simply
          &ldquo;right&rdquo;.
        </p>
        <p>
          They are shown side by side and never averaged. A single blended
          number would hide the disagreement rather than explain it.
        </p>
      </div>
    </div>
  );
}
