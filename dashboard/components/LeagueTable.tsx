"use client";

import { clubName, readiness } from "@/lib/data";
import { elo, score } from "@/lib/format";

const MAX = Math.max(...readiness.league.map((row) => row.readiness));

export function LeagueTable() {
  return (
    <div className="table-wrap league-wrap">
      <table className="data-table league-table">
        <thead>
          <tr>
            <th className="num">#</th>
            <th>Club</th>
            <th className="num">Elo</th>
            <th>Readiness</th>
            <th className="num">/100</th>
          </tr>
        </thead>
        <tbody>
          {readiness.league.map((row, index) => {
            const united = row.club === readiness.club;
            return (
              <tr key={row.club} className={united ? "highlight-row" : ""}>
                <td className="num muted">{index + 1}</td>
                <td>
                  {clubName(row.club)}
                  {row.promoted ? <span className="tag tag-neutral">promoted</span> : null}
                  {united ? <span className="tag tag-hot">subject</span> : null}
                </td>
                <td className="num">{elo(row.elo)}</td>
                <td className="bar-cell wide">
                  <span className="bar">
                    <span
                      className={`bar-fill ${united ? "bar-red" : "bar-muted"}`}
                      style={{ width: `${Number(((row.readiness / MAX) * 100).toFixed(2))}%` }}
                    />
                  </span>
                </td>
                <td className="num">{score(row.readiness)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
