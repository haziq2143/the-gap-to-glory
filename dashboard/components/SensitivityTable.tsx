"use client";

import { useState } from "react";
import { FEATURE_LABELS, readiness } from "@/lib/data";
import { featureDelta, featureValue, pct } from "@/lib/format";

const TARGETS = [0.1, 0.25, 0.5];

export function SensitivityTable() {
  const [target, setTarget] = useState(0.1);

  const rows = readiness.sensitivity
    .filter((row) => row.target === target)
    .sort((a, b) => Math.abs(a.delta) - Math.abs(b.delta));

  return (
    <div className="sensitivity">
      <div className="segmented" role="group" aria-label="Target probability">
        {TARGETS.map((value) => (
          <button
            key={value}
            type="button"
            className={value === target ? "active" : ""}
            onClick={() => setTarget(value)}
          >
            {pct(value, 0)} title probability
          </button>
        ))}
      </div>

      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Lever</th>
              <th className="num">Now</th>
              <th className="num">Needed</th>
              <th className="num">Change</th>
              <th>Verdict</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.feature}>
                <td>{FEATURE_LABELS[row.feature] ?? row.feature}</td>
                <td className="num">{featureValue(row.feature, row.current)}</td>
                <td className="num">{featureValue(row.feature, row.required)}</td>
                <td className="num">{featureDelta(row.feature, row.delta)}</td>
                <td>
                  {row.reachable ? (
                    <span className="tag tag-good">inside historical range</span>
                  ) : (
                    <span className="tag tag-bad">beyond historical range</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <p className="footnote">
        One lever moves; the other three stay exactly where they are. That is a
        partial-equilibrium answer — in reality a rating gain also produces
        points, and a rival&apos;s spending changes the <em>relative</em> squad
        value. &ldquo;Historical range&rdquo; means the required value appears
        somewhere in the 880-club-season training sample.
      </p>
    </div>
  );
}
