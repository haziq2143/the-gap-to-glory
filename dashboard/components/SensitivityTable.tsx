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
      <div className="segmented" role="group" aria-label="Target probabilitas">
        {TARGETS.map((value) => (
          <button
            key={value}
            type="button"
            className={value === target ? "active" : ""}
            onClick={() => setTarget(value)}
          >
            {pct(value, 0)} peluang gelar
          </button>
        ))}
      </div>

      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Tuas</th>
              <th className="num">Sekarang</th>
              <th className="num">Dibutuhkan</th>
              <th className="num">Perubahan</th>
              <th>Putusan</th>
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
                    <span className="tag tag-good">dalam rentang historis</span>
                  ) : (
                    <span className="tag tag-bad">di luar rentang historis</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <p className="footnote">
        Satu tuas bergerak; tiga lainnya tetap persis di tempatnya. Ini jawaban
        ekuilibrium parsial — dalam kenyataan, kenaikan rating juga menghasilkan
        poin, dan belanja rival mengubah nilai skuad secara <em>relatif</em>.
        &ldquo;Rentang historis&rdquo; berarti nilai yang dibutuhkan muncul di
        suatu tempat dalam sampel latih 880 club-season.
      </p>
    </div>
  );
}
