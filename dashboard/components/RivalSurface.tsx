"use client";

import { Fragment, useState } from "react";
import { clubName, surface } from "@/lib/data";
import { pct } from "@/lib/format";
import { heatColor, sampleSurface, type SurfaceMode } from "@/lib/surface";

const MAX_HEAT = 0.6;

const PRESETS: Array<{
  label: string;
  united: number;
  rival: number;
  mode?: SurfaceMode;
}> = [
  { label: "Ceteris paribus", united: 0, rival: 0 },
  { label: "United +200", united: 200, rival: 0 },
  { label: "Both +100", united: 100, rival: 100 },
  { label: "United +200, rivals +100", united: 200, rival: 100 },
  { label: "United +250, rivals +150", united: 250, rival: 150 },
];

function points(value: number): string {
  const p = value * 100;
  return `${p > 0 ? "+" : ""}${p.toFixed(1)} pts`;
}

export function RivalSurface() {
  const [mode, setMode] = useState<SurfaceMode>("top6");
  const [unitedBoost, setUnitedBoost] = useState(0);
  const [rivalBoost, setRivalBoost] = useState(0);

  const cell = sampleSurface(surface, mode, unitedBoost, rivalBoost);
  const base = sampleSurface(surface, mode, unitedBoost, 0);
  const responseCost = cell.p_champion - base.p_champion;

  const rows = [...surface.axes.united_boosts].sort((a, b) => b - a);
  const columns = [...surface.axes.rival_boosts].sort((a, b) => a - b);
  const rivals = surface.rivals[mode];

  const exampleNoResponse = sampleSurface(surface, "top6", 200, 0);
  const exampleResponse = sampleSurface(surface, "top6", 200, 100);

  function applyPreset(preset: (typeof PRESETS)[number]) {
    setUnitedBoost(preset.united);
    setRivalBoost(preset.rival);
    if (preset.mode) setMode(preset.mode);
  }

  return (
    <div className="surface">
      <div className="surface-controls">
        <div className="segmented" role="group" aria-label="Rival set">
          <button
            type="button"
            className={mode === "top6" ? "active" : ""}
            onClick={() => setMode("top6")}
          >
            Top six rivals
          </button>
          <button
            type="button"
            className={mode === "all" ? "active" : ""}
            onClick={() => setMode("all")}
          >
            All nineteen
          </button>
        </div>

        <label className="slider">
          <span className="slider-top">
            <span className="slider-label">United&apos;s Elo gain</span>
            <span className="slider-value">+{unitedBoost}</span>
          </span>
          <input
            type="range"
            min={0}
            max={250}
            step={25}
            value={unitedBoost}
            aria-label="United Elo gain"
            onChange={(event) => setUnitedBoost(Number(event.target.value))}
          />
        </label>

        <label className="slider">
          <span className="slider-top">
            <span className="slider-label">Rivals&apos; Elo gain</span>
            <span className="slider-value">+{rivalBoost}</span>
          </span>
          <input
            type="range"
            min={0}
            max={150}
            step={25}
            value={rivalBoost}
            aria-label="Rival Elo gain"
            onChange={(event) => setRivalBoost(Number(event.target.value))}
          />
        </label>

        <div className="presets">
          {PRESETS.map((preset) => (
            <button
              key={preset.label}
              type="button"
              className="ghost"
              onClick={() => applyPreset(preset)}
            >
              {preset.label}
            </button>
          ))}
        </div>

        <div className="rival-list">
          <p className="mini-head">
            Responding clubs ({rivals.length})
          </p>
          <div className="chips">
            {rivals.map((rival) => (
              <span className="chip" key={rival}>
                {clubName(rival)}
              </span>
            ))}
          </div>
        </div>
      </div>

      <div className="surface-output">
        <div className="surface-headline">
          <div>
            <p className="stat-label">P(Premier League title)</p>
            <p className="surface-big">{pct(cell.p_champion)}</p>
            <p className="surface-sub">
              with rivals at +{rivalBoost} · no response would be{" "}
              {pct(base.p_champion)}
            </p>
          </div>
          <div className={`surface-cost ${responseCost < -0.005 ? "bad" : ""}`}>
            <span className="cost-label">Cost of the response</span>
            <span className="cost-value">{points(responseCost)}</span>
          </div>
        </div>

        <div className="surface-stats">
          <div>
            <span className="mini-label">P(contention band)</span>
            <strong>{pct(cell.p_band)}</strong>
          </div>
          <div>
            <span className="mini-label">P(top four)</span>
            <strong>{pct(cell.p_top4)}</strong>
          </div>
          <div>
            <span className="mini-label">Mean points</span>
            <strong>{cell.mean_points.toFixed(1)}</strong>
          </div>
          <div>
            <span className="mini-label">Implied PPG</span>
            <strong>{cell.ppg.toFixed(2)}</strong>
          </div>
        </div>

        <div className="heatmap-block">
          <div className="heatmap-title">
            <span>P(title) by United gain (rows) and rival gain (columns)</span>
            <span className="heatmap-legend">
              <span>0%</span>
              <span className="legend-bar" aria-hidden="true" />
              <span>60%+</span>
            </span>
          </div>

          <div
            className="heatmap"
            style={{
              gridTemplateColumns: `52px repeat(${columns.length}, minmax(0, 1fr))`,
            }}
          >
            <div className="heat-corner" />
            {columns.map((column) => (
              <div className="heat-head" key={`col-${column}`}>
                +{column}
              </div>
            ))}

            {rows.map((row) => (
              <Fragment key={`row-${row}`}>
                <div className="heat-head heat-row-head">+{row}</div>
                {columns.map((column) => {
                  const value = sampleSurface(surface, mode, row, column);
                  const selected =
                    row === unitedBoost && column === rivalBoost;
                  return (
                    <div
                      key={`${row}-${column}`}
                      className={`heat-cell ${selected ? "selected" : ""}`}
                      style={{ background: heatColor(value.p_champion, MAX_HEAT) }}
                      title={`United +${row}, rivals +${column}: ${pct(
                        value.p_champion
                      )} title, ${pct(value.p_band)} band`}
                    >
                      {value.p_champion >= 0.01
                        ? `${Math.round(value.p_champion * 100)}`
                        : ""}
                    </div>
                  );
                })}
              </Fragment>
            ))}
          </div>
          <p className="heat-axis-label">
            Rivals&apos; Elo gain → &nbsp;·&nbsp; United&apos;s Elo gain ↓
          </p>
        </div>

        <p className="footnote">
          {mode === "top6" ? (
            <>
              A +200 gain is worth {pct(exampleNoResponse.p_champion)} if nobody
              reacts, and {pct(exampleResponse.p_champion)} once the six rivals
              add +100 of their own. The rival response erases most of the
              transfer.
            </>
          ) : (
            <>
              A uniform rise for every rival is mathematically the same league as
              no rise at all: the model sees only Elo <em>differences</em>, so
              this surface is a perfect diagonal. That is the point of the
              toggle, not a bug.
            </>
          )}{" "}
          Every cell uses the same random seed, so cells differ only by ratings.
        </p>
      </div>
    </div>
  );
}
