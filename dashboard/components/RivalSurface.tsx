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
  { label: "Keduanya +100", united: 100, rival: 100 },
  { label: "United +200, rival +100", united: 200, rival: 100 },
  { label: "United +250, rival +150", united: 250, rival: 150 },
];

function points(value: number): string {
  const p = value * 100;
  return `${p > 0 ? "+" : ""}${p.toFixed(1)} poin`;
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
        <div className="segmented" role="group" aria-label="Set rival">
          <button
            type="button"
            className={mode === "top6" ? "active" : ""}
            onClick={() => setMode("top6")}
          >
            Enam rival teratas
          </button>
          <button
            type="button"
            className={mode === "all" ? "active" : ""}
            onClick={() => setMode("all")}
          >
            Sembilan belas klub
          </button>
        </div>

        <label className="slider">
          <span className="slider-top">
            <span className="slider-label">Kenaikan Elo United</span>
            <span className="slider-value">+{unitedBoost}</span>
          </span>
          <input
            type="range"
            min={0}
            max={250}
            step={25}
            value={unitedBoost}
            aria-label="Kenaikan Elo United"
            onChange={(event) => setUnitedBoost(Number(event.target.value))}
          />
        </label>

        <label className="slider">
          <span className="slider-top">
            <span className="slider-label">Kenaikan Elo rival</span>
            <span className="slider-value">+{rivalBoost}</span>
          </span>
          <input
            type="range"
            min={0}
            max={150}
            step={25}
            value={rivalBoost}
            aria-label="Kenaikan Elo rival"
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
            Klub yang merespons ({rivals.length})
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
            <p className="stat-label">P(gelar Premier League)</p>
            <p className="surface-big">{pct(cell.p_champion)}</p>
            <p className="surface-sub">
              dengan rival di +{rivalBoost} · tanpa respons menjadi{" "}
              {pct(base.p_champion)}
            </p>
          </div>
          <div className={`surface-cost ${responseCost < -0.005 ? "bad" : ""}`}>
            <span className="cost-label">Biaya respons rival</span>
            <span className="cost-value">{points(responseCost)}</span>
          </div>
        </div>

        <div className="surface-stats">
          <div>
            <span className="mini-label">P(band kontensi)</span>
            <strong>{pct(cell.p_band)}</strong>
          </div>
          <div>
            <span className="mini-label">P(empat besar)</span>
            <strong>{pct(cell.p_top4)}</strong>
          </div>
          <div>
            <span className="mini-label">Rata-rata poin</span>
            <strong>{cell.mean_points.toFixed(1)}</strong>
          </div>
          <div>
            <span className="mini-label">PPG tersirat</span>
            <strong>{cell.ppg.toFixed(2)}</strong>
          </div>
        </div>

        <div className="heatmap-block">
          <div className="heatmap-title">
            <span>P(gelar) menurut kenaikan United (baris) dan kenaikan rival (kolom)</span>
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
                      title={`United +${row}, rival +${column}: ${pct(
                        value.p_champion
                      )} gelar, ${pct(value.p_band)} band`}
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
            Kenaikan Elo rival → &nbsp;·&nbsp; Kenaikan Elo United ↓
          </p>
        </div>

        <p className="footnote">
          {mode === "top6" ? (
            <>
              Kenaikan +200 bernilai {pct(exampleNoResponse.p_champion)} jika
              tidak ada yang bereaksi, dan {pct(exampleResponse.p_champion)}{" "}
              setelah enam rival menambah +100 mereka sendiri. Respons rival
              menghapus sebagian besar transfer itu.
            </>
          ) : (
            <>
              Kenaikan seragam untuk setiap rival secara matematis sama dengan
              liga tanpa kenaikan: model hanya melihat <em>selisih</em> Elo, jadi
              permukaan ini adalah diagonal sempurna. Itu justru inti dari
              toggle ini, bukan bug.
            </>
          )}{" "}
          Setiap sel memakai random seed yang sama, jadi sel hanya berbeda
          karena rating.
        </p>
      </div>
    </div>
  );
}
