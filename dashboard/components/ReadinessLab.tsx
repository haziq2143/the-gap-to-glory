"use client";

import { useMemo, useState } from "react";
import { FEATURE_LABELS, readiness } from "@/lib/data";
import { requiredValue, scoreIndex } from "@/lib/index-model";
import { featureDelta, featureValue, pct, score, signed } from "@/lib/format";

const MODEL = readiness.index;
const LEVERS = MODEL.features.filter((feature) => feature !== "promoted");
const TARGET = 0.1;

const UNITED = {
  elo: readiness.row.elo_start,
  xgd: readiness.row.xgd_pg_prev,
  squad: readiness.row.squad_value_rel_prev,
  promoted: readiness.row.promoted >= 0.5,
};

const SEASON_START = {
  elo: readiness.row_start.elo_start,
  xgd: readiness.row_start.xgd_pg_prev,
  squad: readiness.row_start.squad_value_rel_prev,
  promoted: readiness.row_start.promoted >= 0.5,
};

function leverLabel(feature: string, value: number): string {
  if (feature === "promoted") {
    return value >= 0.5 ? "Newly promoted" : "Established club";
  }
  return FEATURE_LABELS[feature] ?? feature;
}

function Slider({
  label,
  value,
  min,
  max,
  step,
  display,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  display: string;
  onChange: (value: number) => void;
}) {
  return (
    <label className="slider">
      <span className="slider-top">
        <span className="slider-label">{label}</span>
        <span className="slider-value">{display}</span>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-label={label}
        onChange={(event) => onChange(Number(event.target.value))}
      />
      <span className="slider-scale">
        <span>{min}</span>
        <span>{max}</span>
      </span>
    </label>
  );
}

export function ReadinessLab() {
  const [elo, setElo] = useState(UNITED.elo);
  const [xgd, setXgd] = useState(UNITED.xgd);
  const [squad, setSquad] = useState(UNITED.squad);
  const [promoted, setPromoted] = useState(UNITED.promoted);

  const row = useMemo(
    () => ({
      ...readiness.row,
      elo_start: elo,
      xgd_pg_prev: xgd,
      squad_value_rel_prev: squad,
      promoted: promoted ? 1 : 0,
    }),
    [elo, xgd, squad, promoted]
  );

  const scored = useMemo(() => scoreIndex(MODEL, row), [row]);
  const delta = scored.readiness - readiness.readiness;
  const roundedDelta = Number(delta.toFixed(1));
  const maxAbs = Math.max(
    ...scored.contributions.map((contribution) => Math.abs(contribution.logOdds))
  );

  const requirements = useMemo(
    () =>
      LEVERS.map((feature) => {
        const required = requiredValue(MODEL, row, feature, TARGET);
        const current =
          feature === "elo_start"
            ? elo
            : feature === "xgd_pg_prev"
            ? xgd
            : squad;
        const [low, high] = MODEL.bounds[feature];
        return {
          feature,
          current,
          required,
          delta: required - current,
          reachable: required >= low && required <= high,
        };
      }),
    [row, elo, xgd, squad]
  );

  const alreadyThere = scored.probability >= TARGET;
  const ring = 2 * Math.PI * 52;
  // Round the dash length: Node and Chromium can differ in the last bit of a
  // float, which is enough to make React report a hydration mismatch on the
  // attribute string.
  const dash = Number((((scored.readiness / 100) * ring)).toFixed(2));
  const circumference = Number(ring.toFixed(2));

  function apply(preset: typeof UNITED) {
    setElo(preset.elo);
    setXgd(preset.xgd);
    setSquad(preset.squad);
    setPromoted(preset.promoted);
  }

  return (
    <div className="lab">
      <div className="lab-controls">
        <div className="lab-presets">
          <button type="button" className="ghost" onClick={() => apply(UNITED)}>
            United today
          </button>
          <button type="button" className="ghost" onClick={() => apply(SEASON_START)}>
            Season start
          </button>
        </div>

        <Slider
          label="Elo rating"
          value={elo}
          min={1400}
          max={1950}
          step={5}
          display={Math.round(elo).toString()}
          onChange={setElo}
        />
        <Slider
          label="xG difference per game"
          value={xgd}
          min={-1}
          max={2.1}
          step={0.05}
          display={`${xgd >= 0 ? "+" : ""}${xgd.toFixed(2)}`}
          onChange={setXgd}
        />
        <Slider
          label="Squad value vs league median"
          value={squad}
          min={0.2}
          max={8}
          step={0.05}
          display={`${squad.toFixed(2)}×`}
          onChange={setSquad}
        />

        <label className="switch">
          <input
            type="checkbox"
            checked={promoted}
            onChange={(event) => setPromoted(event.target.checked)}
          />
          <span className="switch-track" aria-hidden="true" />
          <span className="switch-label">Newly promoted</span>
        </label>

        <p className="lab-note">
          The score is a logistic regression, so the bars below add up exactly to
          the log-odds behind the number. Nothing is approximated.
        </p>
      </div>

      <div className="lab-output">
        <div className="lab-score">
          <div className="dial-wrap dial-wrap-sm">
            <svg viewBox="0 0 120 120" className="dial" role="img" aria-label={`Readiness ${score(scored.readiness)} out of 100`}>
              <circle className="dial-track" cx="60" cy="60" r="52" />
              <circle
                className="dial-fill"
                cx="60"
                cy="60"
                r="52"
                strokeDasharray={`${dash} ${circumference}`}
              />
            </svg>
            <div className="dial-center">
              <span className="dial-number">{score(scored.readiness)}</span>
              <span className="dial-unit">/ 100</span>
            </div>
          </div>
          <p className={`lab-delta ${roundedDelta >= 0 ? "up" : "down"}`}>
            {signed(roundedDelta, 1)} vs United today
          </p>
        </div>

        <div className="decomposition">
          <p className="mini-head">What makes up the score</p>
          {scored.contributions.map((contribution) => {
            const positive = contribution.logOdds >= 0;
            const width =
              maxAbs === 0 ? 0 : (Math.abs(contribution.logOdds) / maxAbs) * 100;
            const roundedWidth = Number(width.toFixed(2));
            return (
              <div className="decomp-row" key={contribution.feature}>
                <span className="decomp-label">
                  {leverLabel(contribution.feature, contribution.value)}
                  <span className="decomp-value">
                    {featureValue(contribution.feature, contribution.value)}
                  </span>
                </span>
                <span className="decomp-bar">
                  <span
                    className={`decomp-fill ${positive ? "pos" : "neg"}`}
                    style={{ width: `${roundedWidth}%` }}
                  />
                </span>
                <span className={`decomp-number ${positive ? "pos" : "neg"}`}>
                  {signed(contribution.logOdds, 2)}
                </span>
              </div>
            );
          })}
          <p className="decomp-foot">
            Intercept {MODEL.intercept.toFixed(2)} · log-odds{" "}
            {scored.logOdds.toFixed(2)} · P(contention) {pct(scored.probability)}
          </p>
        </div>

        <div className="requirements">
          <p className="mini-head">
            {alreadyThere
              ? "This scenario already clears 10%"
              : "To reach 10%, one lever at a time"}
          </p>
          {requirements.map((entry) => (
            <div className="req-row" key={entry.feature}>
              <span className="req-label">
                {FEATURE_LABELS[entry.feature] ?? entry.feature}
              </span>
              <span className="req-current">
                {featureValue(entry.feature, entry.current)}
              </span>
              <span className="req-arrow" aria-hidden="true">
                →
              </span>
              <span className={`req-target ${entry.reachable ? "" : "unreachable"}`}>
                {featureValue(entry.feature, entry.required)}
              </span>
              <span
                className={`req-delta ${entry.reachable ? "" : "unreachable"}`}
              >
                {entry.reachable
                  ? featureDelta(entry.feature, entry.delta)
                  : "out of range"}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
