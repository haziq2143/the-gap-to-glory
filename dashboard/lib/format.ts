export function pct(value: number, digits?: number): string {
  if (!Number.isFinite(value)) return "—";
  const points = value * 100;
  if (points === 0) return "0%";
  const places = digits ?? (Math.abs(points) < 0.1 ? 2 : 1);
  return `${points.toFixed(places)}%`;
}

export function score(value: number): string {
  if (!Number.isFinite(value)) return "—";
  return value.toFixed(1);
}

export function signed(value: number, digits = 1): string {
  if (!Number.isFinite(value)) return "—";
  // Round before looking at the sign. Node and Chromium can disagree in the
  // last bit of a computed float, which is enough to turn 0.0 into +0.0 and
  // trigger a React hydration mismatch.
  const rounded = Number(value.toFixed(digits));
  if (rounded === 0) return (0).toFixed(digits);
  return `${rounded > 0 ? "+" : ""}${rounded.toFixed(digits)}`;
}

export function elo(value: number): string {
  return Math.round(value).toLocaleString("en-GB");
}

export function featureValue(feature: string, value: number): string {
  if (!Number.isFinite(value)) return "—";
  if (feature === "elo_start") return elo(value);
  if (feature === "xgd_pg_prev") return `${value >= 0 ? "+" : ""}${value.toFixed(2)}`;
  if (feature === "log_squad_value_rel_prev") return `${value.toFixed(2)}×`;
  if (feature === "promoted") return value >= 0.5 ? "Ya" : "Tidak";
  return value.toFixed(2);
}

export function featureDelta(feature: string, delta: number): string {
  if (!Number.isFinite(delta)) return "—";
  if (feature === "elo_start") return signed(delta, 0);
  if (feature === "log_squad_value_rel_prev") return `${signed(delta, 2)}×`;
  return signed(delta, 2);
}
