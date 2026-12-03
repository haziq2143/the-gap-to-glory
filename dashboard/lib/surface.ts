import type { SurfaceCell, SurfaceData } from "@/lib/data";

export type SurfaceMode = "top6" | "all";

function nearest(values: number[], value: number): number {
  let best = values[0];
  for (const candidate of values) {
    if (Math.abs(candidate - value) < Math.abs(best - value)) best = candidate;
  }
  return best;
}

function bracket(values: number[], value: number): [number, number, number] {
  const sorted = [...values].sort((a, b) => a - b);
  if (value <= sorted[0]) return [sorted[0], sorted[0], 0];
  if (value >= sorted[sorted.length - 1]) {
    const last = sorted[sorted.length - 1];
    return [last, last, 0];
  }
  for (let i = 0; i < sorted.length - 1; i += 1) {
    if (value >= sorted[i] && value <= sorted[i + 1]) {
      const span = sorted[i + 1] - sorted[i];
      return [sorted[i], sorted[i + 1], span === 0 ? 0 : (value - sorted[i]) / span];
    }
  }
  return [sorted[0], sorted[0], 0];
}

function cellAt(
  cells: SurfaceCell[],
  united: number,
  rival: number
): SurfaceCell | undefined {
  return cells.find(
    (cell) => cell.united_boost === united && cell.rival_boost === rival
  );
}

function blend(a: SurfaceCell, b: SurfaceCell, t: number): SurfaceCell {
  const mix = (key: keyof SurfaceCell) =>
    (a[key] as number) + ((b[key] as number) - (a[key] as number)) * t;
  return {
    ...a,
    united_boost: mix("united_boost"),
    rival_boost: mix("rival_boost"),
    elo: mix("elo"),
    p_champion: mix("p_champion"),
    p_band: mix("p_band"),
    p_top4: mix("p_top4"),
    mean_points: mix("mean_points"),
    ppg: mix("ppg"),
  };
}

/**
 * Sample the surface at any point. The sliders move in grid steps, so this is
 * normally an exact lookup; bilinear interpolation is there so the number stays
 * sensible if the step ever changes.
 */
export function sampleSurface(
  data: SurfaceData,
  mode: SurfaceMode,
  unitedBoost: number,
  rivalBoost: number
): SurfaceCell {
  const cells = data.surface.filter((cell) => cell.rival_mode === mode);

  const [u0, u1, tu] = bracket(data.axes.united_boosts, unitedBoost);
  const [r0, r1, tr] = bracket(data.axes.rival_boosts, rivalBoost);

  const at = (u: number, r: number): SurfaceCell => {
    const found = cellAt(cells, u, r);
    if (found) return found;
    // Fall back to the nearest node rather than inventing a value.
    const nu = nearest(data.axes.united_boosts, u);
    const nr = nearest(data.axes.rival_boosts, r);
    return cellAt(cells, nu, nr) ?? cells[0];
  };

  if (tu === 0 && tr === 0) return at(u0, r0);

  const bottom = blend(at(u0, r0), at(u1, r0), tu);
  const top = blend(at(u0, r1), at(u1, r1), tu);
  return blend(bottom, top, tr);
}

/** The no-response counterfactual at the same United boost. */
export function noResponse(
  data: SurfaceData,
  mode: SurfaceMode,
  unitedBoost: number
): SurfaceCell {
  return sampleSurface(data, mode, unitedBoost, 0);
}

export function heatColor(value: number, max: number): string {
  const t = Math.max(0, Math.min(1, max === 0 ? 0 : value / max));
  const stops: Array<[number, [number, number, number]]> = [
    [0.0, [23, 25, 32]],
    [0.08, [58, 32, 38]],
    [0.2, [110, 42, 48]],
    [0.4, [176, 58, 63]],
    [0.62, [229, 72, 77]],
    [0.82, [242, 160, 61]],
    [1.0, [247, 205, 120]],
  ];
  let low = stops[0];
  let high = stops[stops.length - 1];
  for (let i = 0; i < stops.length - 1; i += 1) {
    if (t >= stops[i][0] && t <= stops[i + 1][0]) {
      low = stops[i];
      high = stops[i + 1];
      break;
    }
  }
  const span = high[0] - low[0];
  const local = span === 0 ? 0 : (t - low[0]) / span;
  const channels = low[1].map((channel, index) =>
    Math.round(channel + (high[1][index] - channel) * local)
  );
  return `rgb(${channels[0]}, ${channels[1]}, ${channels[2]})`;
}
