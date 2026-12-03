import type { IndexModel } from "@/lib/data";

// A TypeScript port of the scoring half of models/readiness.py. The Python side
// exports its scaler and imputer statistics precisely so this can be exact
// rather than approximate: same design matrix, same standardisation, same
// sigmoid. Tests on the Python side pin the numbers; the dashboard only has to
// reproduce them.

export type Row = Record<string, number>;

export type ScoredContribution = {
  feature: string;
  value: number;
  z: number;
  coefficient: number;
  logOdds: number;
  share: number;
};

export type Score = {
  logOdds: number;
  probability: number;
  readiness: number;
  contributions: ScoredContribution[];
};

/** The untransformed value a reader recognises (e.g. 1.36x, not log 0.31). */
export function sourceValue(feature: string, row: Row, model: IndexModel): number {
  const source = model.log_features[feature];
  return source ? row[source] : row[feature];
}

/** Apply the log transform the index uses, then read the design value. */
function designValue(feature: string, row: Row, model: IndexModel): number {
  const source = model.log_features[feature];
  if (source) {
    const raw = row[source];
    return Math.log(Math.max(raw, 1e-6));
  }
  return row[feature];
}

export function scoreIndex(model: IndexModel, row: Row): Score {
  let logOdds = model.intercept;
  const contributions: ScoredContribution[] = [];

  model.features.forEach((feature, index) => {
    let x = designValue(feature, row, model);
    if (!Number.isFinite(x)) {
      const statistic = model.imputer.statistics[index];
      x = statistic === null ? 0 : statistic;
    }
    const z = (x - model.scaler.mean[index]) / model.scaler.scale[index];
    const contribution = model.coefficients[feature] * z;
    logOdds += contribution;
    contributions.push({
      feature,
      value: sourceValue(feature, row, model),
      z,
      coefficient: model.coefficients[feature],
      logOdds: contribution,
      share: 0,
    });
  });

  const total = contributions.reduce((sum, c) => sum + Math.abs(c.logOdds), 0);
  for (const contribution of contributions) {
    contribution.share = total === 0 ? 0 : Math.abs(contribution.logOdds) / total;
  }
  contributions.sort((a, b) => Math.abs(b.logOdds) - Math.abs(a.logOdds));

  const probability = 1 / (1 + Math.exp(-logOdds));
  return { logOdds, probability, readiness: 100 * probability, contributions };
}

/**
 * The value of one lever that would lift P(contention) to `target`, holding
 * everything else fixed — the same closed-form inversion as the Python index.
 * Returned on the source scale (Elo points, xGD per game, or a multiple of the
 * league median).
 */
export function requiredValue(
  model: IndexModel,
  row: Row,
  feature: string,
  target: number
): number {
  const index = model.features.indexOf(feature);
  if (index < 0) return Number.NaN;

  const coefficient = model.coefficients[feature];
  if (Math.abs(coefficient) < 1e-12) return Number.NaN;

  const scored = scoreIndex(model, row);
  const currentZ = scored.contributions.find((c) => c.feature === feature)?.z;
  const z = currentZ ?? 0;

  const targetLogOdds = Math.log(target / (1 - target));
  const rest = scored.logOdds - coefficient * z;
  const zRequired = (targetLogOdds - rest) / coefficient;
  const raw =
    model.scaler.mean[index] + model.scaler.scale[index] * zRequired;

  return model.log_features[feature] ? Math.exp(raw) : raw;
}
