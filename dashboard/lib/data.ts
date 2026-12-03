import ablationJson from "@/data/ablation.json";
import cvJson from "@/data/cv_metrics.json";
import forwardJson from "@/data/forward_metrics.json";
import readinessJson from "@/data/readiness_index.json";
import surfaceJson from "@/data/response_surface.json";

export type Contribution = {
  feature: string;
  value: number;
  z: number;
  coefficient: number;
  log_odds: number;
  share: number;
};

export type SensitivityRow = {
  feature: string;
  target: number;
  current: number;
  required: number;
  delta: number;
  reachable: boolean;
};

export type EloScenario = {
  elo_boost: number;
  elo: number;
  mean_points: number;
  ppg: number;
  p_band: number;
  p_champion: number;
};

export type LeagueRow = {
  club: string;
  elo: number;
  readiness: number;
  probability: number;
  promoted: number;
};

export type Metrics = {
  log_loss: number;
  brier: number;
  pr_auc: number;
  roc_auc: number;
  base_rate?: number;
};

export type IndexModel = {
  features: string[];
  coefficients: Record<string, number>;
  weights: Record<string, number>;
  intercept: number;
  bounds: Record<string, [number, number]>;
  log_features: Record<string, string>;
  scaler: { mean: number[]; scale: number[] };
  imputer: { statistics: (number | null)[] };
  metrics: Metrics & {
    C: number;
    min_sign_stability: number;
    n_observations: number;
    n_positives: number;
    unstable_features: string[];
  };
};

export type ReadinessData = {
  club: string;
  season: string;
  elo: number;
  readiness: number;
  probability: number;
  readiness_start: number;
  probability_start: number;
  row: Record<string, number>;
  row_start: Record<string, number>;
  index: IndexModel;
  contributions: Contribution[];
  sensitivity: SensitivityRow[];
  elo_scenarios: EloScenario[];
  league: LeagueRow[];
};

export type SurfaceCell = {
  club: string;
  rival_mode: "top6" | "all";
  n_rivals: number;
  united_boost: number;
  rival_boost: number;
  elo: number;
  p_champion: number;
  p_band: number;
  p_top4: number;
  mean_points: number;
  ppg: number;
};

export type SurfaceData = {
  club: string;
  elo: number;
  axes: {
    united_boosts: number[];
    rival_boosts: number[];
    step: number;
  };
  rivals: { top6: string[]; all: string[] };
  elasticity: {
    slope_elo_per_log_value: number;
    r_squared: number;
    n_observations: number;
    elo_per_50pct_value: number;
  };
  surface: SurfaceCell[];
};

export type AblationRow = {
  subset: string;
  kind: "cumulative" | "isolated";
  features: number;
  log_loss: number;
  brier: number;
  pr_auc: number;
  roc_auc: number;
};

export type CvMetrics = {
  xgboost: Metrics;
  elo_only: Metrics;
  prior_only: Metrics;
  n_observations: number;
  n_positives: number;
  n_seasons: number;
};

export type ForwardMetrics = {
  params: Record<string, number>;
  by_season: Record<
    string,
    {
      n: number;
      positives: number;
      model: Metrics;
      elo_only: Metrics;
      prior_only: Metrics;
    }
  >;
  pooled: {
    model: Metrics;
    elo_only: Metrics;
    prior_only: Metrics;
  };
};

export const readiness = readinessJson as unknown as ReadinessData;
export const surface = surfaceJson as unknown as SurfaceData;
export const cv = cvJson as unknown as CvMetrics;
export const forward = forwardJson as unknown as ForwardMetrics;
export const ablation = ablationJson as unknown as AblationRow[];

export const CLUB_NAMES: Record<string, string> = {
  arsenal: "Arsenal",
  man_city: "Manchester City",
  man_united: "Manchester United",
  liverpool: "Liverpool",
  chelsea: "Chelsea",
  tottenham: "Tottenham",
  newcastle: "Newcastle",
  brighton: "Brighton",
  aston_villa: "Aston Villa",
  bournemouth: "Bournemouth",
  brentford: "Brentford",
  crystal_palace: "Crystal Palace",
  everton: "Everton",
  fulham: "Fulham",
  leeds: "Leeds",
  nottm_forest: "Nottingham Forest",
  sunderland: "Sunderland",
  hull: "Hull City",
  coventry: "Coventry",
  ipswich: "Ipswich",
};

export function clubName(slug: string): string {
  if (CLUB_NAMES[slug]) return CLUB_NAMES[slug];
  return slug
    .split("_")
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

export const FEATURE_LABELS: Record<string, string> = {
  elo_start: "Elo rating",
  xgd_pg_prev: "xG difference / game",
  log_squad_value_rel_prev: "Squad value vs league median",
  promoted: "Newly promoted",
};

export const FEATURE_UNITS: Record<string, "elo" | "xg" | "multiple" | "flag"> = {
  elo_start: "elo",
  xgd_pg_prev: "xg",
  log_squad_value_rel_prev: "multiple",
  promoted: "flag",
};
