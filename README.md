# The Gap to Glory

**A probabilistic simulator of Manchester United's return to Premier League title contention.**

Not a prediction of *who* wins. A measurement of *how far away* a title is, and of what
would have to change to close the gap.

> **Status:** milestone 1 complete — the simulation spine runs end-to-end and is
> validated by a rolling-origin backtest. The XGBoost modelling layer, market-value
> features and the Next.js dashboard are milestone 2.

---

## The question

Manchester United last won the Premier League in 2012/13. Every summer since, the
club has been "one transfer window away". This project replaces that narrative with a
number, three components, and a distribution:

1. **Where is United now?** — a rating, on the same scale as every other Big-5 club.
2. **What is the gap?** — in Elo points, in expected points, in probability.
3. **What closes it?** — the transfer spend and the managerial stability that would
   move United's title probability from its current base rate to a target.

The headline output is not "United win in 2029". It is:

> *To reach a 25% title probability by 2029/30, United need roughly +N Elo, which has
> historically cost about €X in net spend — or Y points per game of on-pitch
> improvement, or some mix of both.*

## Results so far

Rolling-origin backtest: for each season from 2015/16 to 2023/24, the model is fitted
**only on prior seasons**, then asked to simulate the held-out season from the Elo
ratings entering it.

| Season  | Model favourite | P(fav) | Actual champion | P(champion) | Hit |
|---------|-----------------|--------|-----------------|-------------|-----|
| 2015/16 | Man City        | 39.8%  | Leicester       | 0.0%        | –   |
| 2016/17 | Arsenal         | 29.6%  | Chelsea         | 6.0%        | –   |
| 2017/18 | Chelsea         | 37.2%  | Man City        | 11.1%       | –   |
| 2018/19 | Man City        | 73.0%  | Man City        | 73.0%       | ✓   |
| 2019/20 | Man City        | 70.8%  | Liverpool       | 28.3%       | –   |
| 2020/21 | Liverpool       | 62.1%  | Man City        | 36.3%       | –   |
| 2021/22 | Man City        | 67.8%  | Man City        | 67.8%       | ✓   |
| 2022/23 | Man City        | 54.1%  | Man City        | 54.1%       | ✓   |
| 2023/24 | Man City        | 86.2%  | Man City        | 86.2%       | ✓   |

* **Top-1 hit rate:** 4/9 (44.4%) — against a uniform baseline of 5%.
* **Mean probability assigned to the eventual champion:** 40.3% — eight times the
  naive 1-in-20 baseline, without ever seeing that season's results.
* **Mean Brier score on the title-contention target:** 0.065.

Two results matter more than the hit rate, and both are in the honest column:

* **Leicester 2015/16 scored 0.0%.** No Elo-based model could have called it. That is
  the correct answer to a 5000-1 event, and pretending otherwise would be the actual
  red flag.
* **The model named Manchester City the favourite six times and was right four.** The
  failures are almost all cases where the title changed hands *within* the top three,
  which is exactly the regime the ensemble and XGBoost layers are meant to sharpen.

## Data

| Source | Covers | Used for |
|--------|--------|----------|
| [`footballcsv/cache.footballdata`](https://github.com/footballcsv/cache.footballdata) | Big-5 results, 1993/94 – 2023/24 | Match results, Elo, standings |

The archive holds **55,575 matches** across five leagues and 31 seasons. Every
artefact is derived from these files and regenerable with one command.

### Two substitutions, stated plainly

**ClubElo is not used.** `api.clubelo.com` is unreachable from the build environment
and no trustworthy historical mirror exists. Rather than block the project on an
external API, Elo is computed from scratch (`src/gap2glory/features/elo.py`). This is
a trade, not a free lunch:

* ratings are **league-internal**, so a 1600 in La Liga is not a 1600 in the Premier
  League. That is acceptable here because every feature and target is normalised
  *within league-season* before it is ever used.
* the upside is full reproducibility: the rating engine is a compact, auditable module
  running against a pinned git revision, not a downloaded snapshot.

**The 20-season window was reduced to 19 (2005/06 – 2023/24).** The mirror stops at
2023/24. Adding 2024/25 and 2025/26 requires a second source and is tracked as the
first task of milestone 2. The pipeline is season-agnostic — new seasons are a
one-line change to `config.py` plus an ingest run.

## Method

```
football-data CSVs
      │
      ▼
  Elo engine          World Football Elo, goal-margin weighted, K=20, HFA=60
      │               → 55,575 matches, 3,012 team-seasons
      ▼
  Goal model          GD = 0.091 + 0.452 × (Elo gap / 100)
      │               fitted on 34,519 matches, R² = 0.18
      ▼
  Monte Carlo         10,000 simulated seasons × 380 fixtures
      │               independent Poisson scorelines, points via matmul
      ▼
  Probabilities       P(title), P(top-4), P(relegation), P(contender)
```

The goal model is deliberately small and fully auditable: one least-squares fit with
two parameters, using only pre-match ratings so the fit is leak-free. It implies 1.53
goals for the home side versus 1.17 for the away side when the teams are equal, which
matches 20 seasons of Big-5 football.

The contention target is **2.05 points per game** (≈78 points over 38 games), not
"finished first". At least two teams clear that line in most seasons, which gives the
classifier a target with enough positives to learn from — the single most important
design change from the original plan.

### Performance

A full 10,000-iteration season simulation takes **~0.4 s**. Points are accumulated
with a single `(10k × 380) @ (380 × 20)` matrix product instead of 3.8 million
scatter-adds.

## Repository layout

```
src/gap2glory/
  config.py              paths, league registry, analysis windows
  ingest/footballdata.py download + normalise the match archive
  features/elo.py        Elo engine, pre-match ratings, season snapshots
  features/standings.py  final tables, tiebreaks, league-relative targets
  models/goal_model.py   Elo → expected goals
  simulate/monte_carlo.py season simulation
  cli.py                 command line entry point
tests/                   9 tests; unit tests run without any downloaded data
```

## Usage

```bash
python -m gap2glory ingest                      # download 155 league-seasons
python -m gap2glory elo                         # compute ratings
python -m gap2glory fit                         # inspect the goal model
python -m gap2glory backtest --season 2023-24   # single held-out season
python -m gap2glory backtest-all                # rolling-origin validation
python -m gap2glory simulate --season 2024-25 --from-season 2023-24
```

```bash
pytest -q
```

## Roadmap

**Milestone 2 — the modelling layer**
- xG / xGA and squad market value (Transfermarkt mirror), lagged by one season
- Title Readiness Index with *fitted* weights and a sensitivity report
- XGBoost against an Elo-only logistic baseline; report calibration, not accuracy
- Add 2024/25 – 2026/27 to the archive

**Milestone 3 — the product**
- Next.js dashboard consuming pre-computed JSON (no live Python backend)
- What-if simulator driven by a pre-computed response surface, not live simulation
- "Rival response" toggle: a transfer only helps relative to what everyone else spends
- Fan chart of P(title) by season, 2026/27 → 2033/34

## Known limitations

* Elo is league-internal; cross-league comparisons rely on within-league normalisation.
* Independent Poisson under-represents draws by ~1–2 percentage points versus Dixon-Coles.
* Promoted teams enter the simulation at the league's bottom Elo, not with a
  Championship-derived prior.
* Managerial tenure and squad age are not modelled yet — the two variables most often
  blamed for United's post-2013 decline.
