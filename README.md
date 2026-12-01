# The Gap to Glory

**A probabilistic simulator of Manchester United's return to Premier League title contention.**

Not a prediction of *who* wins. A measurement of *how far away* a title is, and of what
would have to change to close the gap.

> **Status:** milestones 1 and 2 complete — the simulation spine and the modelling layer
> both run end-to-end, with a nested cross-validation, a feature ablation, and a genuine
> forward test on seasons the model never saw. The Next.js dashboard is milestone 3.

---

## The question

Manchester United last won the Premier League in 2012/13. Every summer since, the club
has been "one transfer window away". This project replaces that narrative with a number,
three components, and a distribution:

1. **Where is United now?** — a rating, on the same scale as every other Big-5 club.
2. **What is the gap?** — in Elo points, in expected points, in probability.
3. **What closes it?** — the transfer spend and the squad quality that would move
   United's title probability from its current base rate to a target.

The headline output is not "United win in 2029". It is:

> *To reach a 25% title probability by 2029/30, United need roughly +N Elo, which has
> historically cost about €X in net spend — or Y points per game of on-pitch
> improvement, or some mix of both.*

## What the data says today

As of the 2026/27 season (8 rounds played), United sit at **Elo 1667**, roughly **200
points** behind Arsenal (1867) and Manchester City (1866). In 2025/26 they finished
**third on 71 points** — back in the top three for the first time since 2022/23, but at
1.87 points per game, still below the 2.05 contention band. Third place and title
contention are not the same thing, and that distinction is the point of the project.

## Results

### 1. The contention classifier (nested leave-one-season-out CV)

880 Big-5 club-seasons, 2015/16 – 2023/24, 91 possessions of the contention band (10.3%).

| Model | Log loss | Brier | PR-AUC | ROC-AUC |
|-------|---------:|------:|-------:|--------:|
| XGBoost (11 features) | **0.1653** | **0.0461** | **0.7597** | 0.9284 |
| Elo-only logistic (the baseline) | 0.1685 | 0.0483 | 0.7090 | **0.9368** |
| Base rate | 0.3329 | 0.0928 | 0.0932 | 0.4504 |

Hyperparameters are selected by leave-one-season-out **inside the training fold**, so the
held-out season never influences model selection. That is why the numbers are smaller
than the ones a naive grid search produces — and why they can be trusted.

### 2. Where the gain comes from (ablation)

Each row is the same nested CV, with feature blocks added cumulatively.

| Features | Log loss | Δ vs Elo | Brier | PR-AUC |
|----------|---------:|---------:|------:|-------:|
| Elo only | 0.1782 | — | 0.0510 | 0.6490 |
| + form (PPG, GD, position, momentum) | 0.1767 | −0.0015 | 0.0512 | 0.6914 |
| + expected goals | 0.1722 | −0.0045 | 0.0487 | 0.7297 |
| + squad market value | **0.1653** | **−0.0129** | **0.0461** | **0.7597** |
| + managerial stability | 0.1651 | −0.0131 | 0.0459 | 0.7605 |

Isolated blocks tell the same story in reverse:

| Block alone | Log loss | Verdict |
|-------------|---------:|---------|
| Form | 0.1808 | weak on its own |
| Expected goals | 0.1894 | weaker than Elo alone |
| Market value | 0.1917 | weakest of the useful blocks |
| Managerial stability | 0.3146 | **no signal** |

**The honest reading:** xG and market value each add a real but small increment on top of
Elo. Managerial stability adds nothing measurable — 0.0002 of log loss — and is therefore
**excluded from the model** even though the column is kept in the panel. Reporting a
feature because it is intuitively appealing, despite the measurement saying otherwise, is
how football analytics acquires its bad reputation.

### 3. The forward test (the one that can embarrass the model)

Fit once on 2015/16 – 2023/24, then predict **2024/25 and 2025/26**, which are later than
every training row and were never touched by any fold.

| Season | Contenders | XGB log loss | Elo log loss | Base-rate log loss |
|--------|-----------:|-------------:|-------------:|-------------------:|
| 2024/25 | 1 | **0.1994** | 0.2465 | 0.2172 |
| 2025/26 | 2 | 0.1699 | **0.1443** | 0.3251 |
| Pooled | 3 | **0.1846** | 0.1954 | 0.2711 |

This is the least flattering table in the project, and it is the most important one. The
model beats Elo in 2024/25 and loses to it in 2025/26. Pooled, the edge in log loss is
0.011 while Elo has the better Brier score. **With three positive cases, neither
difference is statistically meaningful.**

The conclusion is not "the model works". It is:

* Elo is an extremely strong baseline, and most of what a title model knows is already in
  the rating.
* Market value is the most useful *addition*, but it does not survive every year.
* A portfolio project that claimed a decisive win from 40 test rows would be overselling.

United's own forward probabilities, for the record: **3.1%** before 2024/25 (they finished
15th) and **1.7%** before 2025/26 (they finished 3rd, outside the band).

## Data

| Source | Covers | Used for |
|--------|--------|----------|
| [`footballcsv/cache.footballdata`](https://github.com/footballcsv/cache.footballdata) | Big-5 results, 1993/94 – 2023/24 | Elo burn-in, historical results |
| [`mexwell/understat-database`](https://www.kaggle.com/datasets/mexwell/understat-database) | Big-5 results + xG, 2014/15 – 2023/24 | xG features, panel targets |
| [`davidcariboo/player-scores`](https://www.kaggle.com/datasets/davidcariboo/player-scores) | Transfermarkt clubs, games, valuations | Squad value, manager changes |
| [`Toibinguz/epl-premier-league-dataset`](https://huggingface.co/datasets/Toibinguz/epl-premier-league-dataset) | Premier League, 2024/25 – 2026/27 | Forward test, live Elo, current squad value |

Totals: **55,575** historical matches, **18,085** xG matches, **840** recent Premier League
matches, **1,018** club-seasons with a squad valuation. The Elo history now runs to
**26 October 2026** — 56,415 matches.

### Three substitutions, stated plainly

**ClubElo is not used.** `api.clubelo.com` is unreachable from the build environment and no
trustworthy historical mirror exists. Elo is computed from scratch
(`src/gap2glory/features/elo.py`). Ratings are **league-internal**; that is acceptable
because every feature and target is normalised *within league-season* before use. The
upside is full reproducibility from the committed match archive.

**The 20-season window became 19 model seasons, then 21 live seasons.** The football-data
mirror stops at 2023/24, so the training panel is 2015/16 – 2023/24. The Premier League is
extended to 2025/26 through a second source, which is what makes the forward test possible.
The Big-5 panel is not extended because no xG archive exists for 2024/25 onward outside the
Premier League.

**Managerial stability was tried and rejected.** `games.csv` carries the manager for every
fixture, so the feature was cheap to build. It did not improve a single metric. It is
documented here rather than quietly deleted.

## Data integrity: two bugs worth the space

Both were caught by validation, not by the model failing.

**The COVID season boundary.** Seasons were originally labelled from the month of the
fixture (July or later = new season). The 2019/20 campaign was suspended and finished on
2 August 2020, so that rule filed its final rounds under 2020/21. Watford and Norwich —
relegated in 2019/20 — acquired phantom six-game "seasons", which in turn made them look
like established clubs the following year and corrupted their lagged features. The fix is
to **inherit the season label from the fixture itself**, matched against the football-data
archive, rather than guessing from a calendar. After the fix every league-season is a
complete double round-robin (Ligue 1 2019/20 is 279 matches because the season was
abandoned). A regression test asserts exactly that.

**Club identity is matched by fixture fingerprint, not by name.** Transfermarkt says
"1.FC Köln", Understat says "FC Cologne", football-data says "Cologne". Fuzzy matching
produced plausible-looking but wrong pairings. Instead, each Transfermarkt club's set of
(date, goals for, goals against) across a season is matched against every club in the
reference archive; the best match wins. The map is then required to be **one-to-one within
each league-season**. If two clubs claim the same identity, the whole season is dropped —
a missing squad value is better than a wrong one.

## Method

```
football-data CSVs ─┐
Understat (xG) ─────┼──► unified match history ──► Elo engine
EPL 2024/25+ ───────┘                             (K=20, HFA=60)
                                                          │
                       ┌──────────────────────────────────┤
                       ▼                                  ▼
              club-season aggregates            season snapshots
              (PPG, xG, position)               (elo_start, elo_end)
                       │                                  │
Transfermarkt ─────────┤                                  │
squad value            ▼                                  ▼
                    lagged panel ──────────────► XGBoost contention classifier
                    (880 club-seasons)                    │
                                                          ▼
                                          ┌──────────────────────────────┐
                                          │ P(contention) per club-season│
                                          │ calibrated, nested CV        │
                                          └──────────────────────────────┘
```

The contention target is **2.05 points per game** (≈78 points over 38 games), not
"finished first". At least two teams clear that line in most seasons, which gives the
classifier enough positives to learn from — the single most important design change from
the original plan.

Every feature is **lagged**: a row for season *N* uses only information known before *N*
kicked off. Promoted clubs keep their missing lag values and a `promoted` flag; XGBoost
handles missingness natively, and imputing a fake previous season would be worse.

### Performance

A full 10,000-iteration season simulation takes **~0.4 s**. Points are accumulated with a
single `(10k × 380) @ (380 × 20)` matrix product instead of 3.8 million scatter-adds.
Nested cross-validation across nine seasons takes about a minute.

## Repository layout

```
src/gap2glory/
  config.py                  paths, league registry, analysis windows
  ingest/footballdata.py     download + normalise the match archive
  ingest/understat.py        download + normalise Big-5 xG
  ingest/transfermarkt.py    squad value, manager stability, fingerprint club map
  ingest/epl_recent.py       Premier League 2024/25 onwards
  ingest/clubs.py            canonical club identity + explicit aliases
  features/elo.py            Elo engine, pre-match ratings, season snapshots
  features/panel.py          lagged club-season modelling panel
  features/standings.py      final tables, tiebreaks, league-relative targets
  models/goal_model.py       Elo → expected goals
  models/title_model.py      nested CV, ablation, forward test
  simulate/monte_carlo.py    season simulation
  cli.py                     command line entry point
config/club_aliases.csv      source-specific club names → canonical ids
tests/                       21 tests; unit tests run without any downloaded data
```

## Usage

```bash
python -m gap2glory ingest                      # historical Big-5 results
python -m gap2glory ingest-understat            # Big-5 xG
python -m gap2glory ingest-transfermarkt        # squad value + manager stability
python -m gap2glory ingest-recent                # Premier League 2024/25 onwards

python -m gap2glory elo                         # ratings over the historical archive
python -m gap2glory state                       # extend ratings to the present
python -m gap2glory panel --live                # training panel + live panel
python -m gap2glory train                       # nested CV, calibration, importance
python -m gap2glory ablate                      # feature-block attribution
python -m gap2glory forward                     # honest 2024/25 – 2025/26 test

python -m gap2glory backtest --season 2023-24   # simulation spine, single season
python -m gap2glory backtest-all                # rolling-origin simulation backtest
python -m gap2glory simulate --season 2024-25 --from-season 2023-24
```

```bash
pytest -q
```

## The simulation spine (milestone 1)

Rolling-origin backtest: for each season from 2015/16 to 2023/24, the goal model is fitted
**only on prior seasons**, then asked to simulate the held-out season from the Elo ratings
entering it.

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
* **Mean probability assigned to the eventual champion:** 40.3% — eight times the naive
  1-in-20 baseline, without ever seeing that season's results.
* **Mean Brier score on the title-contention target:** 0.065.
* **Leicester 2015/16 scored 0.0%.** No Elo-based model could have called it, and
  pretending otherwise would be the actual red flag.

## Roadmap

**Milestone 3 — the product**
- Next.js dashboard consuming pre-computed JSON (no live Python backend)
- Title Readiness Index with *fitted* weights and a sensitivity report
- What-if simulator driven by a pre-computed response surface, not live simulation
- "Rival response" toggle: a transfer only helps relative to what everyone else spends
- Fan chart of P(title) by season, 2026/27 → 2033/34

## Known limitations

* Elo is league-internal; cross-league comparisons rely on within-league normalisation.
* Only three positive cases in the forward test. The model's out-of-sample edge is
  suggestive, not established.
* Squad value is a *stock*, not a *flow*: it measures the quality of the squad, not the
  wisdom of the summer's spending. The what-if layer will need net transfer spend
  separately.
* Independent Poisson under-represents draws by ~1–2 percentage points versus Dixon-Coles.
* Promoted teams enter the simulation at the league's bottom Elo, not with a
  Championship-derived prior.
* The 2026/27 archive is a snapshot (8 matches); the live state will drift until the
  dashboard is wired to a refresh.
