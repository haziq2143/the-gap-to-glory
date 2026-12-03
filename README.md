# The Gap to Glory

**A probabilistic simulator of Manchester United's return to Premier League title contention.**

Not a prediction of *who* wins. A measurement of *how far away* a title is, and of what
would have to change to close the gap.

> **Status:** milestones 1–5 complete — the simulation spine, the modelling layer, the
> Title Readiness Index, the rival-response surface, and the Next.js dashboard. The whole
> pipeline runs end-to-end, with nested cross-validation, a feature ablation, a genuine
> forward test on seasons the model never saw, and closed-form sensitivity for "what would
> have to be true". The dashboard is a static export: it recomputes the index in the browser
> and reads a pre-computed response surface, so it needs no live Python backend.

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
| XGBoost (11 features) | 0.1651 | 0.0461 | **0.7474** | 0.9306 |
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
| + expected goals | 0.1765 | −0.0017 | 0.0503 | 0.7032 |
| + squad market value | **0.1651** | **−0.0131** | **0.0461** | **0.7474** |
| + managerial stability | 0.1683 | −0.0099 | 0.0469 | 0.7446 |

Isolated blocks tell the same story in reverse:

| Block alone | Log loss | Verdict |
|-------------|---------:|---------|
| Form | 0.1808 | weak on its own |
| Expected goals | 0.1863 | weaker than Elo alone |
| Market value | 0.1917 | weakest of the useful blocks |
| Managerial stability | 0.3146 | **no signal** |

**The honest reading, revised after the xG fix:** once the seven corrupt xG cells are gone,
the expected-goals block adds almost nothing on top of form — **0.0003 of log loss**. That
is not a mistake in the model. Form already contains goal difference, and xGD per game
tracks goal difference at 0.92; the block is largely re-measuring something the model
already has. xG's earlier, larger contribution was being manufactured by the corrupted
cells.

Market value is the only block with a real marginal gain (−0.0131). Managerial stability now
makes the model **worse** by 0.0032 and is **excluded**, even though the column is kept in
the panel. Reporting a feature because it is intuitively appealing, despite the measurement
saying otherwise, is how football analytics acquires its bad reputation.

This does not contradict the readiness index, which gives xGD a large weight. The index
omits form entirely, so xGD is doing the job that PPG and goal difference do in the
eleven-feature model. The two results are consistent: xGD is a good *summary* of on-pitch
strength, and a redundant *addition* to it.

### 3. The forward test (the one that can embarrass the model)

Fit once on 2015/16 – 2023/24, then predict **2024/25 and 2025/26**, which are later than
every training row and were never touched by any fold.

| Season | Contenders | XGB log loss | Elo log loss | Base-rate log loss |
|--------|-----------:|-------------:|-------------:|-------------------:|
| 2024/25 | 1 | **0.1949** | 0.2465 | 0.2172 |
| 2025/26 | 2 | 0.1651 | **0.1443** | 0.3251 |
| Pooled | 3 | **0.1800** | 0.1954 | 0.2711 |

This is the least flattering table in the project, and it is the most important one. The
model beats Elo in 2024/25 and loses to it in 2025/26. Pooled, the edge in log loss is
0.015 while Elo has the better Brier score (0.0599 vs 0.0603). **With three positive
cases, neither difference is statistically meaningful.**

The conclusion is not "the model works". It is:

* Elo is an extremely strong baseline, and most of what a title model knows is already in
  the rating.
* Market value is the most useful *addition*, but it does not survive every year.
* A portfolio project that claimed a decisive win from 40 test rows would be overselling.

United's own forward probabilities, for the record: **4.5%** before 2024/25 (they finished
15th) and **2.3%** before 2025/26 (they finished 3rd, outside the band).

### 4. The Title Readiness Index (milestone 3)

The dashboard's question is not "what is the probability" but "**how far, and what would
move it**". A boosted forest answers the first and hides the second. So the index is a
logistic regression with four levers, standardised so each coefficient is log-odds per
standard deviation:

| Lever | Coefficient | Share of \|weight\| | Sign |
|-------|------------:|-------------------:|------|
| `elo_start` | +0.819 | 0.35 | higher rating → more ready |
| `xgd_pg_prev` | +0.668 | 0.29 | better chance quality → more ready |
| `log(squad_value_rel_prev)` | +0.673 | 0.29 | richer squad → more ready |
| `promoted` | −0.174 | 0.07 | newly promoted → less ready |

Leave-one-season-out: **log loss 0.1636**, Brier 0.0471, PR-AUC 0.7382, ROC-AUC 0.9422.
That is marginally *better* than XGBoost's 0.1651 despite using four features instead of
eleven — and every coefficient keeps its sign in all nine folds. A logistic on all eleven
features scores 0.1647, so the simplification costs nothing.

One asymmetry, stated: `C` was fixed at 0.1 after inspecting coefficient stability across
folds, whereas XGBoost's hyperparameters are chosen inside each training fold. The index's
number is therefore a little optimistic relative to the nested figure, and the 0.0015 gap
is smaller than that asymmetry is worth. The index is not claimed to *beat* the forest; it
is claimed to match it while being readable.

A caveat that belongs next to the weights: **Elo and xGD correlate at 0.90**, because good
teams generate good chances. The coefficients are stable — across the nine folds Elo stays
in 0.72–0.85 and xGD in 0.59–0.75 — but the split of credit between them is not causal.
Read those two rows as one "on-pitch strength" term, and read every single-lever
sensitivity as a counterfactual that football does not actually produce.

Two design choices deserve their reasoning:

* **The eleven-feature model is not the index.** It scores *worse*, not better: 0.1647
  against the index's 0.1636. It also leans on mean-reversion terms — `delta_ppg` carries a
  *negative* coefficient, because a club that improved last season is already priced in. A
  readiness tool that tells a club to get worse is statistically defensible and practically
  useless. The index is therefore both simpler and more accurate; there is no trade to
  defend.
* **Squad value enters as a log.** Relative squad value is heavily right-skewed — mean 1.78,
  median 1.12, maximum 11.5 — because a few state-backed clubs sit far out in the tail. On
  the raw scale, United at 1.36× the league median is above the 63rd percentile yet below
  the mean, so the index would report its squad as a *drag*. The log transform leaves the
  fit essentially unchanged (0.1635 on the raw scale) and makes the contribution neutral,
  which is what "above median, below the super-clubs" actually means.

**United, 2026/27.** At the season-start rating (Elo 1725) the index reads **11.1/100**; at
the current rating after eight games (Elo 1667) it reads **7.8/100**. The decomposition of
the current reading:

| Lever | Value | Log-odds | Share |
|-------|------:|---------:|------:|
| xGD per game, 2025/26 | +0.58 | +0.623 | 0.51 |
| Elo, current | 1667 | +0.480 | 0.39 |
| Not newly promoted | 0 | +0.070 | 0.06 |
| Squad value vs league median | 1.36× | +0.049 | 0.04 |

The gap is not one broken thing. It is a rating roughly 40 points short of the 10% line,
with a squad that is expensive in absolute terms but ordinary against the super-clubs, and
a chance-quality profile that is genuinely good. That is why the "one world-class
signing" story keeps failing: it fixes the smallest of the four terms.

**What would have to be true** (one lever at a time, everything else held fixed):

| Target | Elo needed | Squad value needed | xGD/game needed |
|--------|-----------:|-------------------:|----------------:|
| 10% | 1707 (+40) | 1.78× median (+31%) | +0.79 (+0.21) |
| 25% | 1872 (+205) | 5.43× median (not credible) | +1.64 (+1.07) |
| 50% | not reachable by any single lever | — | — |

Read that as a partial-equilibrium answer, not a plan. Moving Elo changes points; a rival's
spending changes the *relative* squad value. The index is a map of which lever is closest,
not a promise that pulling it works.

Applied across the current league, the same index ranks Arsenal 54, Manchester City 43,
Liverpool 13, Chelsea 8, United 8, and the promoted trio below 1. United is not singled
out by the model; it lands where its rating, chance quality and squad value put it. The
full table is written to `data/outputs/readiness_league.csv`.

**Two engines, two answers — and that is reported, not hidden.** The same Elo boost run
through the season simulator gives a much lower band probability: Elo 1667 → 0.3%, 1717 →
2.8%, 1767 → 12.7%, 1867 → 60%. The index says 7.8% at 1667 and 25% at 1872. The two
disagree in level and in slope, because they answer different questions with different
information:

* The **index** asks: among historical club-seasons that looked like this — this rating,
  this chance quality, this squad value — how often did the club clear 2.05 PPG? The
  empirical answer for the Elo 1650–1700 bucket is 11.6% (10 of 86), so the index is in the
  right neighbourhood and the simulator is the outlier.
* The **simulator** asks: given only ratings, how often does a 38-game season put this club
  over 2.05 PPG? Ratings alone cannot see the squad or the xG, and the goal model explains
  only 18% of match-level variance, so it understates a club whose underlying numbers are
  better than its rating.

The honest use is therefore split: **the simulator is the forecast; the index is the
decomposition and the sensitivity.** The dashboard shows both, labels which is which, and
does not average them into a single number that would hide the disagreement.

### 5. The rival response (milestone 4)

A transfer that adds +100 Elo to United does not add +100 relative to a league that also
improves. The response surface therefore simulates every pair of gains:

> P(title) = f(United's Elo gain, rivals' Elo gain)

One property of the model deserves stating before the numbers. Because the goal model uses
only Elo *differences*, a uniform boost to all nineteen rivals is mathematically identical
to subtracting the same amount from United. The "all rivals" surface is a perfect diagonal.
That is not a bug — it is the definition of relative strength, and it is why the meaningful
case is the clubs United must actually finish above.

Applying the response to the top six by current Elo (Arsenal, Manchester City, Liverpool,
Brighton, Aston Villa, Bournemouth), P(champion) is:

| United gain | No response | Rivals +50 | Rivals +100 | Rivals +150 |
|------------:|------------:|-----------:|------------:|------------:|
| +100 Elo | 5.3% | 1.1% | 0.2% | 0.1% |
| +150 Elo | 14.3% | 5.4% | 1.2% | 0.3% |
| +200 Elo | **32.5%** | 14.2% | **5.3%** | 1.6% |
| +250 Elo | 55.9% | 31.2% | 15.2% | 5.2% |

The row that matters is +200: a gain worth a third of a title if nobody reacts is worth
**5.3%** once the six rivals add +100 of their own. A +100 rival response erases the entire
+200 gain. Ceteris paribus was doing almost all of the work.

**The money bridge, and why it is not a plan.** Across 756 club-seasons, a 1.0 increase in
log squad value is associated with about **75 Elo** of in-season rating change — but the fit
is weak (R² = 0.07), so this is an equivalence, not a causal estimate. On that bridge, +100
Elo is roughly a **3.8×** squad value, and +200 Elo is roughly **14×**. The transfer-only
route to a 25% title probability does not exist at any plausible budget; the rating has to
come from coaching, recruitment efficiency or academy output, not from spending alone.

Three caveats, all of which the dashboard repeats: the surface is Elo-only, so it abstracts
a transfer window into a single number; the goal model explains 18% of match-level variance;
and the top-six set is chosen by current rating, not by reputation — Chelsea and Newcastle
are outside it on this snapshot, Brighton and Bournemouth are inside.

### 6. The dashboard (milestone 5)

The dashboard turns the three numbers into something you can push on. It is a **static
Next.js export**: no Python process, no API, no database. Everything it shows was computed
by the pipeline and copied into `dashboard/data/`.

| Section | What it does | Where the numbers come from |
|---------|--------------|-----------------------------|
| Readiness Lab | Sliders for the four levers; the score is recomputed in the browser | `readiness_index.json` (coefficients, scaler mean/scale, imputer statistics) |
| Sensitivity | The closed-form "what would have to be true" table | `readiness_index.json` |
| Rival response | United gain × rival gain heatmap, `top6` and `all` modes | `response_surface.json` (154 simulated cells) |
| Evidence | Nested CV, forward test, ablation | `cv_metrics.json`, `forward_metrics.json`, `ablation.json` |
| League table | The same index applied to all twenty clubs | `readiness_index.json` |

The lab is not a lookup table. The Python fit exports the standardisation statistics, and
`lib/index-model.ts` reproduces the scoring and the closed-form inversion exactly, so a
slider at Elo 1900 returns the same 28.6 the CLI does. The surface *is* a lookup: the
simulator is too slow to run per drag, so the 154 cells are pre-simulated and the UI
interpolates bilinearly between them. Sliders snap to the 25-Elo grid, so the displayed
number is always a simulated cell, never an interpolated guess.

Two honesty rules are built into the page rather than left to the reader:

* **The index and the simulator are never averaged.** They disagree on level (7.8% vs
  0.3% at Elo 1667) because one is a decomposition and the other is a forecast. The page
  shows both and says which is which.
* **The uniform-response case is shown, not hidden.** Switching the surface to "all
  nineteen" produces a perfect diagonal, and the footnote explains why that is the model
  working as intended rather than a broken chart.

```bash
cd dashboard
npm install
npm run dev        # http://localhost:3000, predev copies fresh JSON from data/outputs
npm run build      # static export to dashboard/out/
```

`npm run build` runs `scripts/sync-data.mjs` first, which copies the Python outputs into
`dashboard/data/` and converts `ablation.csv` to JSON. Those JSON files are committed, so a
clean checkout can build the dashboard without running the Python pipeline. Deploy the
contents of `dashboard/out/` to any static host.

The dashboard copy is in Indonesian; this README, the code and the statistical vocabulary
(log loss, PR-AUC, nested CV) stay in English.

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

## Data integrity: three bugs worth the space

All three were caught by validation, not by the model failing.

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

**Seven xG cells were in the hundreds.** The Kaggle Understat archive contains seven
fixtures whose expected-goals value is 364–983 instead of 0–7 — apparently a column shift
in the original scrape. One of them, Tottenham 0–0 Manchester United on 28 December 2014,
carried `xg_home = 888`. Summed into a season, that gave Tottenham 2014/15 an xGF of 915
and Manchester United an xGA of the same, which surfaced in the panel as
`xgd_pg_prev = 23.2` and inflated the feature's standard deviation from ~0.5 to 2.39 —
a five-fold distortion of a variable the index now leans on. The fix treats any xG outside
`[0, 10]` as missing, and divides per-game xG by the number of **valid** observations rather
than matches played, so the seven dropped cells do not shave a goal off anyone's average.
Coverage stays at 99.98%, and a regression test asserts that no club-season has an
|xGD| above 3 goals per game.

This one also moved the headline model metrics: XGBoost's PR-AUC fell from 0.7597 to 0.7474
once the corruption was removed. The corrupt cells had been making the model look better
than it was.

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
  models/readiness.py        Title Readiness Index, contributions, sensitivity
  models/response_surface.py what-if grid with a rival response
  simulate/monte_carlo.py    season simulation
  cli.py                     command line entry point
config/club_aliases.csv      source-specific club names → canonical ids
tests/                       46 tests; unit tests run without any downloaded data

dashboard/                   static Next.js export (no live Python)
  app/                       page composition, theme, layout
  components/                readiness lab, rival surface, evidence, league table
  lib/                       typed data loaders, index port, bilinear surface sampler
  data/                      committed JSON produced by the Python pipeline
  scripts/sync-data.mjs      data/outputs → dashboard/data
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
python -m gap2glory readiness                   # index, decomposition, sensitivity
python -m gap2glory surface                     # P(title) against a rival response

python -m gap2glory backtest --season 2023-24   # simulation spine, single season
python -m gap2glory backtest-all                # rolling-origin simulation backtest
python -m gap2glory simulate --season 2024-25 --from-season 2023-24
```

```bash
pytest -q
```

```bash
cd dashboard
npm install
npm run dev          # http://localhost:3000
npm run build        # static export to dashboard/out/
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

**Shipped (milestones 1–5)**
- Elo → goal model → Monte Carlo spine with a rolling-origin backtest
- Nested-CV contention classifier, feature ablation, honest forward test
- Title Readiness Index with fitted weights, decomposition and sensitivity
- What-if response surface with a rival-response toggle
- Static Next.js dashboard consuming pre-computed JSON (no live Python backend)

**Next**
- Fan chart of P(title) by season, 2026/27 → 2033/34
- Wire the dashboard to a scheduled refresh so the 2026/27 snapshot stays current
- Replace the single Elo bridge with net transfer spend, so the money axis is a flow
  rather than a stock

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
  dashboard is wired to a scheduled refresh. Rebuilding `dashboard/data` by hand is the
  current update path.
