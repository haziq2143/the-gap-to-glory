# The Gap to Glory

**How far is Manchester United from a Premier League title — and what would actually close the gap?**

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Next.js](https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![Tests](https://img.shields.io/badge/tests-46%20passing-2ea043)](#tests)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-milestones%201--5-6f42c1)](#roadmap)

Manchester United last won the Premier League in 2012/13. Every summer since, the club has been "one transfer window away". This project replaces that story with a measurement: **where United are, how far the gap is, and what would have to change to close it.**

It is not a prediction of *who* wins. It is a simulator, a readiness index, and a what-if surface — built to answer three questions:

1. **Where is United now?** — a rating on the same scale as every other Big-5 club.
2. **What is the gap?** — in Elo points, expected points, and probability.
3. **What closes it?** — and what happens when the rivals improve too.

---

## At a glance

| Question | Current answer |
|---|---|
| Where is United? | **Elo 1667** — about 200 points behind Arsenal (1867) and Manchester City (1866) |
| How ready is the squad? | **7.8 / 100** on the Title Readiness Index |
| What are the title odds? | **0.1%** from the Elo-only season simulator |
| What are the contention-band odds? | **0.3%** — the band is 2.05 points per game (≈78 points) |
| What is the closest lever? | **+40 Elo** for a 10% band probability, according to the index |
| What if rivals react? | **+200 Elo alone = 32.5%** title odds; **with the top six also +100 = 5.3%** |

![The Gap to Glory dashboard](docs/dashboard.png)

*The static dashboard: the Readiness Lab, the sensitivity table, the rival surface, and the evidence page. No Python backend.*

The headline is not "United will win in year X". It is:

> **The gap is real, measurable, and mostly relative.** United are not one transfer away from a title. The nearest lever is +40 Elo — and once rivals move, most of that advantage disappears.

---

## Why 2.05 points per game, not "champion"?

"Champion" gives the model **one positive example per season**. Nine seasons means nine positives — not enough to learn from.

The target is therefore the **contention band**: a club-season with at least **2.05 points per game**, which is roughly **78 points over 38 games**. Across 880 Big-5 club-seasons, that produces **91 positives (10.3%)** — enough to train, and still meaningful in football terms, because clubs at that level are almost always in the title race.

That single design choice is the most important difference between this project and a naive "predict the champion" model.

---

## Results

### 1. The contention classifier

880 Big-5 club-seasons, 2015/16 – 2023/24. Nested leave-one-season-out cross-validation: the test season is never used to choose hyperparameters.

| Model | Log loss | Brier | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|
| **XGBoost** (11 features) | **0.1651** | **0.0461** | **0.7474** | 0.9306 |
| Elo-only logistic (baseline) | 0.1685 | 0.0483 | 0.7090 | **0.9368** |
| Base rate | 0.3329 | 0.0928 | 0.0932 | 0.4504 |

The win is **thin**: 0.0034 of log loss, and the Elo-only baseline actually wins ROC-AUC. That is the honest result, and it is reported as such.

### 2. Where the gain comes from

Each row adds a feature block to the same nested CV.

| Features | Log loss | Δ vs Elo | PR-AUC |
|---|---:|---:|---:|
| Elo only | 0.1782 | — | 0.6490 |
| + form (PPG, GD, position, momentum) | 0.1767 | −0.0015 | 0.6914 |
| + expected goals | 0.1765 | −0.0017 | 0.7032 |
| + squad market value | **0.1651** | **−0.0131** | **0.7474** |
| + managerial stability | 0.1683 | −0.0099 | 0.7446 |

Two findings are worth stating plainly:

- **Market value is the only block with a real marginal gain.** It is also the weakest block on its own, which is why it is useful as an *addition*, not as a standalone model.
- **Managerial stability makes the model worse** (0.1683 vs 0.1651) and is excluded. The column stays in the panel; the result is documented rather than deleted.
- **xG adds almost nothing on top of form** (0.0003 of log loss). Form already contains goal difference, and xGD per game correlates with goal difference at 0.92. This changed after seven corrupt xG cells were removed — the earlier, larger xG gain was being manufactured by bad data.

### 3. The forward test

Fit once on 2015/16 – 2023/24, then predict **2024/25 and 2025/26** — seasons the model never saw.

| Season | Contenders | XGB log loss | Elo log loss | Base-rate log loss |
|---|---:|---:|---:|---:|
| 2024/25 | 1 | **0.1949** | 0.2465 | 0.2172 |
| 2025/26 | 2 | 0.1651 | **0.1443** | 0.3251 |
| Pooled | 3 | **0.1800** | 0.1954 | 0.2711 |

The model beats Elo in 2024/25 and **loses to it in 2025/26**. Pooled, the log-loss edge is 0.015 — with three positive cases, that is **not statistically meaningful**.

This is the least flattering table in the project, and the most important one. A portfolio project that claimed a decisive win from 40 test rows would be overselling.

### 4. The Title Readiness Index

The dashboard asks "how far, and what would move it" — not just "what is the probability". A boosted forest answers the first and hides the second. The index is therefore a **logistic regression with four levers**:

| Lever | Coefficient | Share of \|weight\| | Reading |
|---|---:|---:|---|
| `elo_start` | +0.819 | 0.35 | higher rating → more ready |
| `xgd_pg_prev` | +0.668 | 0.29 | better chance quality → more ready |
| `log(squad_value_rel_prev)` | +0.673 | 0.29 | richer squad → more ready |
| `promoted` | −0.174 | 0.07 | newly promoted → less ready |

Leave-one-season-out: **log loss 0.1636**, Brier 0.0471, PR-AUC 0.7382, ROC-AUC 0.9422. That is marginally better than XGBoost's 0.1651 with four features instead of eleven, and every coefficient keeps its sign in all nine folds.

The index is **not claimed to beat** the forest. It is claimed to match it while being readable. `C` was fixed at 0.1 after inspecting coefficient stability, so its number is a little optimistic relative to the nested figure — a 0.0015 gap that is disclosed rather than hidden.

**United, 2026/27.** At the season-start rating (Elo 1725) the index reads **11.1/100**; at the current rating after eight games (Elo 1667) it reads **7.8/100**.

| Lever | Value | Log-odds | Share |
|---|---:|---:|---:|
| xGD per game, 2025/26 | +0.58 | +0.623 | 0.51 |
| Elo, current | 1667 | +0.480 | 0.39 |
| Not newly promoted | 0 | +0.070 | 0.06 |
| Squad value vs league median | 1.36× | +0.049 | 0.04 |

The gap is not one broken thing. It is a rating roughly 40 points short of the 10% line, a squad that is expensive in absolute terms but ordinary against the super-clubs, and a chance-quality profile that is genuinely good. That is why the "one world-class signing" story keeps failing: **it fixes the smallest of the four terms.**

**What would have to be true** — one lever at a time, everything else fixed:

| Target | Elo needed | Squad value needed | xGD/game needed |
|---|---:|---:|---:|
| 10% | 1707 (**+40**) | 1.78× median (+31%) | +0.79 (+0.21) |
| 25% | 1872 (**+205**) | 5.43× median (not credible) | +1.64 (+1.07) |
| 50% | not reachable by any single lever | — | — |

This is a **partial-equilibrium** answer, not a plan. Moving Elo changes points; a rival's spending changes *relative* squad value. The index is a map of which lever is closest, not a promise that pulling it works.

### 5. Two engines, two answers

The index and the simulator disagree, and the project does not average them.

| Engine | Question | Inputs | Answer at Elo 1667 |
|---|---|---|---|
| **Readiness Index** | "Does this profile look like a contender?" | Elo, xG, squad value, promoted | **7.8 / 100** |
| **Season simulator** | "If the season were played 10,000 times, how often?" | Elo only | **0.3% band · 0.1% title** |

The index is a **decomposition**; the simulator is a **forecast**. The empirical base rate for clubs entering a season at Elo 1650–1700 is **11.6%** (10 of 86), so neither engine is simply "right". Averaging them would hide the disagreement, which is the most informative part.

### 6. The rival response

A transfer that adds +100 Elo to United does not add +100 relative to a league that also improves. The response surface simulates every pair of gains:

> **P(title) = f(United's Elo gain, rivals' Elo gain)**

Applying the response to the top six rivals by current Elo:

| United gain | No response | Rivals +50 | Rivals +100 | Rivals +150 |
|---:|---:|---:|---:|---:|
| +100 Elo | 5.3% | 1.1% | 0.2% | 0.1% |
| +150 Elo | 14.3% | 5.4% | 1.2% | 0.3% |
| **+200 Elo** | **32.5%** | 14.2% | **5.3%** | 1.6% |
| +250 Elo | 55.9% | 31.2% | 15.2% | 5.2% |

The row that matters is +200: a gain worth a third of a title if nobody reacts is worth **5.3%** once the six rivals add +100 of their own. **A +100 rival response erases the entire +200 gain.** Ceteris paribus was doing almost all of the work.

One mathematical property is shown, not hidden: because the goal model uses only Elo *differences*, a uniform boost to all nineteen rivals is identical to subtracting the same amount from United. The "all rivals" surface is a perfect diagonal. That is not a bug — it is the definition of relative strength.

### 7. The money bridge

Across 756 club-seasons, a 1.0 increase in log squad value is associated with about **75 Elo** of in-season rating change — but the fit is weak (**R² = 0.07**). This is an **equivalence, not a causal estimate**.

On that bridge, +100 Elo is roughly **3.8×** squad value, and +200 Elo is roughly **14×**. The transfer-only route to a 25% title probability does not exist at any plausible budget. The rating has to come from coaching, recruitment efficiency, or academy output — not from spending alone.

---

## How it works

```mermaid
flowchart LR
    A["football-data<br/>1993/94–2023/24"] --> D["Unified match history<br/>55,575 matches"]
    B["Understat<br/>2014/15–2023/24<br/>results + xG"] --> D
    C["EPL recent<br/>2024/25–2026/27"] --> D
    D --> E["Elo engine<br/>K=20, HFA=60"]
    E --> F["Club-season panel<br/>880 rows"]
    G["Transfermarkt<br/>squad value, managers"] --> F
    F --> H["XGBoost classifier<br/>nested CV"]
    F --> I["Title Readiness Index<br/>4 levers"]
    E --> J["Goal model<br/>Elo → expected goals"]
    J --> K["Monte Carlo<br/>10,000 seasons"]
    K --> L["Rival response surface"]
    H --> M["Dashboard JSON"]
    I --> M
    L --> M
```

Every feature is **lagged**: a row for season *N* uses only information known before *N* kicked off. Promoted clubs keep their missing lag values and a `promoted` flag; imputing a fake previous season would be worse than admitting the data is missing.

The simulation itself is deliberately small:

```text
x     = (elo_home + HFA − elo_away) / 100
sup   = a + b × x
total = c
λ_home = (total + sup) / 2
λ_away = (total − sup) / 2
```

Goals are drawn independently from Poisson distributions, points are accumulated with a single matrix product, and the table is ranked by points then goal difference. A full 10,000-season simulation takes about **0.4 s**.

---

## The dashboard

The dashboard is a **static Next.js export**: no Python process, no API, no database. Everything it shows was computed by the pipeline and copied into `dashboard/data/`.

| Section | What it does | Where the numbers come from |
|---|---|---|
| **Readiness Lab** | Sliders for the four levers; the score is recomputed in the browser | `readiness_index.json` |
| **Sensitivity** | The closed-form "what would have to be true" table | `readiness_index.json` |
| **Rival Response** | United gain × rival gain heatmap, `top6` and `all` modes | `response_surface.json` (154 simulated cells) |
| **Credibility** | Nested CV, forward test, ablation | `cv_metrics.json`, `forward_metrics.json`, `ablation.json` |
| **League Table** | The same index applied to all twenty clubs | `readiness_index.json` |

The lab is not a lookup table. The Python fit exports its scaler and imputer statistics, and `lib/index-model.ts` reproduces the scoring and the closed-form inversion exactly — a slider at Elo 1900 returns the same **28.6** the CLI does.

The surface *is* a lookup: the simulator is too slow to run per drag, so 154 cells are pre-simulated and the UI interpolates bilinearly. Sliders snap to the 25-Elo grid, so the displayed number is always a simulated cell, never an interpolated guess.

The dashboard copy is in **Indonesian**; this README, the code, and the statistical vocabulary (log loss, PR-AUC, nested CV) stay in **English**.

---

## Data

| Source | Covers | Used for |
|---|---|---|
| [`footballcsv/cache.footballdata`](https://github.com/footballcsv/cache.footballdata) | Big-5 results, 1993/94 – 2023/24 | Elo burn-in, historical results |
| [`mexwell/understat-database`](https://www.kaggle.com/datasets/mexwell/understat-database) | Big-5 results + xG, 2014/15 – 2023/24 | xG features, panel targets |
| [`davidcariboo/player-scores`](https://www.kaggle.com/datasets/davidcariboo/player-scores) | Transfermarkt clubs, games, valuations | Squad value, manager changes |
| [`Toibinguz/epl-premier-league-dataset`](https://huggingface.co/datasets/Toibinguz/epl-premier-league-dataset) | Premier League, 2024/25 – 2026/27 | Forward test, live Elo, current squad value |

Totals: **55,575** historical matches, **18,085** xG matches, **840** recent Premier League matches, **1,018** club-seasons with a squad valuation. The Elo history runs to **26 October 2026** — **56,415 matches**.

### ClubElo is not used

`api.clubelo.com` is unreachable from the build environment and no trustworthy historical mirror exists. Elo is computed from scratch in `src/gap2glory/features/elo.py`.

Ratings are **league-internal**. That is acceptable because every feature and target is normalised *within league-season* before use. The upside is full reproducibility from the committed match archive.

### Data integrity: three bugs worth the space

All three were caught by validation, not by the model failing.

1. **The COVID season boundary.** Seasons were originally labelled from the month of the fixture. The 2019/20 campaign finished on 2 August 2020, so the rule filed its final rounds under 2020/21. Watford and Norwich acquired phantom six-game "seasons", which corrupted their lagged features. The fix is to inherit the season label from the fixture itself. After the fix every league-season is a complete double round-robin (Ligue 1 2019/20 is 279 matches because the season was abandoned).

2. **Club identity is matched by fixture fingerprint, not by name.** Transfermarkt says "1.FC Köln", Understat says "FC Cologne", football-data says "Cologne". Fuzzy matching produced plausible-looking but wrong pairings. Instead, each Transfermarkt club's set of (date, goals for, goals against) across a season is matched against every club in the reference archive, and the map is required to be **one-to-one within each league-season**. If two clubs claim the same identity, the season is dropped — a missing squad value is better than a wrong one.

3. **Seven xG cells were in the hundreds.** The Kaggle Understat archive contains seven fixtures whose expected-goals value is 364–983 instead of 0–7. One of them, Tottenham 0–0 Manchester United on 28 December 2014, carried `xg_home = 888`. The fix treats any xG outside `[0, 10]` as missing and divides per-game xG by the number of **valid** observations, not matches played. After the fix, XGBoost's PR-AUC **fell** from 0.7597 to 0.7474 — the corrupt cells had been making the model look better than it was.

---

## Quickstart

### Python pipeline

```bash
git clone <your-repo-url>
cd the-gap-to-glory

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -e ".[dev]"
```

Run the pipeline end to end:

```bash
python -m gap2glory ingest                  # historical Big-5 results
python -m gap2glory ingest-understat        # Big-5 xG
python -m gap2glory ingest-transfermarkt    # squad value + manager stability
python -m gap2glory ingest-recent           # Premier League 2024/25 onwards

python -m gap2glory elo                     # ratings over the historical archive
python -m gap2glory state                   # extend ratings to the present
python -m gap2glory panel --live            # training panel + live panel
python -m gap2glory train                   # nested CV, calibration, importance
python -m gap2glory ablate                  # feature-block attribution
python -m gap2glory forward                 # honest 2024/25 – 2025/26 test
python -m gap2glory readiness               # index, decomposition, sensitivity
python -m gap2glory surface                 # P(title) against a rival response
```

The simulation spine is also runnable on its own:

```bash
python -m gap2glory backtest --season 2023-24
python -m gap2glory backtest-all
python -m gap2glory simulate --season 2024-25 --from-season 2023-24
```

Raw and processed data are **not committed** (`data/raw`, `data/processed`, `data/outputs` are gitignored). The dashboard JSON *is* committed, so the dashboard can be built without rerunning Python.

### Dashboard

```bash
cd dashboard
npm install
npm run dev        # http://localhost:3000
npm run build      # static export to dashboard/out/
```

`npm run build` runs `scripts/sync-data.mjs` first, copying the Python outputs into `dashboard/data/` and converting `ablation.csv` to JSON. Deploy the contents of `dashboard/out/` to any static host.

### Tests

```bash
pytest -q
```

46 tests. Unit tests run without any downloaded data.

---

## Method decisions

- **Target = 2.05 PPG, not "champion".** Nine champions in nine seasons is not a training set. The contention band gives 91 positives from 880 club-seasons.
- **Everything is lagged.** No feature for season *N* may use information from season *N*.
- **Elo-only is the mandatory baseline.** If a model with eleven features cannot beat "just use the rating", the extra features are decoration.
- **Nested leave-one-season-out.** Hyperparameters are chosen in an inner loop on training seasons only.
- **The index is a logistic regression, not the XGBoost model.** It is simpler, marginally more accurate, and readable. The eleven-feature model leans on mean-reversion terms (`delta_ppg` has a negative coefficient) that are statistically defensible and practically useless for a readiness tool.
- **The index and simulator are never averaged.** They answer different questions with different information. The dashboard shows both and labels which is which.
- **The uniform-response case is shown, not hidden.** Switching the surface to "all nineteen" produces a perfect diagonal, and the footnote explains why that is the model working as intended.

---

## Limitations

- **The simulator is Elo-only.** It does not know tactics, injuries, chemistry, or the fixture list.
- **The goal model explains ~18% of match-level variance.** The rest is football.
- **The forward test has three positive cases.** The out-of-sample edge is suggestive, not established.
- **The 2026/27 archive is a snapshot (8 matches).** The live state will drift until the dashboard is wired to a scheduled refresh.
- **Squad value is a stock, not a flow.** It measures the quality of the squad, not the wisdom of the summer's spending. A net-spend model is the next step.
- **Independent Poisson under-represents draws** by ~1–2 percentage points versus Dixon-Coles.
- **Promoted teams enter at the league's bottom Elo**, not with a Championship-derived prior.
- **Single-lever sensitivity is partial equilibrium.** Moving Elo changes points; a rival's spending changes relative squad value.
- **Elo is league-internal.** Cross-league comparisons rely on within-league normalisation.

---

## Repository layout

```text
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
tests/                       46 tests; unit tests run without downloaded data

dashboard/                   static Next.js export (no live Python)
  app/                       page composition, theme, layout
  components/                readiness lab, rival surface, evidence, league table
  lib/                       typed data loaders, index port, bilinear surface sampler
  data/                      committed JSON produced by the Python pipeline
  scripts/sync-data.mjs      data/outputs → dashboard/data
```

---

## Roadmap

**Shipped (milestones 1–5)**

- Elo → goal model → Monte Carlo spine with a rolling-origin backtest
- Nested-CV contention classifier, feature ablation, honest forward test
- Title Readiness Index with fitted weights, decomposition, and sensitivity
- What-if response surface with a rival-response toggle
- Static Next.js dashboard consuming pre-computed JSON (no live Python backend)

**Next**

- Fan chart of P(title) by season, 2026/27 → 2033/34
- Wire the dashboard to a scheduled refresh so the 2026/27 snapshot stays current
- Replace the single Elo bridge with net transfer spend, so the money axis is a flow rather than a stock

---

## License

MIT — see [LICENSE](LICENSE).

---

## Acknowledgements

Data from [football-data.co.uk](https://www.football-data.co.uk/) via the `footballcsv` mirror, [Understat](https://understat.com/) via the `mexwell` Kaggle snapshot, [Transfermarkt](https://www.transfermarkt.com/) via `davidcariboo/player-scores`, and the [EPL Premier League dataset](https://huggingface.co/datasets/Toibinguz/epl-premier-league-dataset) on Hugging Face.

The Elo formulation follows the World Football Elo convention, with a goal-margin multiplier. The project is a research and portfolio exercise, not a betting model.
#   t h e - g a p - t o - g l o r y 
 
 
