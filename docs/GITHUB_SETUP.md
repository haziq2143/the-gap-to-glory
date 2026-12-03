# GitHub repository setup

Suggested metadata for the GitHub page. Copy these into **Settings → General** or use the
`gh` commands below.

## About

**Description** (157 characters):

> A probabilistic simulator of Manchester United's distance from Premier League title contention: Elo, xG, Monte Carlo, a readiness index, and a rival-response surface.

**Website:** leave empty, or point it at the deployed dashboard once `dashboard/out/` is hosted.

## Topics

GitHub allows up to 20 topics. These describe the project without overselling it:

```text
football-analytics
sports-analytics
premier-league
manchester-united
elo
expected-goals
monte-carlo
xgboost
logistic-regression
nextjs
data-science
machine-learning
simulation
football
soccer
sports
statistics
dashboard
portfolio-project
python
```

## Social preview

Use `docs/dashboard.png` as the repository's social preview image
(**Settings → General → Social preview → Edit**). It is 1440 × 1050 and shows the
headline, the 7.8 readiness score, the 0.1% title probability, and the +40 Elo lever.

## `gh` commands

After authenticating with `gh auth login` and pushing the repository:

```bash
gh repo edit \
  --description "A probabilistic simulator of Manchester United's distance from Premier League title contention: Elo, xG, Monte Carlo, a readiness index, and a rival-response surface." \
  --add-topic football-analytics \
  --add-topic sports-analytics \
  --add-topic premier-league \
  --add-topic manchester-united \
  --add-topic elo \
  --add-topic expected-goals \
  --add-topic monte-carlo \
  --add-topic xgboost \
  --add-topic logistic-regression \
  --add-topic nextjs \
  --add-topic data-science \
  --add-topic machine-learning \
  --add-topic simulation \
  --add-topic football \
  --add-topic soccer \
  --add-topic sports \
  --add-topic statistics \
  --add-topic dashboard \
  --add-topic portfolio-project \
  --add-topic python
```

## First push

The repository has no remote configured yet. Replace `<your-user>` and `<repo>`:

```bash
git remote add origin https://github.com/<your-user>/<repo>.git
git branch -M main
git push -u origin main
```

Then update the clone URL in `README.md` if you want the quickstart to be copy-paste ready.
