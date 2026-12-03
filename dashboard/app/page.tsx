import { Credibility } from "@/components/Credibility";
import { Engines } from "@/components/Engines";
import { LeagueTable } from "@/components/LeagueTable";
import { ReadinessLab } from "@/components/ReadinessLab";
import { RivalSurface } from "@/components/RivalSurface";
import { SensitivityTable } from "@/components/SensitivityTable";
import { Section, Stat } from "@/components/ui";
import { readiness } from "@/lib/data";
import { pct, score } from "@/lib/format";

const RING = 2 * Math.PI * 74;

export default function Page() {
  const ring = (readiness.readiness / 100) * RING;
  const dash = Number(ring.toFixed(2));
  const circumference = Number(RING.toFixed(2));
  const eloToTen = readiness.sensitivity.find(
    (row) => row.feature === "elo_start" && row.target === 0.1
  );

  return (
    <>
      <header className="topbar">
        <div className="shell topbar-inner">
          <a className="brand" href="#top">
            <span className="brand-mark" aria-hidden="true" />
            The Gap to Glory
          </a>
          <nav className="nav" aria-label="Sections">
            <a href="#lab">Index</a>
            <a href="#sensitivity">Inverse</a>
            <a href="#response">Rival response</a>
            <a href="#engines">Two engines</a>
            <a href="#credibility">Evidence</a>
            <a href="#league">League</a>
          </nav>
        </div>
      </header>

      <main id="top">
        <div className="shell">
          <section className="hero">
            <div className="hero-copy">
              <p className="eyebrow">
                Manchester United · {readiness.season} · eight matches played
              </p>
              <h1>Not one signing away.</h1>
              <p className="lede">
                A probabilistic answer to a question usually settled by vibes:
                how far is Manchester United from a Premier League title, and
                what would actually close the gap? Nine seasons of Big-5 data, a
                nested backtest, and a simulator in which the rivals are allowed
                to react.
              </p>

              <div className="hero-stats">
                <Stat
                  label="Readiness today"
                  value={`${score(readiness.readiness)}/100`}
                  hint={`Elo ${Math.round(readiness.elo)}`}
                  tone="hot"
                />
                <Stat
                  label="At season start"
                  value={`${score(readiness.readiness_start)}/100`}
                  hint={`Elo ${Math.round(readiness.row_start.elo_start)}`}
                />
                <Stat
                  label="Simulator P(title)"
                  value={pct(readiness.elo_scenarios.find((s) => s.elo_boost === 0)?.p_champion ?? 0)}
                  hint="ratings only"
                />
                <Stat
                  label="Elo to the 10% line"
                  value={eloToTen ? `+${Math.round(eloToTen.delta)}` : "—"}
                  hint="via the index"
                  tone="gold"
                />
              </div>
            </div>

            <div className="hero-dial">
              <div className="dial-wrap">
                <svg
                  viewBox="0 0 180 180"
                  className="dial dial-lg"
                  role="img"
                  aria-label={`Title readiness ${score(readiness.readiness)} out of 100`}
                >
                  <circle className="dial-track" cx="90" cy="90" r="74" />
                  <circle
                    className="dial-fill"
                    cx="90"
                    cy="90"
                    r="74"
                    strokeDasharray={`${dash} ${circumference}`}
                  />
                </svg>
                <div className="dial-center dial-center-lg">
                  <span className="dial-number">{score(readiness.readiness)}</span>
                  <span className="dial-unit">out of 100</span>
                </div>
              </div>
              <p className="hero-dial-caption">
                Title Readiness Index
                <br />
                <span>
                  logistic · four levers · LOO log loss{" "}
                  {readiness.index.metrics.log_loss.toFixed(4)}
                </span>
              </p>
            </div>
          </section>

          <Section
            id="lab"
            kicker="01 · The index"
            title="How far away, and why"
            lede={
              <>
                The index is a logistic regression on four things a club can
                change or be. Move the levers: the bars are the exact
                contributions to the log-odds behind the score, not a SHAP
                approximation.
              </>
            }
          >
            <ReadinessLab />
          </Section>

          <Section
            id="sensitivity"
            kicker="02 · The inverse question"
            title="What would have to be true"
            lede={
              <>
                The same model, solved backwards. For a target probability, how
                much would a single lever have to move if nothing else did?
              </>
            }
          >
            <SensitivityTable />
          </Section>

          <Section
            id="response"
            kicker="03 · The rival response"
            title="A transfer is not judged alone"
            lede={
              <>
                Every other club gets a vote. This is the season simulator run
                across two axes — United&apos;s gain and the response of the
                teams it has to beat — instead of the usual ceteris paribus
                fantasy.
              </>
            }
          >
            <RivalSurface />
          </Section>

          <Section
            id="engines"
            kicker="04 · Two engines"
            title="They disagree. Good."
            lede={
              <>
                The index and the simulator answer different questions with
                different information. The disagreement is shown rather than
                averaged away.
              </>
            }
          >
            <Engines />
          </Section>

          <Section
            id="credibility"
            kicker="05 · Evidence"
            title="How much should you trust this?"
            lede={
              <>
                The nested cross-validation, the forward test that can embarrass
                the model, and the ablation that decides which features earn
                their place.
              </>
            }
          >
            <Credibility />
          </Section>

          <Section
            id="league"
            kicker="06 · Context"
            title="United are not special"
            lede={
              <>
                The same index applied to all twenty clubs. It is a measuring
                stick, not a narrative device.
              </>
            }
          >
            <LeagueTable />
          </Section>

          <Section
            id="limits"
            kicker="07 · Limits"
            title="What this is not"
          >
            <ul className="limits">
              <li>
                <strong>Not a betting model.</strong> Single-season
                probabilities are wide. The Elo-to-goals model explains roughly
                18% of match-level variance; the rest is football.
              </li>
              <li>
                <strong>An Elo-only simulation.</strong> A transfer window
                collapses into one number. No tactics, injuries, fixture
                congestion or dressing-room chemistry.
              </li>
              <li>
                <strong>Few positive cases.</strong> 91 contenders across 880
                club-seasons, and three in the forward test. Differences of a
                few thousandths of log loss are not decisive.
              </li>
              <li>
                <strong>Association, not causation.</strong> Elo and xG
                difference correlate at 0.90; read their weights as one
                &ldquo;on-pitch strength&rdquo; term.
              </li>
              <li>
                <strong>Partial equilibrium.</strong> The sensitivity table
                moves one lever while holding near-duplicates fixed — a
                counterfactual football rarely produces.
              </li>
              <li>
                <strong>Repaired data.</strong> Seven corrupt xG cells were
                removed; the headline model metrics fell when they went. That is
                the honest direction.
              </li>
              <li>
                <strong>The rival set is chosen by rating.</strong> The top six
                on this snapshot are Arsenal, Manchester City, Liverpool,
                Brighton, Aston Villa and Bournemouth — not the six biggest
                reputations.
              </li>
              <li>
                <strong>The money bridge is weak.</strong> About 75 Elo per 1.0
                log squad value, R² 0.07. An equivalence for the axis label, not
                a causal price list.
              </li>
            </ul>
          </Section>
        </div>
      </main>

      <footer className="footer">
        <div className="shell footer-inner">
          <div>
            <p className="footer-brand">The Gap to Glory</p>
            <p>
              Data: football-data.co.uk, Understat via Kaggle, Transfermarkt.
              Python, XGBoost, scikit-learn, and a static Next.js export.
            </p>
          </div>
          <div className="footer-meta">
            <p>46 tests · nested CV · forward test · no live backend</p>
            <p className="muted">
              Figures are regenerated from the pipeline, not hand-typed.
            </p>
          </div>
        </div>
      </footer>
    </>
  );
}
