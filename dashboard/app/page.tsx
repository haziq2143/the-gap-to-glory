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
          <nav className="nav" aria-label="Bagian">
            <a href="#lab">Indeks</a>
            <a href="#sensitivity">Invers</a>
            <a href="#response">Respons rival</a>
            <a href="#engines">Dua mesin</a>
            <a href="#credibility">Bukti</a>
            <a href="#league">Liga</a>
          </nav>
        </div>
      </header>

      <main id="top">
        <div className="shell">
          <section className="hero">
            <div className="hero-copy">
              <p className="eyebrow">
                Manchester United · {readiness.season} · delapan laga dimainkan
              </p>
              <h1>Bukan soal satu transfer.</h1>
              <p className="lede">
                Jawaban probabilistik untuk pertanyaan yang biasanya diputuskan
                pakai feeling: seberapa jauh Manchester United dari gelar
                Premier League, dan apa yang benar-benar bisa menutup jaraknya?
                Sembilan musim data Big-5, backtest bersarang, dan simulator
                yang membiarkan rival ikut bereaksi.
              </p>

              <div className="hero-stats">
                <Stat
                  label="Kesiapan hari ini"
                  value={`${score(readiness.readiness)}/100`}
                  hint={`Elo ${Math.round(readiness.elo)}`}
                  tone="hot"
                />
                <Stat
                  label="Saat awal musim"
                  value={`${score(readiness.readiness_start)}/100`}
                  hint={`Elo ${Math.round(readiness.row_start.elo_start)}`}
                />
                <Stat
                  label="P(gelar) simulator"
                  value={pct(readiness.elo_scenarios.find((s) => s.elo_boost === 0)?.p_champion ?? 0)}
                  hint="hanya rating"
                />
                <Stat
                  label="Elo menuju garis 10%"
                  value={eloToTen ? `+${Math.round(eloToTen.delta)}` : "—"}
                  hint="lewat indeks"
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
                  aria-label={`Kesiapan ${score(readiness.readiness)} dari 100`}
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
                  <span className="dial-unit">dari 100</span>
                </div>
              </div>
              <p className="hero-dial-caption">
                Indeks Kesiapan Gelar
                <br />
                <span>
                  regresi logistik · empat tuas · log loss LOO{" "}
                  {readiness.index.metrics.log_loss.toFixed(4)}
                </span>
              </p>
            </div>
          </section>

          <Section
            id="lab"
            kicker="01 · Indeks"
            title="Seberapa jauh, dan mengapa"
            lede={
              <>
                Indeks ini adalah regresi logistik atas empat hal yang bisa
                diubah atau dimiliki sebuah klub. Geser tuasnya: bar di bawah
                adalah kontribusi tepat terhadap log-odds di balik skor, bukan
                aproksimasi SHAP.
              </>
            }
          >
            <ReadinessLab />
          </Section>

          <Section
            id="sensitivity"
            kicker="02 · Pertanyaan terbalik"
            title="Apa yang harus menjadi kenyataan"
            lede={
              <>
                Model yang sama, diselesaikan terbalik. Untuk sebuah target
                probabilitas, seberapa jauh satu tuas harus bergerak jika hal
                lain tidak berubah?
              </>
            }
          >
            <SensitivityTable />
          </Section>

          <Section
            id="response"
            kicker="03 · Respons rival"
            title="Transfer tidak dinilai sendirian"
            lede={
              <>
                Setiap klub lain punya suara. Ini simulator musim yang dijalankan
                pada dua sumbu — kenaikan United dan respons tim yang harus
                dikalahkannya — bukan fantasi ceteris paribus yang biasa.
              </>
            }
          >
            <RivalSurface />
          </Section>

          <Section
            id="engines"
            kicker="04 · Dua mesin"
            title="Keduanya berbeda. Bagus."
            lede={
              <>
                Indeks dan simulator menjawab pertanyaan berbeda dengan
                informasi berbeda. Perbedaannya ditampilkan, bukan dirata-ratakan
                sampai hilang.
              </>
            }
          >
            <Engines />
          </Section>

          <Section
            id="credibility"
            kicker="05 · Bukti"
            title="Seberapa jauh ini bisa dipercaya?"
            lede={
              <>
                Cross-validation bersarang, forward test yang bisa membuat model
                dipermalukan, dan ablasi yang menentukan fitur mana yang layak
                dipertahankan.
              </>
            }
          >
            <Credibility />
          </Section>

          <Section
            id="league"
            kicker="06 · Konteks"
            title="United tidak istimewa"
            lede={
              <>
                Indeks yang sama diterapkan ke dua puluh klub. Ini alat ukur,
                bukan alat bercerita.
              </>
            }
          >
            <LeagueTable />
          </Section>

          <Section
            id="limits"
            kicker="07 · Batasan"
            title="Apa yang bukan klaim proyek ini"
          >
            <ul className="limits">
              <li>
                <strong>Bukan model taruhan.</strong> Probabilitas satu musim
                sangat lebar. Model Elo-ke-gol menjelaskan sekitar 18% varians
                tingkat laga; sisanya sepak bola.
              </li>
              <li>
                <strong>Simulasi hanya-Elo.</strong> Satu jendela transfer
                diringkas menjadi satu angka. Tanpa taktik, cedera, kepadatan
                jadwal, atau kimia ruang ganti.
              </li>
              <li>
                <strong>Kasus positif sedikit.</strong> 91 kontender di 880
                club-season, dan tiga di forward test. Perbedaan beberapa
                perseribu log loss tidak menentukan.
              </li>
              <li>
                <strong>Asosiasi, bukan kausalitas.</strong> Elo dan selisih xG
                berkorelasi 0.90; baca bobotnya sebagai satu istilah
                &ldquo;kekuatan di lapangan&rdquo;.
              </li>
              <li>
                <strong>Ekuilibrium parsial.</strong> Tabel sensitivitas
                menggerakkan satu tuas sambil menahan yang lain — kontrafaktual
                yang jarang dihasilkan sepak bola.
              </li>
              <li>
                <strong>Data yang diperbaiki.</strong> Tujuh sel xG rusak
                dihapus; metrik utama model justru turun setelahnya. Itu arah
                yang jujur.
              </li>
              <li>
                <strong>Set rival dipilih berdasarkan rating.</strong> Enam
                teratas pada snapshot ini adalah Arsenal, Manchester City,
                Liverpool, Brighton, Aston Villa, dan Bournemouth — bukan enam
                reputasi terbesar.
              </li>
              <li>
                <strong>Jembatan uangnya lemah.</strong> Sekitar 75 Elo per 1.0
                log nilai skuad, R² 0.07. Sebuah ekuivalensi untuk label sumbu,
                bukan daftar harga kausal.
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
              Python, XGBoost, scikit-learn, dan ekspor Next.js statis.
            </p>
          </div>
          <div className="footer-meta">
            <p>46 tes · nested CV · forward test · tanpa backend langsung</p>
            <p className="muted">
              Angka dihasilkan ulang dari pipeline, bukan diketik manual.
            </p>
          </div>
        </div>
      </footer>
    </>
  );
}
