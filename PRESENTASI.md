# Script Presentasi — The Gap to Glory

**Durasi:** 10–12 menit + Q&A
**Audiens:** data science / analytics portfolio review
**Format:** 13 slide, dengan demo dashboard di slide 12
**Bahasa:** Indonesia; istilah statistik tetap Inggris

> Cara pakai: bagian **[Di layar]** adalah isi slide. Bagian tanpa tanda adalah
> yang diucapkan. Kalimat dalam *miring* adalah arahan panggung, bukan untuk dibaca.

---

## Persiapan 5 menit sebelum tampil

- [ ] `cd dashboard && npm run dev` → buka `http://localhost:3000`
- [ ] Pastikan tab dashboard sudah terbuka dan sudah di-refresh sekali
- [ ] Siapkan backup: screenshot Lab, Surface, dan Credibility kalau demo gagal
- [ ] Reset Lab ke preset **"United hari ini"**
- [ ] Tutup notifikasi; zoom browser 100%
- [ ] Hafalkan tiga angka: **7.8**, **+40**, **5.3%**

---

## Slide 1 — Judul (30 detik)

**[Di layar]**
> **The Gap to Glory**
> Seberapa jauh Manchester United dari gelar Premier League?
> *The Gap to Glory — probabilistic simulator*

**Script:**

Selamat pagi. Nama saya [nama], dan ini proyek yang saya sebut **The Gap to Glory**.

Setiap musim panas, kita mendengar kalimat yang sama: *"United cuma butuh satu atau dua transfer lagi."* Proyek ini mencoba mengubah kalimat itu menjadi angka: seberapa jauh sebenarnya, dan apa yang benar-benar bisa menutup jaraknya.

---

## Slide 2 — Masalahnya (1 menit)

**[Di layar]**
> 2012/13 — gelar terakhir
> 2025/26 — finis ke-3, 71 poin, **1.87 PPG**
> Pertanyaannya bukan "siapa juara", tapi **"seberapa jauh, dan apa yang menutup jaraknya?"**

**Script:**

United terakhir juara di 2012/13. Musim 2025/26 mereka finis ketiga dengan 71 poin — pertama kali kembali ke tiga besar sejak 2022/23.

Tapi 71 poin itu **1.87 poin per pertandingan**. Dan di proyek ini, standar "bersaing gelar" adalah **2.05 poin per pertandingan**, sekitar 78 poin semusim. Jadi finis ketiga dan bersaing gelar itu **dua hal berbeda**.

*Berhenti sebentar.*

Pertanyaan proyek ini bukan "siapa yang akan juara". Pertanyaannya: **seberapa jauh United, dan apa yang harus berubah?**

---

## Slide 3 — Target statistik (1 menit)

**[Di layar]**
> **Contention band = PPG ≥ 2.05** (≈ 78 poin)
> 880 club-season · **91 positif** (10.3%)
> Bukan "juara" — juara cuma 1 positif per musim

**Script:**

Ini keputusan desain paling penting di proyek ini.

Kalau targetnya "juara", dalam sembilan musim kita cuma punya **sembilan** contoh positif. Model tidak akan belajar apa-apa. Jadi targetnya saya ubah menjadi **contention band**: tim yang menembus 2.05 PPG.

Hasilnya: **91 positif dari 880 club-season**. Cukup untuk dilatih, dan tetap bermakna secara sepak bola — karena tim yang menembus 2.05 PPG hampir selalu berada di perebutan gelar.

---

## Slide 4 — Data (1 menit)

**[Di layar]**
> Big-5, 2015/16–2023/24
> **55.575** laga · **18.085** laga ber-xG · **880** club-season · **1.018** valuasi skuad
> EPL 2024/25–2026/27 untuk narasi + forward test
> Elo dihitung sendiri dari **56.415** laga (sampai 26 Okt 2026)

**Script:**

Datanya lima liga besar, sembilan musim: sekitar 55 ribu pertandingan, 18 ribu di antaranya punya xG, dan 880 club-season yang lengkap.

Untuk Premier League, saya tambahkan data 2024/25 sampai 2026/27 — itu yang membuat **forward test** mungkin.

Satu catatan jujur: ClubElo tidak bisa diakses, jadi Elo saya hitung sendiri dari 56 ribu pertandingan. Ini bukan angka ClubElo. Tapi karena semua fitur dan target dinormalisasi **di dalam liga dan musim**, perbandingan antar klub tetap valid.

---

## Slide 5 — Metode (1 menit)

**[Di layar]**
> Fitur **lagged** — hanya informasi sebelum musim dimulai
> Baseline wajib: **Elo-only logistic**
> **Nested leave-one-season-out CV**
> Promoted club: NaN + flag, bukan imputasi palsu

**Script:**

Semua fitur **lagged**. Baris untuk musim N hanya boleh memakai informasi yang diketahui sebelum musim N dimulai. Kalau tidak, itu bocor.

Baseline-nya wajib: **logistic regression yang cuma tahu Elo**. Kalau model kompleks tidak mengalahkan baseline ini, kompleksitasnya tidak layak.

Validasi pakai **nested leave-one-season-out**: setiap musim jadi test set, dan hyperparameter dipilih di dalam fold latih. Jadi tidak ada selection bias.

Klub promosi saya biarkan kosong dan saya beri flag — mengimputasi musim sebelumnya yang tidak ada itu lebih buruk daripada jujur bilang "tidak tahu".

---

## Slide 6 — Hasil model (1,5 menit)

**[Di layar]**

| Model | Log loss | Brier | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|
| XGBoost (11 fitur) | **0.1651** | 0.0461 | **0.7474** | 0.9306 |
| Elo-only logistic | 0.1685 | 0.0483 | 0.7090 | **0.9368** |
| Base rate | 0.3329 | 0.0928 | 0.0932 | 0.4504 |

> Forward test: menang 2024/25, **kalah 2025/26**, menang pooled — edge 0.015, tidak signifikan

**Script:**

Hasilnya begini. XGBoost menang tipis di log loss: **0.1651** lawan **0.1685** untuk Elo-only. Selisihnya **0.0034**.

Tapi perhatikan: baseline Elo **menang di ROC-AUC**, 0.9368 lawan 0.9306. Jadi ini bukan kemenangan telak. Dengan 91 positif, selisih sebesar itu kecil.

Lalu forward test — inilah ujian yang bisa mempermalukan model. Di 2024/25 model menang. Di 2025/26 model **kalah** dari Elo-only. Secara gabungan model menang, tapi edge-nya 0.015 dengan tiga kasus positif. Itu **tidak signifikan secara statistik**.

*Berhenti sebentar, lihat audiens.*

Saya sengaja menampilkan ini. Tabel ini uji kredibilitas, bukan lap kemenangan.

Satu lagi dari ablasi: satu-satunya blok yang benar-benar menambah nilai adalah **nilai pasar**. xG cuma menambah **0.0003** di atas form — karena form sudah mengandung selisih gol, dan xG berkorelasi 0.92 dengan form. Stabilitas manajer justru membuat model lebih buruk, jadi saya keluarkan.

---

## Slide 7 — Tiga bug data (1 menit)

**[Di layar]**
> 1. Batas musim COVID — 2019/20 selesai 2 Agustus 2020
> 2. Identitas klub — fingerprint fixture, bukan fuzzy name
> 3. **7 sel xG rusak** — 364–983, contoh Spurs 0–0 United `xg_home = 888`

**Script:**

Ada tiga bug data yang layak diceritakan, karena semuanya ditemukan oleh validasi, bukan oleh model yang tiba-tiba gagal.

Pertama, musim COVID. 2019/20 selesai 2 Agustus 2020, dan aturan "Juli berarti musim baru" salah menempatkan laga. Watford dan Norwich dapat musim hantu. Perbaikannya: label musim diwarisi dari fixture, bukan dari kalender.

Kedua, identitas klub. Transfermarkt bilang "1.FC Köln", Understat bilang "FC Cologne". Fuzzy matching menghasilkan pasangan yang terlihat benar tapi salah. Solusinya: cocokkan lewat fingerprint fixture, lalu paksa satu-ke-satu per liga-musim.

Ketiga, **tujuh sel xG berisi ratusan**. Salah satunya Tottenham 0–0 United dengan `xg_home = 888`. Setelah dibersihkan, PR-AUC model justru **turun** dari 0.7597 ke 0.7474. Itu arah yang jujur: data kotor tadinya membuat model terlihat lebih baik.

---

## Slide 8 — Indeks Kesiapan (1,5 menit)

**[Di layar]**
> **7.8/100** hari ini (Elo 1667)
> **11.1/100** di awal musim (Elo 1725)
> xG 51% · Elo 39% · bukan promosi 6% · nilai skuad 4%
> 9/9 fold: semua koefisien stabil

**Script:**

Sekarang bagian yang bisa dijelaskan ke orang non-teknis.

Saya buat **Indeks Kesiapan**: regresi logistik dengan empat tuas — Elo, selisih xG, nilai skuad relatif, dan status promosi.

Hari ini United dapat **7.8 dari 100**. Di awal musim, dengan Elo 1725, dapat **11.1**.

Yang menarik adalah dekomposisinya: **51%** datang dari xG, **39%** dari Elo, **6%** karena bukan klub promosi, dan cuma **4%** dari nilai skuad.

Artinya: cerita "beli satu pemain mahal" memperbaiki bagian **terkecil** dari masalah. Bukan bagian terbesar.

Dan semua koefisien mempertahankan tanda di **9 dari 9 fold** — jadi ini bukan kebetulan satu split.

---

## Slide 9 — Apa yang harus menjadi kenyataan (1 menit)

**[Di layar]**

| Target | Elo | Nilai skuad | xGD/laga |
|---|---:|---:|---:|
| 10% | 1707 (**+40**) | 1.78× | +0.79 |
| 25% | 1872 (**+205**) | 5.43× | +1.64 |
| 50% | tidak bisa satu tuas | — | — |

**Script:**

Model yang sama saya selesaikan terbalik. Kalau mau peluang 10%, United butuh **+40 Elo**, atau nilai skuad 1.78 kali median, atau xGD +0.79.

Untuk 25%, butuh **+205 Elo** — atau nilai skuad 5.43 kali median, yang tidak realistis.

Untuk 50%, **tidak ada satu tuas pun** yang cukup. Harus kombinasi.

Tapi ini **partial equilibrium**: satu tuas bergerak, yang lain diam. Sepak bola jarang begitu. Karena itu slide berikutnya penting.

---

## Slide 10 — Respons rival (1,5 menit)

**[Di layar]**
> +200 Elo sendirian → **32.5%**
> +200 Elo, enam rival +100 → **5.3%**
> +200 Elo, semua rival +150 → **1.6%**
> Respons seragam = diagonal sempurna

**Script:**

Ini inti proyeknya.

Kalau United naik **+200 Elo** dan tidak ada yang bereaksi, peluang juara **32.5%**. Terlihat seperti jalan yang jelas.

Tapi kalau enam rival teratas juga naik **+100 Elo**, peluangnya jatuh ke **5.3%**. Respons rival menghapus **lebih dari 80%** keuntungannya.

Kalau semua rival naik +150, tinggal **1.6%**.

Dan ada satu sifat matematis yang saya tampilkan, bukan sembunyikan: karena model hanya melihat **selisih Elo**, kenaikan seragam untuk semua rival sama dengan tidak ada kenaikan sama sekali. Permukaannya jadi diagonal sempurna. Itu bukan bug — itu definisi kekuatan relatif.

*Pause.*

Jadi "ceteris paribus" di proyek ini bukan asumsi netral. Itu justru asumsi yang paling menguntungkan United.

---

## Slide 11 — Dua mesin, dua jawaban (1 menit)

**[Di layar]**
> Indeks: **7.8%** peluang contention band
> Simulator: **0.3%** band · **0.1%** juara
> Base rate empiris Elo 1650–1700: **11.6%** (10 dari 86)
> Tidak pernah dirata-ratakan

**Script:**

Di dashboard ada dua mesin, dan keduanya **tidak sepakat**.

Indeks bilang **7.8%** untuk contention band. Simulator bilang **0.3%** untuk band, dan **0.1%** untuk juara.

Kenapa beda? Indeks melihat xG dan nilai skuad, dan menjawab "apakah profil United mirip tim contender". Simulator cuma melihat Elo, lalu mengundi 38 laga 10.000 kali.

Dua-duanya punya kelemahan. Base rate empiris untuk klub yang masuk musim di Elo 1650–1700 adalah **11.6%** — jadi tidak ada mesin yang sekadar "benar".

Yang penting: saya **tidak merata-ratakan** keduanya. Satu angka campuran akan menyembunyikan perbedaan, bukan menjelaskannya.

---

## Slide 12 — Demo dashboard (2 menit)

**[Di layar]** Dashboard di `localhost:3000`

**Script:**

Sekarang saya tunjukkan versi interaktifnya.

*Buka dashboard, scroll ke Lab.*

Ini Indeks Kesiapan. Empat tuas. United hari ini **7.8**.

*Geser Elo dari 1667 ke 1900.*

Naik ke **28.6**. Satu tuas, +233 Elo, menaikkan kesiapan sekitar 21 poin. Ini tuas terkuat.

*Klik "United hari ini" untuk reset.*

Balik ke **7.8**.

*Scroll ke tabel sensitivitas.*

Untuk 10%, butuh **+40 Elo**. Untuk 25%, **+205**. Untuk 50%, tidak ada satu tuas yang cukup.

*Scroll ke Rival Surface. Klik preset "United +200, rival +100".*

Ini yang tadi: **5.3%**, dengan biaya respons **−27.2 poin** dibanding kalau rival diam.

*Klik "Sembilan belas klub".*

Lihat: semuanya diagonal. Ini bukti bahwa model hanya peduli selisih Elo.

*Scroll ke Credibility.*

Dan ini bukti yang saya sebut tadi: CV, forward test, ablasi. Termasuk 2025/26 yang **kalah** dari baseline. Saya biarkan terlihat.

*Scroll ke League Table.*

Terakhir: indeks yang sama untuk semua klub. Arsenal 54, City 43, Liverpool 13, Chelsea 8, United **7.8**. United tidak istimewa — dan itu justru yang membuat indeks ini bisa dipercaya.

---

## Slide 13 — Batasan dan penutup (1 menit)

**[Di layar]**
> Elo-only · 18% varians · 3 kasus positif · snapshot 8 laga · jembatan uang lemah
> **Kesimpulan:** gap-nya nyata, terukur, dan sebagian besar **relatif**

**Script:**

Saya tutup dengan batasannya.

Ini simulasi **hanya-Elo**: tidak ada taktik, cedera, atau kimia ruang ganti. Model Elo-ke-gol menjelaskan sekitar **18%** varians hasil laga; sisanya sepak bola. Forward test cuma punya **tiga** kasus positif. Datanya snapshot setelah **delapan** laga. Dan jembatan uangnya lemah: sekitar 75 Elo per 1.0 log nilai skuad, dengan R² hanya 0.07 — itu ekuivalensi, bukan harga kausal.

Jadi kesimpulannya bukan "United akan juara tahun X".

Kesimpulannya: **jaraknya nyata, bisa diukur, dan sebagian besar relatif.** United bukan satu transfer lagi dari gelar. Tuas terdekat adalah +40 Elo — tapi begitu rival ikut bergerak, keuntungan itu menyusut. Jalan ke gelar harus datang dari coaching, efisiensi rekrutmen, dan akademi — bukan dari belanja saja.

Terima kasih.

---

# Versi 5 menit

Kalau waktu cuma 5 menit, pakai urutan ini:

1. **Slide 1–2** — hook dan masalah (45 detik)
2. **Slide 3** — target 2.05 PPG (30 detik)
3. **Slide 6** — hasil CV + forward test, sebut yang kalah (1 menit)
4. **Slide 8** — indeks 7.8, dekomposisi (45 detik)
5. **Slide 10** — 32.5% → 5.3% (1 menit)
6. **Slide 12** — demo singkat: Elo 1900, surface preset (1 menit)
7. **Slide 13** — batasan + penutup (30 detik)

Kalau demo berisiko, ganti dengan screenshot dan tetap sebut angkanya.

---

# Bank Q&A

**"Kenapa targetnya 2.05 PPG, bukan juara?"**
Karena "juara" hanya memberi satu positif per musim. 2.05 PPG memberi 91 positif dari 880 club-season, dan secara empiris hampir selalu berarti berada di perebutan gelar. 2.05 ≈ 78 poin. Itu pilihan desain, bukan angka sakral.

**"Kenapa Elo dihitung sendiri?"**
ClubElo tidak bisa diakses dari environment build. Elo sendiri membuat pipeline reproducible dari arsip pertandingan. Semua fitur dan target dinormalisasi di dalam liga-musim, jadi skala internal tidak masalah.

**"Kenapa tidak pakai deep learning?"**
880 baris, 91 positif. Deep learning akan menghafal. XGBoost dan logistic regression lebih tepat untuk ukuran data ini, dan bisa diinterpretasi. Baseline Elo-only adalah pengaman: kalau model kompleks tidak menang, kompleksitasnya tidak layak.

**"Apakah ini causal?"**
Tidak. Ini asosiasi dan simulasi. Elo dan xG berkorelasi 0.90, jadi bobotnya harus dibaca sebagai satu istilah "kekuatan di lapangan", bukan dua penyebab terpisah. Jembatan uang juga ekuivalensi, bukan harga kausal.

**"Kenapa 0.1% tapi indeks 7.8%?"**
Dua pertanyaan berbeda. 0.1% adalah peluang **juara** dari simulator yang hanya pakai Elo. 7.8% adalah peluang **contention band** dari indeks yang juga melihat xG dan nilai skuad. Keduanya ditampilkan, tidak dirata-ratakan.

**"Kalau United belanja €200 juta, peluangnya berapa?"**
Proyek ini belum punya model net spend. Yang ada: jembatan Elo-nilai skuad, dan itu lemah (R² 0.07). +200 Elo setara sekitar 14 kali nilai skuad, dan itu bukan jalur transfer yang realistis. Ini justru alasan berikutnya saya ingin menambahkan net spend.

**"Kenapa fitur manajer tidak dipakai?"**
Sudah dicoba. Stabilitas manajer membuat log loss lebih buruk (0.1683 vs 0.1651) dan sendirian cuma 0.3146. Saya laporkan sebagai hasil negatif, bukan dihapus diam-diam.

**"Apa next step?"**
Tiga hal: fan chart P(title) per musim sampai 2033/34, refresh otomatis agar snapshot 2026/27 tidak basi, dan model net spend supaya sumbu uang menjadi flow, bukan stock.

**"Apakah bisa dipakai untuk klub lain?"**
Ya. Indeks yang sama sudah diterapkan ke dua puluh klub di liga. Yang berubah cuma input-nya. Model dilatih di Big-5, jadi secara desain tidak khusus United.

**"Data terbarunya sampai kapan?"**
Elo sampai 26 Oktober 2026. Premier League 2026/27 adalah snapshot delapan laga. Dashboard memakai JSON yang di-commit, jadi bisa dibangun ulang tanpa Python, tapi angkanya tidak live sampai pipeline dijalankan lagi.

---

# Cheat sheet angka

| Angka | Arti |
|---|---|
| **2.05 PPG** | Batas contention band (≈78 poin) |
| **880 / 91** | Club-season / positif di data latih |
| **0.1651 vs 0.1685** | Log loss XGBoost vs Elo-only |
| **0.0034** | Selisih log loss, kecil |
| **0.015** | Edge pooled forward test, tidak signifikan |
| **7.8 / 100** | Indeks United hari ini (Elo 1667) |
| **11.1 / 100** | Indeks United di awal musim (Elo 1725) |
| **+40 Elo** | Jarak ke peluang 10% (indeks) |
| **+205 Elo** | Jarak ke peluang 25% (indeks) |
| **32.5% → 5.3%** | +200 Elo tanpa respons vs dengan rival +100 |
| **0.3% / 0.1%** | Simulator: band / juara |
| **75 Elo, R² 0.07** | Jembatan nilai skuad → Elo, lemah |
| **18%** | Varians hasil laga yang dijelaskan model |

---

# Tiga kalimat yang harus dihafal

1. **"Finis ketiga dan bersaing gelar itu dua hal berbeda."**
2. **"+200 Elo terlihat seperti jalan, sampai rival ikut bergerak: 32.5% jadi 5.3%."**
3. **"Jaraknya nyata, terukur, dan sebagian besar relatif."**
