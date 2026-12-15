# Catatan Progres, Temuan Empiris, & Keputusan Adaptif — Percobaan 2 (S-box Non-Aljabar + ML)

> **Tujuan Percobaan 2:** Menjawab masukan presentasi agar konstruksi S-box **tidak dikunci pada pendekatan aljabar polinomial *irreducible* $GF(2^8)$**. Syarat mutlak hanya **Bijective** dan **Balanced**, sementara seluruh metrik kriptografi lainnya (**NL, BIC-NL, LAP, DU/DAP, SAC, BIC-SAC, Algebraic Degree, Fixed Points, Cycle Structure**) dioptimalkan secara nyata menggunakan **Machine Learning** dengan keputusan adaptif di tengah penelitian berdasarkan temuan empiris.

---

## Peta Jalan & Status Batch

| Batch | Fokus Eksperimen | Status | Artefak Utama |
| :---: | :--- | :---: | :--- |
| **Batch 0** | Audit Tuntas 256 Polinomial Derajat 8 + Survei 6 Famili Non-Polinomial + Pilot SPN-3 ML | **Selesai** | `src/crypto/poly_audit.py`, `src/crypto/non_algebraic_generators.py`, `artifacts/poly_audit_256.json`, `artifacts/non_poly_survey.json`, `artifacts/spn3_negative_pilot.json` |
| **Batch 1** | Generasi Dataset Lintasan 36.000 Kandidat *Swap* (Zero-Leakage GroupSplit) & EDA | **Selesai** | `src/crypto/swap_engine.py`, `src/ml/swap_features.py`, `artifacts/swap_dataset.parquet`, `artifacts/eda_summary.json` |
| **Batch 2** | *Ablation Study* Anti-Confounder (Within-State) & Benchmark 10 Model ML Move-Selector | **Selesai** | `scripts/02_train_and_benchmark_ml.py`, `artifacts/model_comparison.json`, `artifacts/best_swap_selector.joblib` |
| **Batch 3** | Uji Adil ML-Guided vs Random Swap (15 Unseen Seeds) + Deep Multi-Start Hunt + Pivot #2 (*Post-Affine Polish*) | **Selesai** | `src/ml/deep_ml_search.py`, `src/ml/post_polish.py`, `artifacts/search_history.json`, `artifacts/final_sboxes.json` |
| **Batch 4** | Unit Test (`pytest`), Demo `AES-128 CBC` Teks & Gambar, + Dashboard Streamlit 5 Tab | **Selesai** | `tests/test_percobaan2_engine.py`, `app/streamlit_app.py` |

---

## Batch 0 — Pra-Eksperimen: Audit 256 Polinomial & Survei 6 Famili Non-Polinomial

### 1. Audit Eksak Seluruh 256 Polinomial Derajat 8 (`0x100`–`0x1FF`)
Untuk menjawab pertanyaan presentasi secara objektif berbasis data (bukan asumsi), seluruh 256 polinomial derajat 8 diuji tanpa filter awal pada dua definisi tahap pertama AES:

| Metode Tahap 1 | 30 Polinomial *Irreducible* | 226 Polinomial *Reducible* |
| :--- | :--- | :--- |
| **Invers Perkalian Sejati** ($x \cdot y \equiv 1 \bmod P$, *Extended Euclidean*) | **30 / 30 bijektif** (`NL = 112`, `DU = 4`) | **0 / 226 bijektif** (seluruhnya gagal karena pembagi nol, $\gcd(x, P) \neq 1$; maksimum hanya 240 dari 255 elemen tak-nol yang punya invers) |
| **Rumus Pintas Pangkat $x^{254} \bmod P$** | **30 / 30 bijektif** (`NL = 112`, `DU = 4`) | **62 / 226 bijektif**, namun **hancur secara kriptografi**:<br>• **59 polinomial:** `NL = 0`, `DU = 256` *(linear total!)*<br>• **3 polinomial terbaik** (`0x117`, `0x16B`, `0x1A9` — hasil kali 2 faktor derajat 4): mentok **`NL = 64`**, **`DU = 64`** (`DAP = 0,25` — **16× lebih lemah dari AES**) |

**Kesimpulan Batch 0A:** Melepas filter *irreducible* pada rumus invers AES terbukti gagal total. Jika ingin keluar dari pendekatan polinomial $GF(2^8)$ secara sah dan kuat, kita harus **meninggalkan rumus invers polinomial** dan beralih ke konstruksi **non-polinomial**.

### 2. Survei 6 Famili Non-Polinomial (150 Sampel / Famili, 100% Bijective & Balanced)

| Famili Non-Polinomial (0% Polinomial Derajat 8) | Bijektif | NL Max | NL Mean | BIC-NL Max | DU Min | DU Mean | SAC `loss_score` Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Permutation ($S_{256}$) | 100% | 96 | 92,5 | 98 | 10 | 11,4 | 0,0408 |
| Chaos Logistic Map | 100% | 96 | 89,1 | 98 | 10 | 34,4 | 0,0459 |
| 3-Round Feistel (4-bit Optimal) | 100% | 96 | 96,0 | 96 | 16 | 16,0 | 0,1045 |
| 4-Round Feistel (4-bit Optimal) | 100% | 96 | 92,5 | 96 | 10 | 15,1 | 0,0495 |
| 3-Round MISTY (4-bit Optimal) | 100% | 96 | 96,0 | 96 | 16 | 16,1 | 0,1041 |
| 3-Layer SPN (6 × 4-bit Optimal + $GL(8,2)$) | 100% | 96 | 92,3 | 98 | 10 | 11,6 | 0,0410 |

### 3. Temuan Negatif Pilot & **KEPUTUSAN ADAPTIF #1 (Mid-Research Pivot #1)**
* **Uji Pilot Awal (Macro-Level ML pada SPN-3):** Kami menguji apakah model `LightGBM` dapat memprediksi kualitas multi-objektif 8-bit dari fitur komponen 4-bit & kopling lintas-nibble pada `1.200` jaringan SPN-3 (`NL ∈ [66, 96]`, `DU ∈ [10, 26]`).
* **Temuan Empiris Negatif (Jujur):** Model ML menghasilkan **Test $R^2 = -0{,}1503$** dan **Spearman $\rho = -0{,}0112$** (gagal total menangkap sinyal global setelah komposisi 3 lapis non-linear!), dan plafon SPN-3/Chaos acak pun mentok di `NL ≤ 96`, `DU ≥ 10`.
* **Keputusan Adaptif #1 (Pivot ke *Micro-Level ML Move-Selector* di $S_{256}$):**
  * Alih-alih memaksa ML di ruang parameter global yang *chaotic*, kita **memindahkan ML ke level aksi mikro** dalam ruang permutasi bijektif $S_{256}$: setiap langkah adalah pertukaran dua nilai `swap(S[x1], S[x2])` yang **100% menjamin sifat Bijective & Balanced tanpa polinomial apa pun**.
  * Untuk setiap S-box, terdapat $\binom{256}{2} = 32.640$ kandidat *swap*, dan evaluasi eksak WHS+DDT membutuhkan $16.384 + 508$ operasi. Model ML dilatih sebagai **Move-Selector** yang menyaring kandidat *swap* hanya memakai **22 fitur proksi ringan $O(96)$** (~170× lebih murah dari evaluasi eksak!).

---

## Batch 1 — Dataset Lintasan 36.000 Kandidat *Swap* & EDA

* **Konstruksi Dataset (`artifacts/swap_dataset.parquet`):** `50` lintasan S-box independen × `4` tahap optimasi (`0`, `250`, `1.500`, `8.000` langkah) × `180` kandidat *swap* = **`36.000` sampel** (`0` *missing values*, selesai dalam `14,55 detik` dengan Numba `@njit`).
* **Anti-Leakage Ketat (`GroupSplit` berbasis `traj_id`):** Train = 35 S-box (`25.200`), Val = 7 S-box *unseen* (`5.040`), Test = 8 S-box *unseen* (`5.760`).
* **Temuan Kunci EDA (Alasan Mengapa ML Sangat Dibutuhkan):**
  * Tahap 0 (Random, `NL ≈ 92,7`): peluang *random swap* memperbaiki cost = **`49,73%`**.
  * Tahap 1 (`NL ≈ 99,8`): anjlok ke **`6,22%`**.
  * Tahap 2 (`NL ≈ 101,4`): anjlok ke **`0,91%`**.
  * Tahap 3 (`NL ≈ 102,0`): anjlok ke **`0,22%`** (**99,78% evaluasi *random swap* terbuang sia-sia!**).
* **Kekuatan Sinyal Fitur Zero-Leakage (Train Set):** `hot_dc_w` ($\rho = +0{,}8832$), `hot_dc_w_per_cell` ($\rho = +0{,}8644$), `n_peak_up` ($\rho = +0{,}6144$), `n_max_up` ($\rho = +0{,}6000$), `n_sec_promoted` ($\rho = +0{,}5003$).

---

## Batch 2 — *Ablation Study* Anti-Confounder & Benchmark 10 Model ML

### 1. **Temuan Metodologis Kritis (Audit Anti-Confounder!)**
Saat uji awal memakai *pooled* ROC-AUC lintas 4 tahap, fitur dasar (`Set A`) tampak mendapat `ROC-AUC = 0,90` secara **semu** hanya karena fitur `state_maxW` memisahkan Tahap 0 (`49,7%` positif) dari Tahap 3 (`0,22%` positif) tanpa mampu memilih *swap* yang lebih baik di dalam S-box yang sama!
* **Perbaikan Metodologi:** Kami mengganti metrik utama menjadi **Mean Within-State ROC-AUC** dan **Mean Within-State Spearman $\rho$** (menilai akurasi ranking secara ketat **di dalam masing-masing S-box individual**).

### 2. Hasil *Ablation Study* (Validation Set, 7 Unseen S-boxes — Zero Stage Confounding)

| Paket Fitur | Model | Within-State ROC-AUC | Within-State Spearman $\rho$ | Hard-Stage Lift@100 |
| :--- | :--- | :---: | :---: | :---: |
| **Set A (`basic_struct`, 8 fitur)** | LogisticRegression | `0,4911` | `-0,0085` | `2,29×` |
| **Set A (`basic_struct`, 8 fitur)** | LightGBMReg | `0,5218` | `+0,0171` | `2,29×` |
| **Set A (`basic_struct`, 8 fitur)** | MLPReg | `0,5026` | `+0,0119` | `0,00×` |
| **Set B (`spectral_ddt_proxy`, 22 fitur)** | LogisticRegression | **`0,9586`** | **`+0,9163`** | **`16,04×`** |
| **Set B (`spectral_ddt_proxy`, 22 fitur)** | LightGBMReg | **`0,9642`** | **`+0,9253`** | **`18,33×`** |
| **Set B (`spectral_ddt_proxy`, 22 fitur)** | **MLPReg** | **`0,9660`** | **`+0,9209`** | **`20,62×`** |

**Bukti Telak:** Set A murni acak (`WS-AUC ≈ 0,50`), sedangkan Set B melompat ke **`WS-AUC > 0,96`** dan **`Hard-Lift@100 = 20,62×`**!

### 3. Benchmark 10 Model & **Keputusan Seleksi Model (*Latency-Aware*)**
* Meskipun `XGBoostReg` (`WS-Rho = 0,9254`, `500×24 = 0,221s`) dan `RandomForestReg` (`WS-AUC = 0,9668`, `500×24 = 15,010s`) sangat akurat, di dalam *hot-loop* pencarian ribuan langkah, latensi per-batch `RandomForestReg` **242× lebih lambat** daripada `MLPReg` (`0,062s`).
* **Model Terpilih: `MLPReg` (64-32 ReLU Neural Network, Set B 22 fitur):**
  * **Validation:** `WS-AUC = 0,9660`, `WS-Spearman = 0,9209`, **`Hard-Lift@100 = 20,62×`** (tertinggi dari seluruh 10 model!), `500×24 = 0,062s`.
  * **Final Unseen Test Set (8 S-box baru, $n = 5.760$, dievaluasi SATU KALI):**
    * **Within-State ROC-AUC = `0,9393`** | **Within-State Spearman $\rho$ = `0,8818`** | **Test $R^2$ = `0,9599`**!
    * **Hard-Stage (`NL ≥ 100`) ROC-AUC = `0,9884`** | Base rate `0,59%` $\to$ `Prec@100 = 16,0%` (**`Lift@100 = 27,11×`**!).
  * Bobot `MLPReg` diekspor eksak ke Numba `@njit` dengan paritas numerik **`max_abs_diff = 4,77 × 10⁻⁷`** terhadap `scikit-learn`.

---

## Batch 3 — Uji Adil *ML-Guided Search*, Deep Multi-Start Hunt, & **Pivot #2 (*Post-Affine Polish*)**

### 1. Uji Adil Head-to-Head (15 Unseen Seeds, Budget Sama = 4.000 Evaluasi Eksak WHS+DDT)

| Metode (Budget = 4.000 Evaluasi Eksak) | Mean Best Cost *(↓)* | Best Cost | Mean NL *(↑)* | Max NL | Mean DU *(↓)* | Mean Accepted |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Swap Hill Climbing (Baseline)** | `1.439.122,6` | `1.224.212,0` | `102,00` | `102` (0/15 capai 104) | `10,13` | `84,2` |
| **ML-Guided Swap (`MLPReg`, $M=24$)** | **`990.778,4` (-31,2%)** | **`850.095,0`** | **`102,27`** | **`104`** | **`8,40`** | **`110,4`** |

* **Signifikansi Statistik (15/15 Clean Sweep — ML menang di SEMUA 15 seed!):**
  * Mann-Whitney U (Cost lebih rendah): **$U = 0{,}0$, $p = 1{,}70 \times 10^{-6}$**.
  * Wilcoxon Signed-Rank (Cost lebih rendah): **$p = 3{,}05 \times 10^{-5}$**.

### 2. Deep Multi-Start ML-Guided Hunt (`12 starts × 18.000 evals = 4,32 Juta` kandidat *swap* tersaring ML dalam `12,41 detik`)
* **10 dari 12 start** berhasil mencapai **`NL = 104` dan `BIC-NL = 104`**, dengan kandidat terbaik (`seed = 2004`) mencapai **`NL = 104`, `BIC-NL = 104`, `DU = 8` (`DAP = 0,03125`), `Deg = 7`** — **0% polinomial $GF(2^8)$!**

### 3. **KEPUTUSAN ADAPTIF #2 (Mid-Research Pivot #2 — *Post-Affine Polish* + Optimasi Eksak $C$)**
* **Temuan Tengah Penelitian:** S-box inti non-aljabar $f^*(x)$ (`seed = 2004`) sudah sangat kuat di `NL=104, BIC-NL=104, DU=8, Deg=7`, tetapi difusi bitnya (`SAC loss_score = 0,03944`, `SAC_max_dev = 0,10938`, `SAC_std = 0,04007`) masih kalah dari AES standar (`0,02584`).
* **Solusi Adaptif:** Menerapkan *Post-Affine Polish* $S(x) = (K \cdot f^*(x) \oplus C) \bmod 2$ dengan $K \in GL(8,2)$ (4.000 global + 5 ronde *local elementary row ops* = ~9.000 kandidat $K$) + optimasi eksak seluruh 256 konstanta $C$.
  * Karena $K \in GL(8,2)$ invertible, **`NL=104`, `DU=8`, `LAP=0,09375`, `DAP=0,03125`, `Deg=7`, Bijective, dan Balanced 100% TERJAGA.**
  * **`SAC loss_score` turun drastis `-52,8%`**: dari `0,03944` $\to$ **`0,01860`**!

---

## Batch 4 — Tabel Audit Kriptografi Final (6 Pembanding Lintas Percobaan)

| Metrik Kriptografi | AES Standar (FIPS-197) | `S-box44` (Paper 1) | Percobaan 1 (Aljabar $GF(2^8)$ + ML) | Baseline Non-Aljabar (Best Chaos) | Percobaan 2A (Non-Aljabar ML Murni) | **Percobaan 2B (Non-Aljabar ML + Polish)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pakai Poly $GF(2^8)$?** | Ya (`0x11B`) | Ya (`0x11B`) | Ya (`0x1C3`) | **Tidak (0%)** | **Tidak (0%)** | **Tidak (0%)** |
| **Bijective / Balanced** | Ya / Ya | Ya / Ya | Ya / Ya | Ya / Ya | Ya / Ya | **Ya / Ya** |
| **NL / BIC-NL** | 112 / 112 | 112 / 112 | 112 / 112 | 96 / 96 | 104 / 104 | **104 / 104** |
| **LAP** *(↓)* | 0,06250 | 0,06250 | 0,06250 | 0,12500 | 0,09375 | **0,09375** |
| **DU / DAP** *(↓)* | 4 / 0,01563 | 4 / 0,01563 | 4 / 0,01563 | 16 / 0,06250 | 8 / 0,03125 | **8 / 0,03125** |
| **Algebraic Degree** *(↑)* | 7 | 7 | 7 | 6 | 7 | **7** |
| **SAC Mean** *(ideal 0,5)* | `0,50488` | `0,50073` | `0,49976` | `0,50415` | `0,50439` | **`0,50098`** *(5× lebih dekat ke 0,5 vs AES)* |
| **SAC Std** *(↓)* | `0,03136` | `0,03130` | `0,02235` | `0,04071` | `0,04007` | **`0,02633`** *(lebih rapat vs AES & `S-box44`)* |
| **SAC Max Dev** *(↓)* | `0,06250` | `0,06250` | `0,04688` | `0,10938` | `0,10938` | **`0,04688`** *(lebih baik vs AES & `S-box44`)* |
| **BIC-SAC Mean** *(ideal 0,5)* | `0,50460` | `0,50237` | `0,50049` | `0,50328` | `0,50391` | **`0,50021`** *(22× lebih dekat ke 0,5 vs AES!)* |
| **Fixed / Opp. Fixed** | **0 / 0** | **1 / 2 (GAGAL)** | **0 / 0** | **0 / 1 (GAGAL)** | **0 / 0** | **0 / 0** |
| **Cycle Structure** | `[87,81,59,27,2]` | `[124,...,1]` | `[185,37,34]` | `[189,57,8,2]` | `[115,40,38,37,26]` | **`[256]` (Siklus Tunggal Sempurna!)** |
| **SAC `loss_score`** *(↓)* | `0,02584` | `0,02423` | `0,01749` | `0,03938` | `0,03944` | **`0,01860`** **(-28,0% vs AES, -23,2% vs `S-box44`)** |

---

## Ringkasan Poin Pertahanan Sidang / Presentasi

1. **Menjawab langsung pertanyaan dosen soal polinomial *reducible*:** Didukung bukti eksak 256 polinomial (Batch 0) — bukan argumen lisan.
2. **Menjawab tuntutan kebaruan non-aljabar:** Percobaan 2B **0% memakai polinomial $GF(2^8)$ maupun tabel invers**, memutus *affine equivalence* AES, namun tetap **100% Bijective & Balanced**, `Deg = 7`, `FP/OFP = 0/0`, siklus tunggal `[256]`, dan **mengalahkan AES Standar pada seluruh metrik SAC/BIC-SAC**!
3. **Kejujuran ilmiah soal *trade-off* NL & DU:** Di seluruh literatur kriptografi dunia, pendekatan murni non-aljabar tanpa struktur *finite field* memang memiliki *trade-off* di kisaran `NL = 104–106`, `DU = 6–8` (vs invers aljabar `NL = 112, DU = 4`). Dengan memiliki **Percobaan 1 (Aljabar + ML)** DAN **Percobaan 2 (Non-Aljabar + ML)** berdampingan, tim menyajikan komparasi ilmiah dua paradigma yang lengkap dan objektif.
4. **Peran ML terbukti secara statistik & bebas *data leakage*:** `MLPReg` pada Set B (`spectral_ddt_proxy`, 22 fitur) mencapai **Test $R^2 = 0{,}9599$**, **Within-State ROC-AUC = `0,9393`**, **Hard-Stage Lift@100 = `27,11×`**, dan mengalahkan *Random Swap* di **15/15 seed unseen** ($p = 1{,}70 \times 10^{-6}$).
