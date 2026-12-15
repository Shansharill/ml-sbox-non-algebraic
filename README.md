# Percobaan 2 — Konstruksi S-box 8-bit Non-Aljabar (0% Polinomial GF(2^8)) Berbasis Machine Learning + Streamlit

Proyek eksperimen kedua yang keluar sepenuhnya dari pendekatan aljabar polinomial *irreducible* $GF(2^8)$: hanya mensyaratkan **Bijective** & **Balanced**, lalu mengoptimalkan seluruh metrik kriptografi (**NL, BIC-NL, LAP, DU/DAP, SAC, BIC-SAC, Algebraic Degree, Fixed Points, Cycle Structure**) menggunakan **ML-Guided Bijective Swap Search (`MLPReg` Move-Selector)** + **Post-Affine Polish ($K \in GL(8,2)$) + Optimasi Eksak $C \in [0..255]$**.

## Struktur Folder
- `src/crypto/` — Audit 256 polinomial derajat 8, 6 generator non-polinomial, mesin incremental Numba WHS+DDT (`swap_engine.py`), metrik S-box, dan `AES-128 CBC`.
- `src/ml/` — *Feature engineering* 22 fitur *swap* bebas *data leakage*, ekspor bobot `MLPReg` eksak ke Numba `@njit`, dan *Post-Affine Polish*.
- `scripts/` — Skrip eksperimen *reproducible* berurutan (`00` s.d. `03`).
- `artifacts/` — Dataset parquet, model ML terpilih, riwayat pencarian, grafik, dan tabel audit 6 S-box (`final_sboxes.json`).
- `docs/catatan_progres_dan_keputusan.md` — Jurnal riset lengkap beserta 2 *Mid-Research Pivots* & audit anti-confounder.
- `tests/` — Unit test matematis, paritas Numba-ML, anti-leakage, & NIST FIPS-197 (`pytest`).
- `app/streamlit_app.py` — Dashboard web interaktif **5 Tab** (Audit 256 Polinomial, Pipeline ML + Live Race, Audit 6 S-box Lintas Percobaan, Demo Teks & Gambar `AES-128 CBC`).

## Cara Menjalankan
```bash
cd percobaan_2_non_aljabar_ml
pip install -r requirements.txt

# Menjalankan aplikasi Streamlit (memuat semua artefak secara instan)
python -m streamlit run app/streamlit_app.py

# Menjalankan unit test
python -m pytest -v

# (Opsional) Menjalankan ulang seluruh pipeline eksperimen dari awal
python scripts/00_audit_and_survey.py
python scripts/01_generate_swap_dataset_and_eda.py
python scripts/02_train_and_benchmark_ml.py
python scripts/03_ml_search_and_post_polish.py
```
