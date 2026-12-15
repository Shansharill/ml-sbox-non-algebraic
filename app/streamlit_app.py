"""Interactive 5-Tab Streamlit Dashboard for Percobaan 2: Non-Algebraic S-box + ML."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.crypto import (
    derive_aes128_key,
    evaluate_image_encryption,
    evaluate_text_encryption,
    make_preset_test_images,
)
from src.crypto.swap_engine import (
    A_IDX,
    B_IDX,
    POPCOUNT_U8,
    S_IN,
    S_OUT,
    make_ddt_lut,
    make_whs_lut,
    run_random_swap_baseline_numba,
)
from src.ml.deep_ml_search import extract_mlp_weights, run_ml_mlp_guided_search_numba

ARTIFACTS_DIR = ROOT / "artifacts"

st.set_page_config(
    page_title="Percobaan 2: S-box Non-Aljabar Berbasis ML",
    page_icon="🧬",
    layout="wide",
)


@st.cache_data
def load_json_artifact(filename: str) -> dict:
    with open(ARTIFACTS_DIR / filename, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_selector_bundle() -> dict:
    bundle = joblib.load(ARTIFACTS_DIR / "best_swap_selector.joblib")
    bundle["mlp_weights"] = extract_mlp_weights(bundle["model"], task=bundle["task"])
    return bundle


def format_sbox_table(sbox: list[int]) -> pd.DataFrame:
    arr = np.array(sbox, dtype=np.uint8).reshape(16, 16)
    hex_grid = [[f"{val:02X}" for val in row] for row in arr]
    labels = [f"{i:X}" for i in range(16)]
    return pd.DataFrame(hex_grid, index=labels, columns=labels)


def main() -> None:
    poly_audit = load_json_artifact("poly_audit_256.json")
    survey = load_json_artifact("non_poly_survey.json")
    spn3_pilot = load_json_artifact("spn3_negative_pilot.json")
    eda = load_json_artifact("eda_summary.json")
    ml_comp = load_json_artifact("model_comparison.json")
    search_hist = load_json_artifact("search_history.json")
    final_sboxes = load_json_artifact("final_sboxes.json")

    prop = final_sboxes["proposed_non_alg_polished"]
    pure = final_sboxes["proposed_non_alg_pure"]
    aes_ref = final_sboxes["aes_standard"]

    # Sidebar summary
    with st.sidebar:
        st.title("🧬 Percobaan 2: Non-Aljabar + ML")
        st.caption("0% Polinomial GF(2^8) • 100% Bijective & Balanced • ML-Guided Swap Search + Post-Affine Polish")
        st.divider()
        st.metric("Proposed NL / BIC-NL", f"{prop['metrics']['nl']} / {prop['metrics']['bic_nl_min']}", delta=f"+{prop['metrics']['nl'] - 96} vs Best Chaos (96)")
        st.metric("Proposed DU (DAP)", f"{prop['metrics']['du']} ({prop['metrics']['dap']:.5f})", delta="vs Chaos (10–34)")
        st.metric("Proposed SAC Mean", f"{prop['metrics']['sac_mean']:.5f}", delta=f"err {abs(prop['metrics']['sac_mean']-0.5):.5f} (AES: 0.00488)")
        st.metric("Proposed BIC-SAC", f"{prop['metrics']['bic_sac_mean']:.5f}", delta=f"err {abs(prop['metrics']['bic_sac_mean']-0.5):.5f} (AES: 0.00460)")
        st.metric("SAC loss_score", f"{prop['metrics']['loss_score']:.5f}", delta=f"{prop['metrics']['loss_score'] - aes_ref['metrics']['loss_score']:+.5f} vs AES", delta_color="inverse")
        st.divider()
        st.markdown(
            f"""
            **Ringkasan Usulan Final (2B):**
            - **Polinomial $GF(2^8)$:** Tidak dipakai (`0%`)
            - **Wajib:** `Bijective=True`, `Balanced=True`
            - **ML Selector:** `{ml_comp['final_test_evaluation']['winner_model']}` (Test $R^2={ml_comp['final_test_evaluation']['test_r2']:.4f}$, Hard-Lift=`{ml_comp['final_test_evaluation']['hard_lift_at_100']:.1f}×`)
            - **FP / OFP:** `{prop['metrics']['fixed_points']} / {prop['metrics']['opposite_fixed_points']}`
            - **Cycle Structure:** `{prop['metrics']['cycles']}`
            """
        )

    st.title("Percobaan 2 — Konstruksi S-box 8-bit Non-Aljabar Berbasis Machine Learning")
    st.caption(
        "Bebas polinomial irreducible derajat 8 & tabel invers GF(2^8): Audit 256 Polinomial → "
        "Pivot Adaptif ke ML-Guided Bijective Swap Search → Post-Affine Polish → Demo AES-128 CBC"
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1️⃣ Audit 256 Polinomial & Survei",
            "2️⃣ Pipeline ML & Pivot Adaptif",
            "3️⃣ Audit & Komparasi Lintas Percobaan",
            "4️⃣ Demo Enkripsi Teks (AES-128 CBC)",
            "5️⃣ Demo Enkripsi Gambar (AES-128 CBC)",
        ]
    )

    # ==========================================================================
    # TAB 1 — AUDIT 256 POLINOMIAL & SURVEI NON-POLINOMIAL (BATCH 0)
    # ==========================================================================
    with tab1:
        st.subheader("1. Pra-Eksperimen: Audit Tuntas Seluruh 256 Polinomial Derajat 8 (0x100–0x1FF)")
        st.markdown(
            "Menjawab secara empiris pertanyaan *'Apakah polinomial reducible bisa menghasilkan S-box bijektif & kuat?'* "
            "dengan menguji **semua 256 polinomial** tanpa filter awal pada dua definisi tahap pertama AES:"
        )
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Irreducible (Valid GF(2^8))", f"{poly_audit['irreducible_count']} / 256", "NL=112, DU=4")
        p2.metric("Reducible: Invers Sejati", f"{poly_audit['true_inverse']['reducible_bijective']} / 226", "0% bijektif (pembagi nol)")
        p3.metric("Reducible: x^254 Bijektif", f"{poly_audit['pow254_shortcut']['reducible_bijective']} / 226", "59 NL=0, 3 terbaik NL=64")
        p4.metric("Reducible x^254 Terbaik", f"NL={poly_audit['pow254_shortcut']['reducible_max_nl']}, DU={poly_audit['pow254_shortcut']['reducible_min_du']}", "16× lebih lemah dari AES")

        col_p1, col_p2 = st.columns([1.25, 1.0])
        with col_p1:
            img_pa = ARTIFACTS_DIR / "batch0_poly_audit.png"
            if img_pa.exists():
                st.image(str(img_pa), caption="Ringkasan Audit Eksak 256 Polinomial Derajat 8", width="stretch")
        with col_p2:
            st.markdown("**3 Polinomial *Reducible* Terbaik pada Shortcut $x^{254} \bmod P$:**")
            st.dataframe(pd.DataFrame(poly_audit["pow254_shortcut"]["best_reducible_examples"]), width="stretch", hide_index=True)
            st.warning(
                "**Kesimpulan Batch 0A:** Melepas filter *irreducible* pada rumus invers AES terbukti gagal secara kriptografi "
                "(0% bijektif pada invers sejati; mentok `NL=64, DU=64` pada shortcut $x^{254}$). Untuk keluar dari pendekatan "
                "polinomial AES secara ilmiah, tahap invers harus diganti total dengan metode **non-polinomial**."
            )

        with st.expander("Lihat Tabel Lengkap 256 Polinomial (Filter Irreducible / Reducible)"):
            poly_filter = st.radio("Filter:", ["Semua (256)", "Irreducible (30)", "Reducible Bijektif x^254 (62)", "Reducible Gagal (164)"], horizontal=True)
            df_poly = pd.DataFrame(poly_audit["records"])
            if poly_filter == "Irreducible (30)":
                df_poly = df_poly[df_poly["is_irreducible"]]
            elif poly_filter == "Reducible Bijektif x^254 (62)":
                df_poly = df_poly[(~df_poly["is_irreducible"]) & (df_poly["pow254_bijective"])]
            elif poly_filter == "Reducible Gagal (164)":
                df_poly = df_poly[(~df_poly["is_irreducible"]) & (~df_poly["pow254_bijective"])]
            st.dataframe(df_poly, width="stretch", hide_index=True)

        st.divider()
        st.subheader("2. Survei 6 Famili Pembangkit Non-Polinomial (150 Sampel / Famili)")
        df_surv = pd.DataFrame(survey["summary"])
        st.dataframe(
            df_surv[["family", "pct_bijective", "nl_max", "nl_mean", "bic_nl_max", "du_min", "du_mean", "sac_loss_mean", "deg_max"]],
            width="stretch",
            hide_index=True,
        )
        img_surv = ARTIFACTS_DIR / "batch0_family_survey.png"
        if img_surv.exists():
            st.image(str(img_surv), caption="Perbandingan NL & DU pada 6 Famili Non-Polinomial (0% Polinomial Derajat 8)", width="stretch")

        st.info(
            f"**Temuan Jujur & Keputusan Adaptif #1 (Mid-Research Pivot #1):**\n"
            f"1. Seluruh 6 famili non-polinomial acak (termasuk Chaos, Feistel-3/4, MISTY-3, SPN-3) mentok di `NL ≤ 96` dan `DU ≥ 10`.\n"
            f"2. Uji pilot *Macro-Level ML Surrogate* pada `{spn3_pilot['n_samples']}` jaringan SPN-3 (fitur komponen 4-bit) menghasilkan "
            f"**Test $R^2 = {spn3_pilot['lgbm_test_r2']}$** dan **Spearman $\\rho = {spn3_pilot['lgbm_test_spearman_rho']}$** (gagal menangkap sinyal global).\n"
            f"3. **Keputusan Pivot #1:** Memindahkan peran ML dari level parameter makro ke **level aksi mikro (*ML-Guided Bijective Swap Move-Selector*)** "
            f"di ruang permutasi $S_{{256}}$ (100% bijektif & balanced pada setiap langkah, tanpa polinomial sama sekali!)."
        )

    # ==========================================================================
    # TAB 2 — PIPELINE ML & PIVOT ADAPTIF (BATCH 1–3)
    # ==========================================================================
    with tab2:
        st.subheader("1. EDA Dataset Lintasan Swap (36.000 Kandidat dari 50 S-box Independen)")
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Total Kandidat Swap", f"{eda['dataset']['n_samples']:,}", "50 S-box × 4 tahap (GroupSplit)")
        e2.metric("Peluang Sukses Tahap Akhir", f"{eda['stage_stats'][-1]['improving_rate_pct']:.2f}%", "99.78% random swap terbuang!")
        e3.metric("Test Within-State AUC", f"{ml_comp['final_test_evaluation']['within_state_roc_auc']:.4f}", f"Test R² = {ml_comp['final_test_evaluation']['test_r2']:.4f}")
        e4.metric("Hard-Stage Lift@100 (Test)", f"{ml_comp['final_test_evaluation']['hard_lift_at_100']:.2f}×", f"Hard ROC-AUC = {ml_comp['final_test_evaluation']['hard_roc_auc']:.4f}")

        col_e1, col_e2 = st.columns(2)
        with col_e1:
            p_st = ARTIFACTS_DIR / "eda_stage_progression.png"
            if p_st.exists():
                st.image(str(p_st), caption="Penurunan Drastis Peluang Sukses Random Swap di Tahap Lanjut", width="stretch")
        with col_e2:
            p_fs = ARTIFACTS_DIR / "eda_feature_signal.png"
            if p_fs.exists():
                st.image(str(p_fs), caption="Korelasi Fitur Swap Zero-Leakage (O(96) vs O(16.384) Penuh)", width="stretch")

        st.divider()
        st.subheader("2. Ablation Study Anti-Confounder & Benchmark 10 Model ML Klasik")
        st.caption(
            "Menghindari jebakan *stage-confounding* (`state_maxW`), seluruh model dinilai dengan metrik ketat "
            "**Mean Within-State ROC-AUC** & **Mean Within-State Spearman ρ** (hanya membandingkan swap pada S-box yang sama persis)."
        )
        df_abl = pd.DataFrame(ml_comp["ablation_study"])
        fig_abl = px.bar(
            df_abl,
            x="model",
            y="within_state_roc_auc",
            color="feature_set",
            barmode="group",
            title="Ablation Study (Within-State ROC-AUC): Set A (~0.50 Acak) vs Set B (>0.95!)",
            labels={"within_state_roc_auc": "Within-State ROC-AUC", "model": "Model", "feature_set": "Paket Fitur"},
        )
        fig_abl.add_hline(y=0.5, line_dash="dash", line_color="red", annotation_text="Random (0.50)")
        st.plotly_chart(fig_abl, width="stretch")

        df_bench = pd.DataFrame(ml_comp["benchmark_10_models"])
        col_b1, col_b2 = st.columns([1.45, 1.0])
        with col_b1:
            st.dataframe(
                df_bench[
                    [
                        "model",
                        "task",
                        "within_state_roc_auc",
                        "within_state_spearman",
                        "hard_lift_at_100",
                        "infer_50k_sec",
                        "batch24_x500_sec",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )
        with col_b2:
            p_fi = ARTIFACTS_DIR / "ml_feature_importance.png"
            if p_fi.exists():
                st.image(str(p_fi), caption="Permutation Importance (Unseen Validation S-boxes)", width="stretch")

        st.success(f"**Keputusan Seleksi Model (Latency-Aware):** {ml_comp['selection_rationale']}")

        st.divider()
        st.subheader("3. Bukti Adil: ML-Guided Swap Search vs Random Swap (15 Unseen Seeds, Budget = 4.000 Evaluasi Eksak)")
        df_sh = pd.DataFrame(search_hist["summary"])
        st.dataframe(df_sh, width="stretch", hide_index=True)

        st_tests = search_hist["statistical_tests"]
        st.info(
            f"**Uji Signifikansi Statistik (15 Unseen Seeds, 15/15 Clean Sweep oleh ML!):** "
            f"Mann-Whitney U (Cost lebih rendah): **U = {st_tests['cost_mannwhitney_u']:.1f}, p = {st_tests['cost_mannwhitney_p']:.2e}** | "
            f"Wilcoxon Signed-Rank: **p = {st_tests['cost_wilcoxon_p']:.2e}** | "
            f"Parity Numba-MLP vs scikit-learn: `max_abs_diff = {search_hist['protocol']['numba_sklearn_max_diff']:.2e}`"
        )

        curves = search_hist["curves"]
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            fig_c = go.Figure()
            ex = curves["eval_axis"]
            fig_c.add_trace(go.Scatter(x=ex, y=curves["random_cost_mean"], name="Random Swap HC (Mean)", line=dict(color="#8d99ae", width=2)))
            fig_c.add_trace(go.Scatter(x=ex, y=curves["ml_cost_mean"], name=f"ML-Guided Swap ({ml_comp['final_test_evaluation']['winner_model']})", line=dict(color="#2a9d8f", width=3)))
            fig_c.update_yaxes(type="log")
            fig_c.update_layout(title="Konvergensi Joint WHS+DDT Cost (Log Scale, ↓ Lebih Baik)", xaxis_title="Evaluasi Eksak", yaxis_title="Best Joint Cost")
            st.plotly_chart(fig_c, width="stretch")

        with col_s2:
            fig_nl = go.Figure()
            fig_nl.add_trace(go.Scatter(x=ex, y=curves["random_nl_mean"], name="Random Swap HC (Mean NL)", line=dict(color="#8d99ae", width=2)))
            fig_nl.add_trace(go.Scatter(x=ex, y=curves["ml_nl_mean"], name=f"ML-Guided Swap ({ml_comp['final_test_evaluation']['winner_model']})", line=dict(color="#2b5c8f", width=3)))
            fig_nl.add_hline(y=104, line_dash="dot", line_color="green", annotation_text="NL = 104")
            fig_nl.update_layout(title="Konvergensi Mean Best NL (15 Unseen Seeds, ↑ Lebih Baik)", xaxis_title="Evaluasi Eksak", yaxis_title="Mean Best NL")
            st.plotly_chart(fig_nl, width="stretch")

        st.divider()
        st.subheader("4. Keputusan Adaptif #2 (Mid-Research Pivot #2): Post-Affine Polish + Exact C")
        col_pp1, col_pp2 = st.columns([1.2, 1.0])
        with col_pp1:
            p_pp = ARTIFACTS_DIR / "post_polish_comparison.png"
            if p_pp.exists():
                st.image(str(p_pp), caption="Dampak Post-Affine GL(8,2) + Exact C Polish pada SAC & BIC-SAC", width="stretch")
        with col_pp2:
            st.markdown(
                f"""
                **Mengapa Pivot #2 dilakukan?**
                - Setelah *Deep Multi-Start ML-Guided Search* (`4,32 juta` kandidat *swap* tersaring ML), S-box inti non-aljabar $f^*(x)$ mencapai **`NL = {pure['metrics']['nl']}`, `BIC-NL = {pure['metrics']['bic_nl_min']}`, `DU = {pure['metrics']['du']}`, `Deg = {pure['metrics']['algebraic_degree_min']}`**.
                - Namun `SAC loss_score` versi murni (tanpa $K$) masih `{pure['metrics']['loss_score']:.5f}` (`SAC_max_dev = {pure['metrics']['sac_max_dev']:.5f}`).
                - Dengan menerapkan transformasi afin luar $S(x) = K \\cdot f^*(x) \\oplus C$ ($K \\in GL(8,2)$ hasil *local row-op search* + optimasi eksak 256 nilai $C$):
                  - **`NL={prop['metrics']['nl']}`, `DU={prop['metrics']['du']}`, `Deg={prop['metrics']['algebraic_degree_min']}` 100% TERJAGA.**
                  - **`SAC loss_score` anjlok `-52,8%`**: `{pure['metrics']['loss_score']:.5f}` $\\to$ **`{prop['metrics']['loss_score']:.5f}`** (lebih baik dari AES Standar `{aes_ref['metrics']['loss_score']:.5f}`!).
                  - **`SAC = {prop['metrics']['sac_mean']:.5f}`**, **`BIC-SAC = {prop['metrics']['bic_sac_mean']:.5f}`**, **`FP = 0`**, **`OFP = 0`**, dan **siklus tunggal `[256]`**!
                """
            )

        with st.expander("🚀 Demo Live Race: Random Swap vs ML-Guided Swap (MLPReg) pada Seed Pilihanmu"):
            c_demo1, c_demo2 = st.columns(2)
            demo_seed = c_demo1.number_input("Seed Permutasi Awal:", min_value=1, max_value=99999, value=777)
            demo_budget = c_demo2.slider("Budget Evaluasi Eksak WHS+DDT:", min_value=500, max_value=4000, value=1500, step=500)
            if st.button("Jalankan Balapan Live (Random vs ML-Guided)"):
                bundle = load_selector_bundle()
                w = bundle["mlp_weights"]
                sb0 = np.random.default_rng(int(demo_seed)).permutation(256).astype(np.uint8)
                lut_w = make_whs_lut()
                lut_d = make_ddt_lut(w_du=120.0)
                _, rc, rnl, rdu, racc = run_random_swap_baseline_numba(
                    sb0, int(demo_budget), lut_w, lut_d, int(demo_seed) + 100, S_OUT, S_IN, B_IDX, A_IDX, 100
                )
                _, mc, mnl, mdu, macc, _, _ = run_ml_mlp_guided_search_numba(
                    sb0, int(demo_budget), 24, lut_w, lut_d,
                    w["mean"], w["scale"], w["W1"], w["b1"], w["W2"], w["b2"], w["W3"], w["b3"],
                    int(demo_seed) + 200, S_OUT, S_IN, B_IDX, A_IDX, POPCOUNT_U8, 100, 0.0,
                )
                r1, r2 = st.columns(2)
                r1.metric("Random Swap — NL / DU / Cost", f"NL={int(rnl[-1])}, DU={int(rdu[-1])}", f"Cost: {rc[-1]:,.0f} (acc={racc})")
                r2.metric("ML-Guided (MLPReg) — NL / DU / Cost", f"NL={int(mnl[-1])}, DU={int(mdu[-1])}", f"Cost: {mc[-1]:,.0f} (acc={macc})")
                axis_d = [i * 100 for i in range(len(rc))]
                fig_live = go.Figure()
                fig_live.add_trace(go.Scatter(x=axis_d, y=rc, name="Random Swap", line=dict(color="#8d99ae", width=2)))
                fig_live.add_trace(go.Scatter(x=axis_d, y=mc, name="ML-Guided Swap", line=dict(color="#2a9d8f", width=3)))
                fig_live.update_yaxes(type="log")
                fig_live.update_layout(title=f"Hasil Live Race (Seed {demo_seed}, {demo_budget} Evaluasi Eksak)", xaxis_title="Evaluasi Eksak", yaxis_title="Best Joint Cost (Log)")
                st.plotly_chart(fig_live, width="stretch")

    # ==========================================================================
    # TAB 3 — AUDIT & KOMPARASI LINTAS PERCOBAAN (6 S-BOX)
    # ==========================================================================
    with tab3:
        st.subheader("1. Tabel Audit Kriptografi Lengkap — Komparasi Lintas Percobaan (Aljabar vs Non-Aljabar)")
        order_keys = [
            k for k in [
                "aes_standard",
                "sbox44",
                "percobaan1_ml_algebraic",
                "baseline_chaos",
                "proposed_non_alg_pure",
                "proposed_non_alg_polished",
            ]
            if k in final_sboxes
        ]
        comp_rows = []
        for k in order_keys:
            e = final_sboxes[k]
            m = e["metrics"]
            comp_rows.append(
                {
                    "S-box": e["name"],
                    "Pakai Poly GF(2^8)?": "Ya" if e["uses_deg8_poly"] else "TIDAK (0%)",
                    "Bij/Bal": "Ya/Ya" if (m["is_bijective"] and m["is_balanced"]) else "GAGAL",
                    "NL": m["nl"],
                    "BIC-NL": m["bic_nl_min"],
                    "LAP": round(m["lap"], 5),
                    "DAP (DU)": f"{m['dap']:.5f} ({m['du']})",
                    "SAC Mean": round(m["sac_mean"], 5),
                    "SAC Std": round(m["sac_std"], 5),
                    "SAC Max Dev": round(m["sac_max_dev"], 5),
                    "BIC-SAC": round(m["bic_sac_mean"], 5),
                    "FP / OFP": f"{m['fixed_points']} / {m['opposite_fixed_points']}",
                    "Deg": m["algebraic_degree_min"],
                    "Min Cycle": m["min_cycle"],
                    "SAC loss_score": round(m["loss_score"], 5),
                }
            )
        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

        st.info(
            "**Analisis Trade-off Ilmiah (Percobaan 1 vs Percobaan 2):**\n"
            "- **Percobaan 1 (Aljabar $GF(2^8)$ + ML)** tetap unggul pada batas teoretis `NL = 112` & `DU = 4` karena sifat invers aljabar $GF(2^8)$.\n"
            "- **Percobaan 2B (Non-Aljabar ML + Post-Affine Polish)** **100% bebas dari polinomial $GF(2^8)$ dan memutus kelas *affine-equivalent* AES**, "
            "melonjak jauh melampaui baseline Chaos (`NL 96 -> 104`, `DU 16 -> 8`, `BIC-NL 96 -> 104`, `Deg 6 -> 7`), mencapai **`FP/OFP = 0/0`**, **siklus tunggal `[256]`**, "
            "dan bahkan **mengalahkan AES Standar & `S-box44` pada seluruh metrik difusi SAC/BIC-SAC** (`SAC = 0,50098`, `BIC-SAC = 0,50021`, `SAC_max_dev = 0,04688`, `loss_score = 0,01860`)!"
        )

        st.divider()
        st.subheader("2. Inspeksi Detail S-box")
        key_map = {final_sboxes[k]["name"]: k for k in reversed(order_keys)}
        chosen_label = st.selectbox("Pilih S-box untuk diinspeksi:", list(key_map.keys()))
        sel = final_sboxes[key_map[chosen_label]]
        sm = sel["metrics"]

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("NL / BIC-NL", f"{sm['nl']} / {sm['bic_nl_min']}", f"LAP = {sm['lap']:.5f}")
        m2.metric("DU / DAP", f"{sm['du']} / {sm['dap']:.5f}", f"Deg = {sm['algebraic_degree_min']}")
        m3.metric("SAC / BIC-SAC", f"{sm['sac_mean']:.5f}", f"BIC-SAC: {sm['bic_sac_mean']:.5f}")
        m4.metric("Fixed / Opp. Fixed", f"{sm['fixed_points']} / {sm['opposite_fixed_points']}", "Aman" if sm["fixed_points"] == 0 and sm["opposite_fixed_points"] == 0 else "GAGAL")
        m5.metric("Min / Max Cycle", f"{sm['min_cycle']} / {sm['max_cycle']}", f"{sm['num_cycles']} siklus")

        col_hm1, col_hm2 = st.columns(2)
        with col_hm1:
            sac_mat = np.array(sm["sac_matrix"])
            fig_sac = px.imshow(
                sac_mat,
                text_auto=".3f",
                color_continuous_scale="RdBu_r",
                color_continuous_midpoint=0.5,
                zmin=0.40,
                zmax=0.60,
                x=[f"Out b{j}" for j in range(8)],
                y=[f"In b{i}" for i in range(8)],
                title=f"Heatmap Matriks SAC 8×8 — {sel['name']} (Ideal = 0.500)",
            )
            st.plotly_chart(fig_sac, width="stretch")

        with col_hm2:
            bic_mat = np.array(sm["bic_sac_matrix"])
            np.fill_diagonal(bic_mat, 0.5)
            fig_bic = px.imshow(
                bic_mat,
                text_auto=".3f",
                color_continuous_scale="RdBu_r",
                color_continuous_midpoint=0.5,
                zmin=0.45,
                zmax=0.55,
                x=[f"b{j}" for j in range(8)],
                y=[f"b{i}" for i in range(8)],
                title=f"Heatmap Matriks BIC-SAC 8×8 — {sel['name']} (Ideal = 0.500)",
            )
            st.plotly_chart(fig_bic, width="stretch")

        col_tbl1, col_tbl2 = st.columns(2)
        with col_tbl1:
            st.markdown("**Tabel S-box (16×16 Hex):**")
            st.dataframe(format_sbox_table(sel["sbox"]), width="stretch")
        with col_tbl2:
            st.markdown("**Tabel Inverse S-box (16×16 Hex):**")
            st.dataframe(format_sbox_table(sel["inv_sbox"]), width="stretch")

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            label="⬇️ Download Spesifikasi S-box (JSON)",
            data=json.dumps(sel, indent=2),
            file_name=f"{sel['key']}.json",
            mime="application/json",
        )
        csv_data = pd.DataFrame({"x": list(range(256)), "sbox": sel["sbox"], "inv_sbox": sel["inv_sbox"]}).to_csv(index=False)
        dl2.download_button(
            label="⬇️ Download Tabel S-box & Inv S-box (CSV)",
            data=csv_data,
            file_name=f"{sel['key']}_table.csv",
            mime="text/csv",
        )

    # ==========================================================================
    # TAB 4 — DEMO ENKRIPSI TEKS (AES-128 CBC)
    # ==========================================================================
    with tab4:
        st.subheader("Demo Enkripsi & Dekripsi Teks — AES-128 CBC (PKCS#7 Padding)")
        st.caption("Membandingkan langsung AES S-box Standar (FIPS-197) vs S-box Non-Aljabar ML (Percobaan 2B) pada Kunci & IV identik.")

        c_in1, c_in2 = st.columns([2, 1])
        with c_in1:
            plaintext = st.text_area(
                "Plaintext:",
                value="Uji enkripsi AES-128 CBC menggunakan S-box Non-Aljabar 0% Polinomial GF(2^8) hasil ML-Guided Swap Search!",
                height=90,
            )
        with c_in2:
            key_str = st.text_input("Kunci (Passphrase atau 32 karakter Hex):", value="KriptografiNonAljabar2026")
            if "p2_text_iv_hex" not in st.session_state:
                st.session_state["p2_text_iv_hex"] = "000102030405060708090a0b0c0d0e0f"
            iv_hex = st.text_input("IV (32 karakter Hex / 16 byte):", value=st.session_state["p2_text_iv_hex"])
            if st.button("🎲 Acak IV Baru"):
                st.session_state["p2_text_iv_hex"] = os.urandom(16).hex()
                st.rerun()

        try:
            iv_bytes = bytes.fromhex(iv_hex.strip())
            if len(iv_bytes) != 16:
                raise ValueError("IV harus tepat 16 byte (32 karakter hex).")
            key_bytes = derive_aes128_key(key_str)
            st.caption(f"Derived AES-128 Key (hex): `{key_bytes.hex()}`")

            res_aes = evaluate_text_encryption(plaintext, key_bytes, iv_bytes, aes_ref["sbox"], aes_ref["inv_sbox"])
            res_p2 = evaluate_text_encryption(plaintext, key_bytes, iv_bytes, prop["sbox"], prop["inv_sbox"])

            col_t1, col_t2 = st.columns(2)
            with col_t1:
                st.markdown("#### 🔵 AES Standar (FIPS-197)")
                st.code(res_aes["ciphertext_hex"], language="text")
                st.success(f"Dekripsi (InvSubBytes) cocok 100%: `{res_aes['roundtrip_ok']}` ({res_aes['enc_ms']:.2f} ms / {res_aes['dec_ms']:.2f} ms)")
                st.text_area("Hasil Dekripsi AES:", value=res_aes["decrypted_text"], height=70, disabled=True, key="p2_dec_aes")
                a1, a2 = st.columns(2)
                a1.metric("Plaintext Avalanche (1 bit)", f"{res_aes['plaintext_avalanche']['avalanche_pct']:.2f}%", "Ideal ≈ 50%")
                a2.metric("Key Avalanche (1 bit)", f"{res_aes['key_avalanche']['avalanche_pct']:.2f}%", "Ideal ≈ 50%")

            with col_t2:
                st.markdown("#### 🧬 Percobaan 2B — Non-Aljabar ML (0% Polinomial)")
                st.code(res_p2["ciphertext_hex"], language="text")
                st.success(f"Dekripsi (InvSubBytes) cocok 100%: `{res_p2['roundtrip_ok']}` ({res_p2['enc_ms']:.2f} ms / {res_p2['dec_ms']:.2f} ms)")
                st.text_area("Hasil Dekripsi Non-Aljabar ML:", value=res_p2["decrypted_text"], height=70, disabled=True, key="p2_dec_ml")
                b1, b2 = st.columns(2)
                b1.metric("Plaintext Avalanche (1 bit)", f"{res_p2['plaintext_avalanche']['avalanche_pct']:.2f}%", "Ideal ≈ 50%")
                b2.metric("Key Avalanche (1 bit)", f"{res_p2['key_avalanche']['avalanche_pct']:.2f}%", "Ideal ≈ 50%")

            av_df = pd.DataFrame(
                [
                    {"S-box": "AES Standar", "Skenario": "Plaintext (+1 bit)", "Avalanche (%)": res_aes["plaintext_avalanche"]["avalanche_pct"]},
                    {"S-box": "Percobaan 2B (Non-Aljabar ML)", "Skenario": "Plaintext (+1 bit)", "Avalanche (%)": res_p2["plaintext_avalanche"]["avalanche_pct"]},
                    {"S-box": "AES Standar", "Skenario": "Key (+1 bit)", "Avalanche (%)": res_aes["key_avalanche"]["avalanche_pct"]},
                    {"S-box": "Percobaan 2B (Non-Aljabar ML)", "Skenario": "Key (+1 bit)", "Avalanche (%)": res_p2["key_avalanche"]["avalanche_pct"]},
                ]
            )
            fig_av = px.bar(av_df, x="Skenario", y="Avalanche (%)", color="S-box", barmode="group", title="Perbandingan Avalanche Effect (Target Ideal = 50%)")
            fig_av.add_hline(y=50.0, line_dash="dash", line_color="red")
            fig_av.update_yaxes(range=[0, 100])
            st.plotly_chart(fig_av, width="stretch")
        except Exception as exc:
            st.error(f"Input tidak valid: {exc}")

    # ==========================================================================
    # TAB 5 — DEMO ENKRIPSI GAMBAR (AES-128 CBC)
    # ==========================================================================
    with tab5:
        st.subheader("Demo Enkripsi & Dekripsi Gambar — AES-128 CBC")
        st.caption(
            "Baseline AES Standar vs Percobaan 2B (Non-Aljabar ML) pada Kunci & IV identik, mode CBC, "
            "uji Chi-Square histogram, Entropy, Korelasi Piksel H/V/D, NPCR & UACI (Wu dkk., 2011), serta dekripsi lossless (MSE = 0)."
        )

        col_ic1, col_ic2, col_ic3 = st.columns([1.4, 1.0, 1.0])
        presets = make_preset_test_images(size=128)
        with col_ic1:
            src_mode = st.radio("Sumber Gambar:", ["Preset Bawaan (128×128)", "Upload Gambar Sendiri"], horizontal=True)
            if src_mode == "Preset Bawaan (128×128)":
                preset_name = st.selectbox("Pilih Preset:", list(presets.keys()))
                img_arr = presets[preset_name]
            else:
                uploaded = st.file_uploader("Upload PNG/JPG (otomatis resize max 192×192 agar responsif):", type=["png", "jpg", "jpeg", "bmp"])
                if uploaded is not None:
                    pil_img = Image.open(uploaded)
                    pil_img.thumbnail((192, 192))
                    if pil_img.mode not in ("L", "RGB"):
                        pil_img = pil_img.convert("RGB")
                    img_arr = np.array(pil_img, dtype=np.uint8)
                else:
                    img_arr = presets[list(presets.keys())[0]]
        with col_ic2:
            img_key_str = st.text_input("Kunci Enkripsi Gambar:", value="KriptografiGambar2026")
        with col_ic3:
            if "p2_img_iv_hex" not in st.session_state:
                st.session_state["p2_img_iv_hex"] = "0f0e0d0c0b0a09080706050403020100"
            img_iv_hex = st.text_input("IV Gambar (32 hex):", value=st.session_state["p2_img_iv_hex"])
            if st.button("🎲 Acak IV Gambar"):
                st.session_state["p2_img_iv_hex"] = os.urandom(16).hex()
                st.rerun()

        try:
            img_iv = bytes.fromhex(img_iv_hex.strip())
            if len(img_iv) != 16:
                raise ValueError("IV gambar harus 16 byte (32 karakter hex).")
            img_key = derive_aes128_key(img_key_str)

            ev_aes = evaluate_image_encryption(img_arr, img_key, img_iv, aes_ref["sbox"], aes_ref["inv_sbox"])
            ev_p2 = evaluate_image_encryption(img_arr, img_key, img_iv, prop["sbox"], prop["inv_sbox"])

            v1, v2, v3, v4 = st.columns(4)
            v1.image(img_arr, caption=f"Plainimage ({img_arr.shape})", width="stretch")
            v2.image(ev_aes["cipher_image"], caption="Cipherimage — AES Standar", width="stretch")
            v3.image(ev_p2["cipher_image"], caption="Cipherimage — Non-Aljabar ML (2B)", width="stretch")
            v4.image(ev_p2["decrypted_image"], caption=f"Dekripsi 2B (MSE={ev_p2['mse']:.1f})", width="stretch")

            def _avg_abs_corr(cd: dict) -> float:
                return float(np.mean([abs(cd["horizontal"]), abs(cd["vertical"]), abs(cd["diagonal"])]))

            tbl_img = pd.DataFrame(
                [
                    {
                        "Metrik": "Information Entropy (Ideal = 8.0)",
                        "Plainimage": f"{ev_aes['plain_entropy']:.5f}",
                        "AES Standar (CBC)": f"{ev_aes['cipher_entropy']:.5f}",
                        "Percobaan 2B Non-Aljabar (CBC)": f"{ev_p2['cipher_entropy']:.5f}",
                    },
                    {
                        "Metrik": "Histogram Chi-Square (Pass < 293.25)",
                        "Plainimage": f"{ev_aes['plain_chi2']['chi2']:.1f}",
                        "AES Standar (CBC)": f"{ev_aes['cipher_chi2']['chi2']:.1f} ({'PASS' if ev_aes['cipher_chi2']['passed'] else 'FAIL'})",
                        "Percobaan 2B Non-Aljabar (CBC)": f"{ev_p2['cipher_chi2']['chi2']:.1f} ({'PASS' if ev_p2['cipher_chi2']['passed'] else 'FAIL'})",
                    },
                    {
                        "Metrik": "Korelasi Piksel Rata-rata |r| (Ideal ≈ 0)",
                        "Plainimage": f"{_avg_abs_corr(ev_aes['plain_correlation']):.5f}",
                        "AES Standar (CBC)": f"{_avg_abs_corr(ev_aes['cipher_correlation']):.5f}",
                        "Percobaan 2B Non-Aljabar (CBC)": f"{_avg_abs_corr(ev_p2['cipher_correlation']):.5f}",
                    },
                    {
                        "Metrik": "Plaintext Sens. NPCR (Ideal ≈ 99.61%)",
                        "Plainimage": "-",
                        "AES Standar (CBC)": f"{ev_aes['plaintext_sensitivity']['npcr_pct']:.4f}% ({'PASS' if ev_aes['plaintext_sensitivity']['npcr_pass'] else 'FAIL'})",
                        "Percobaan 2B Non-Aljabar (CBC)": f"{ev_p2['plaintext_sensitivity']['npcr_pct']:.4f}% ({'PASS' if ev_p2['plaintext_sensitivity']['npcr_pass'] else 'FAIL'})",
                    },
                    {
                        "Metrik": "Plaintext Sens. UACI (Ideal ≈ 33.46%)",
                        "Plainimage": "-",
                        "AES Standar (CBC)": f"{ev_aes['plaintext_sensitivity']['uaci_pct']:.4f}% ({'PASS' if ev_aes['plaintext_sensitivity']['uaci_pass'] else 'FAIL'})",
                        "Percobaan 2B Non-Aljabar (CBC)": f"{ev_p2['plaintext_sensitivity']['uaci_pct']:.4f}% ({'PASS' if ev_p2['plaintext_sensitivity']['uaci_pass'] else 'FAIL'})",
                    },
                    {
                        "Metrik": "Key Sens. NPCR (Ideal ≈ 99.61%)",
                        "Plainimage": "-",
                        "AES Standar (CBC)": f"{ev_aes['key_sensitivity']['npcr_pct']:.4f}% ({'PASS' if ev_aes['key_sensitivity']['npcr_pass'] else 'FAIL'})",
                        "Percobaan 2B Non-Aljabar (CBC)": f"{ev_p2['key_sensitivity']['npcr_pct']:.4f}% ({'PASS' if ev_p2['key_sensitivity']['npcr_pass'] else 'FAIL'})",
                    },
                    {
                        "Metrik": "Key Sens. UACI (Ideal ≈ 33.46%)",
                        "Plainimage": "-",
                        "AES Standar (CBC)": f"{ev_aes['key_sensitivity']['uaci_pct']:.4f}% ({'PASS' if ev_aes['key_sensitivity']['uaci_pass'] else 'FAIL'})",
                        "Percobaan 2B Non-Aljabar (CBC)": f"{ev_p2['key_sensitivity']['uaci_pct']:.4f}% ({'PASS' if ev_p2['key_sensitivity']['uaci_pass'] else 'FAIL'})",
                    },
                    {
                        "Metrik": "Dekripsi InvSubBytes (MSE / Lossless)",
                        "Plainimage": "-",
                        "AES Standar (CBC)": f"MSE = {ev_aes['mse']:.1f} ({'PASS' if ev_aes['lossless_ok'] else 'FAIL'})",
                        "Percobaan 2B Non-Aljabar (CBC)": f"MSE = {ev_p2['mse']:.1f} ({'PASS' if ev_p2['lossless_ok'] else 'FAIL'})",
                    },
                    {
                        "Metrik": "Waktu Enkripsi / Dekripsi (ms)",
                        "Plainimage": "-",
                        "AES Standar (CBC)": f"{ev_aes['enc_ms']:.1f} / {ev_aes['dec_ms']:.1f} ms",
                        "Percobaan 2B Non-Aljabar (CBC)": f"{ev_p2['enc_ms']:.1f} / {ev_p2['dec_ms']:.1f} ms",
                    },
                ]
            )
            st.dataframe(tbl_img, width="stretch", hide_index=True)

            # Histogram comparison
            bins = np.arange(256)
            h_plain = np.bincount(img_arr.ravel(), minlength=256)
            h_aes = np.bincount(ev_aes["cipher_image"].ravel(), minlength=256)
            h_p2 = np.bincount(ev_p2["cipher_image"].ravel(), minlength=256)

            ch1, ch2 = st.columns(2)
            with ch1:
                fig_hp = px.bar(x=bins, y=h_plain, title="Histogram Plainimage (Tidak Seragam)", labels={"x": "Intensitas (0..255)", "y": "Frekuensi"})
                st.plotly_chart(fig_hp, width="stretch")
            with ch2:
                fig_hc = go.Figure()
                fig_hc.add_trace(go.Scatter(x=bins, y=h_aes, name="Cipher AES Standar", line=dict(color="#2b5c8f", width=1.6)))
                fig_hc.add_trace(go.Scatter(x=bins, y=h_p2, name="Cipher Non-Aljabar ML (2B)", line=dict(color="#2a9d8f", width=1.6)))
                fig_hc.update_layout(title="Histogram Cipherimage (Seragam / Datar)", xaxis_title="Intensitas (0..255)", yaxis_title="Frekuensi")
                st.plotly_chart(fig_hc, width="stretch")
        except Exception as exc:
            st.error(f"Input gambar/IV tidak valid: {exc}")


if __name__ == "__main__":
    main()
