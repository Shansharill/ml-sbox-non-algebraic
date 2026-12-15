"""Streamlit dashboard for non-algebraic 8-bit S-box optimization with machine learning."""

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
    page_title="S-box Non-Aljabar Berbasis ML",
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
    test_eval = ml_comp["final_test_evaluation"]

    # Sidebar summary
    with st.sidebar:
        st.title("S-box Non-Aljabar + ML")
        st.caption("Konstruksi 8-bit tanpa polinomial GF(2^8), bijektif dan seimbang.")
        st.divider()
        st.metric(
            "NL / BIC-NL",
            f"{prop['metrics']['nl']} / {prop['metrics']['bic_nl_min']}",
            delta=f"+{prop['metrics']['nl'] - 96} dibanding Chaos terbaik (96)",
        )
        st.metric(
            "DU (DAP)",
            f"{prop['metrics']['du']} ({prop['metrics']['dap']:.5f})",
            delta="Chaos: 10–34",
        )
        st.metric(
            "SAC mean",
            f"{prop['metrics']['sac_mean']:.5f}",
            delta=f"selisih {abs(prop['metrics']['sac_mean']-0.5):.5f} (AES: 0.00488)",
        )
        st.metric(
            "BIC-SAC mean",
            f"{prop['metrics']['bic_sac_mean']:.5f}",
            delta=f"selisih {abs(prop['metrics']['bic_sac_mean']-0.5):.5f} (AES: 0.00460)",
        )
        st.metric(
            "SAC loss_score",
            f"{prop['metrics']['loss_score']:.5f}",
            delta=f"{prop['metrics']['loss_score'] - aes_ref['metrics']['loss_score']:+.5f} dibanding AES",
            delta_color="inverse",
        )
        st.divider()
        st.markdown(
            f"""
            Ringkasan S-box usulan:
            - Polinomial $GF(2^8)$: tidak digunakan
            - Validitas: `Bijective=True`, `Balanced=True`
            - Model ML: `{test_eval['winner_model']}` (Test $R^2={test_eval['test_r2']:.4f}$, Hard-Lift `{test_eval['hard_lift_at_100']:.1f}×`)
            - Fixed / Opposite Fixed: `{prop['metrics']['fixed_points']} / {prop['metrics']['opposite_fixed_points']}`
            - Siklus permutasi: `{prop['metrics']['cycles']}`
            """
        )

    st.title("Konstruksi S-box 8-bit Non-Aljabar Berbasis Machine Learning")
    st.caption(
        "Audit 256 polinomial derajat 8, pencarian swap bijektif berbantuan ML, penyempurnaan afin, dan pengujian AES-128 CBC."
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Audit Polinomial & Survei",
            "Pipeline ML & Pencarian",
            "Evaluasi S-box",
            "Demo Teks (AES-128 CBC)",
            "Demo Gambar (AES-128 CBC)",
        ]
    )

    # ==========================================================================
    # TAB 1 — AUDIT 256 POLINOMIAL & SURVEI NON-POLINOMIAL
    # ==========================================================================
    with tab1:
        st.subheader("Audit 256 polinomial derajat 8 (0x100–0x1FF)")
        st.markdown(
            "Seluruh 256 polinomial derajat 8 diuji tanpa penyaringan awal pada dua definisi tahap pertama AES: "
            "invers perkalian sejati (Extended Euclidean) dan pemetaan pangkat $x^{254} \\bmod P$."
        )
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Irreducible (GF(2^8))", f"{poly_audit['irreducible_count']} / 256", "NL=112, DU=4")
        p2.metric("Reducible: invers sejati", f"{poly_audit['true_inverse']['reducible_bijective']} / 226", "0% bijektif (pembagi nol)")
        p3.metric("Reducible: x^254 bijektif", f"{poly_audit['pow254_shortcut']['reducible_bijective']} / 226", "59 bernilai NL=0, 3 bernilai NL=64")
        p4.metric(
            "Reducible x^254 terbaik",
            f"NL={poly_audit['pow254_shortcut']['reducible_max_nl']}, DU={poly_audit['pow254_shortcut']['reducible_min_du']}",
            "DU 16× lebih besar dari AES",
        )

        col_p1, col_p2 = st.columns([1.25, 1.0])
        with col_p1:
            img_pa = ARTIFACTS_DIR / "batch0_poly_audit.png"
            if img_pa.exists():
                st.image(str(img_pa), caption="Jumlah polinomial bijektif dan nilai NL/DU pada 256 polinomial derajat 8", width="stretch")
        with col_p2:
            st.markdown("Tiga polinomial *reducible* dengan skor tertinggi pada $x^{254} \\bmod P$:")
            st.dataframe(pd.DataFrame(poly_audit["pow254_shortcut"]["best_reducible_examples"]), width="stretch", hide_index=True)
            st.warning(
                "Melepas syarat irreducible pada rumus invers AES tidak menghasilkan S-box yang memadai. "
                "Pada invers sejati, tidak ada satu pun dari 226 polinomial reducible yang bijektif. "
                "Pada pemetaan x^254 mod P, tiga hasil terbaik tetap berhenti di NL=64 dan DU=64. "
                "Karena itu, konstruksi non-polinomial mengganti tahap invers sepenuhnya."
            )

        with st.expander("Tabel lengkap 256 polinomial"):
            poly_filter = st.radio(
                "Filter:",
                ["Semua (256)", "Irreducible (30)", "Reducible Bijektif x^254 (62)", "Reducible Gagal (164)"],
                horizontal=True,
            )
            df_poly = pd.DataFrame(poly_audit["records"])
            if poly_filter == "Irreducible (30)":
                df_poly = df_poly[df_poly["is_irreducible"]]
            elif poly_filter == "Reducible Bijektif x^254 (62)":
                df_poly = df_poly[(~df_poly["is_irreducible"]) & (df_poly["pow254_bijective"])]
            elif poly_filter == "Reducible Gagal (164)":
                df_poly = df_poly[(~df_poly["is_irreducible"]) & (~df_poly["pow254_bijective"])]
            st.dataframe(df_poly, width="stretch", hide_index=True)

        st.divider()
        st.subheader("Survei 6 famili pembangkit non-polinomial (150 sampel per famili)")
        df_surv = pd.DataFrame(survey["summary"])
        st.dataframe(
            df_surv[["family", "pct_bijective", "nl_max", "nl_mean", "bic_nl_max", "du_min", "du_mean", "sac_loss_mean", "deg_max"]],
            width="stretch",
            hide_index=True,
        )
        img_surv = ARTIFACTS_DIR / "batch0_family_survey.png"
        if img_surv.exists():
            st.image(str(img_surv), caption="Sebaran NL dan DU minimum pada enam famili non-polinomial", width="stretch")

        st.info(
            f"Keenam famili non-polinomial acak berhenti di NL ≤ 96 dan DU ≥ 10. "
            f"Uji awal model surrogate ML pada {spn3_pilot['n_samples']} jaringan SPN-3 berbasis fitur komponen 4-bit "
            f"juga tidak menangkap pola yang berguna (Test R² = {spn3_pilot['lgbm_test_r2']}, Spearman ρ = {spn3_pilot['lgbm_test_spearman_rho']}). "
            f"Berdasarkan hasil ini, peran ML dipindahkan ke pemilihan pasangan swap pada ruang permutasi S_256. "
            f"Setiap pertukaran dua elemen selalu menjaga S-box tetap bijektif dan seimbang tanpa memakai polinomial."
        )

    # ==========================================================================
    # TAB 2 — PIPELINE ML & PENCARIAN SWAP
    # ==========================================================================
    with tab2:
        st.subheader("Dataset lintasan swap (36.000 kandidat dari 50 S-box independen)")
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Total kandidat swap", f"{eda['dataset']['n_samples']:,}", "50 S-box × 4 tahap (GroupSplit)")
        e2.metric("Peluang sukses tahap akhir", f"{eda['stage_stats'][-1]['improving_rate_pct']:.2f}%", "99,78% swap acak ditolak")
        e3.metric("Test Within-State AUC", f"{test_eval['within_state_roc_auc']:.4f}", f"Test R² = {test_eval['test_r2']:.4f}")
        e4.metric("Hard-Stage Lift@100 (Test)", f"{test_eval['hard_lift_at_100']:.2f}×", f"Hard ROC-AUC = {test_eval['hard_roc_auc']:.4f}")

        col_e1, col_e2 = st.columns(2)
        with col_e1:
            p_st = ARTIFACTS_DIR / "eda_stage_progression.png"
            if p_st.exists():
                st.image(str(p_st), caption="Peluang keberhasilan swap acak menurun seiring kemajuan optimasi", width="stretch")
        with col_e2:
            p_fs = ARTIFACTS_DIR / "eda_feature_signal.png"
            if p_fs.exists():
                st.image(str(p_fs), caption="Korelasi fitur proksi O(96) terhadap perubahan cost WHS+DDT", width="stretch")

        st.divider()
        st.subheader("Ablation study dan perbandingan 10 model ML")
        st.caption(
            "Untuk menghindari bias antar-tahap akibat fitur state_maxW, evaluasi memakai Mean Within-State ROC-AUC "
            "dan Mean Within-State Spearman ρ yang hanya membandingkan kandidat swap di dalam S-box yang sama."
        )
        df_abl = pd.DataFrame(ml_comp["ablation_study"])
        fig_abl = px.bar(
            df_abl,
            x="model",
            y="within_state_roc_auc",
            color="feature_set",
            barmode="group",
            title="Ablation study (Within-State ROC-AUC): Set A vs Set B",
            labels={"within_state_roc_auc": "Within-State ROC-AUC", "model": "Model", "feature_set": "Paket fitur"},
        )
        fig_abl.add_hline(y=0.5, line_dash="dash", line_color="red", annotation_text="Acak (0,50)")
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
                st.image(str(p_fi), caption="Permutation importance pada S-box validasi", width="stretch")

        winner_row = next(r for r in ml_comp["benchmark_10_models"] if r["model"] == test_eval["winner_model"])
        st.success(
            f"{test_eval['winner_model']} dipilih sebagai move-selector karena mencatat Within-State ROC-AUC "
            f"{winner_row['within_state_roc_auc']:.4f}, Within-State Spearman {winner_row['within_state_spearman']:.4f}, "
            f"dan Hard-Lift@100 {winner_row['hard_lift_at_100']:.2f}× dengan waktu batch 500×24 sebesar "
            f"{winner_row['batch24_x500_sec']:.3f} detik (lebih dari 200× lebih cepat dibanding RandomForest). "
            f"Bobotnya juga dapat dijalankan langsung di Numba @njit tanpa selisih numerik berarti."
        )

        st.divider()
        st.subheader("Perbandingan ML-Guided Swap vs Random Swap (15 seed uji, budget 4.000 evaluasi)")
        df_sh = pd.DataFrame(search_hist["summary"])
        st.dataframe(df_sh, width="stretch", hide_index=True)

        st_tests = search_hist["statistical_tests"]
        st.info(
            f"Pada 15 seed uji yang tidak pernah dilihat saat pelatihan, ML-Guided Swap menghasilkan cost lebih rendah "
            f"di semua 15 seed (Mann-Whitney U = {st_tests['cost_mannwhitney_u']:.1f}, p = {st_tests['cost_mannwhitney_p']:.2e}; "
            f"Wilcoxon p = {st_tests['cost_wilcoxon_p']:.2e}). Selisih maksimum inferensi Numba-MLP terhadap scikit-learn "
            f"adalah {search_hist['protocol']['numba_sklearn_max_diff']:.2e}."
        )

        curves = search_hist["curves"]
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            fig_c = go.Figure()
            ex = curves["eval_axis"]
            fig_c.add_trace(go.Scatter(x=ex, y=curves["random_cost_mean"], name="Random Swap HC (rata-rata)", line=dict(color="#8d99ae", width=2)))
            fig_c.add_trace(go.Scatter(x=ex, y=curves["ml_cost_mean"], name=f"ML-Guided Swap ({test_eval['winner_model']})", line=dict(color="#2a9d8f", width=3)))
            fig_c.update_yaxes(type="log")
            fig_c.update_layout(title="Konvergensi cost WHS+DDT (skala log, lebih rendah lebih baik)", xaxis_title="Evaluasi eksak", yaxis_title="Best joint cost")
            st.plotly_chart(fig_c, width="stretch")

        with col_s2:
            fig_nl = go.Figure()
            fig_nl.add_trace(go.Scatter(x=ex, y=curves["random_nl_mean"], name="Random Swap HC (rata-rata NL)", line=dict(color="#8d99ae", width=2)))
            fig_nl.add_trace(go.Scatter(x=ex, y=curves["ml_nl_mean"], name=f"ML-Guided Swap ({test_eval['winner_model']})", line=dict(color="#2b5c8f", width=3)))
            fig_nl.add_hline(y=104, line_dash="dot", line_color="green", annotation_text="NL = 104")
            fig_nl.update_layout(title="Rata-rata NL terbaik pada 15 seed uji", xaxis_title="Evaluasi eksak", yaxis_title="Rata-rata NL terbaik")
            st.plotly_chart(fig_nl, width="stretch")

        st.divider()
        st.subheader("Penyempurnaan SAC dan fixed point (Post-Affine Polish)")
        col_pp1, col_pp2 = st.columns([1.2, 1.0])
        with col_pp1:
            p_pp = ARTIFACTS_DIR / "post_polish_comparison.png"
            if p_pp.exists():
                st.image(str(p_pp), caption="Perubahan metrik SAC dan BIC-SAC sebelum dan sesudah Post-Affine Polish", width="stretch")
        with col_pp2:
            st.markdown(
                f"""
                Setelah menyaring 4,32 juta kandidat *swap*, S-box inti non-aljabar $f^*(x)$ mencapai `NL = {pure['metrics']['nl']}`,
                `BIC-NL = {pure['metrics']['bic_nl_min']}`, `DU = {pure['metrics']['du']}`, dan derajat aljabar `{pure['metrics']['algebraic_degree_min']}`.
                Namun `SAC loss_score` pada versi tanpa matriks $K$ masih `{pure['metrics']['loss_score']:.5f}` (`SAC_max_dev = {pure['metrics']['sac_max_dev']:.5f}`).

                Menerapkan transformasi afin luar $S(x) = K \\cdot f^*(x) \\oplus C$ dengan $K \\in GL(8,2)$ dan pencarian eksak 256 konstanta $C$
                mempertahankan `NL = {prop['metrics']['nl']}`, `DU = {prop['metrics']['du']}`, dan `Deg = {prop['metrics']['algebraic_degree_min']}` tanpa berubah,
                sekaligus menurunkan `SAC loss_score` sebesar 52,8% menjadi `{prop['metrics']['loss_score']:.5f}` (AES standar: `{aes_ref['metrics']['loss_score']:.5f}`).
                Hasil akhirnya memiliki `SAC = {prop['metrics']['sac_mean']:.5f}`, `BIC-SAC = {prop['metrics']['bic_sac_mean']:.5f}`, `FP = 0`, `OFP = 0`, dan siklus tunggal `{prop['metrics']['cycles']}`.
                """
            )

        with st.expander("Uji langsung: Random Swap vs ML-Guided Swap (MLPReg)"):
            c_demo1, c_demo2 = st.columns(2)
            demo_seed = c_demo1.number_input("Seed permutasi awal:", min_value=1, max_value=99999, value=777)
            demo_budget = c_demo2.slider("Budget evaluasi eksak WHS+DDT:", min_value=500, max_value=4000, value=1500, step=500)
            if st.button("Jalankan perbandingan"):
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
                r1.metric("Random Swap (NL / DU)", f"NL={int(rnl[-1])}, DU={int(rdu[-1])}", f"Cost: {rc[-1]:,.0f} (diterima: {racc})")
                r2.metric("ML-Guided MLPReg (NL / DU)", f"NL={int(mnl[-1])}, DU={int(mdu[-1])}", f"Cost: {mc[-1]:,.0f} (diterima: {macc})")
                axis_d = [i * 100 for i in range(len(rc))]
                fig_live = go.Figure()
                fig_live.add_trace(go.Scatter(x=axis_d, y=rc, name="Random Swap", line=dict(color="#8d99ae", width=2)))
                fig_live.add_trace(go.Scatter(x=axis_d, y=mc, name="ML-Guided Swap", line=dict(color="#2a9d8f", width=3)))
                fig_live.update_yaxes(type="log")
                fig_live.update_layout(title=f"Hasil uji langsung (seed {demo_seed}, {demo_budget} evaluasi eksak)", xaxis_title="Evaluasi eksak", yaxis_title="Best joint cost (log)")
                st.plotly_chart(fig_live, width="stretch")

    # ==========================================================================
    # TAB 3 — EVALUASI & INSPEKSI S-BOX
    # ==========================================================================
    with tab3:
        st.subheader("Perbandingan metrik kriptografi (5 S-box)")
        order_keys = [
            k for k in [
                "aes_standard",
                "sbox44",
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
                    "Poly GF(2^8)": "Ya" if e["uses_deg8_poly"] else "Tidak",
                    "Bij/Bal": "Ya/Ya" if (m["is_bijective"] and m["is_balanced"]) else "Gagal",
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
            "S-box usulan dibangun tanpa polinomial GF(2^8) maupun tabel invers. Dibandingkan baseline Chaos Logistic, "
            "nilainya naik dari NL 96 ke 104, BIC-NL 96 ke 104, DU 16 ke 8, dan derajat aljabar 6 ke 7, dengan FP/OFP 0/0 "
            "serta satu siklus penuh [256]. Untuk difusi bit, SAC (0,50098), BIC-SAC (0,50021), SAC_max_dev (0,04688), "
            "dan SAC loss_score (0,01860) memiliki deviasi lebih kecil daripada AES standar (loss_score 0,02584). "
            "Selisih NL (104 vs 112) dan DU (8 vs 4) merupakan trade-off yang umum pada konstruksi non-aljabar."
        )

        st.divider()
        st.subheader("Inspeksi detail S-box")
        key_map = {final_sboxes[k]["name"]: k for k in reversed(order_keys)}
        chosen_label = st.selectbox("Pilih S-box:", list(key_map.keys()))
        sel = final_sboxes[key_map[chosen_label]]
        sm = sel["metrics"]

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("NL / BIC-NL", f"{sm['nl']} / {sm['bic_nl_min']}", f"LAP = {sm['lap']:.5f}")
        m2.metric("DU / DAP", f"{sm['du']} / {sm['dap']:.5f}", f"Deg = {sm['algebraic_degree_min']}")
        m3.metric("SAC / BIC-SAC", f"{sm['sac_mean']:.5f}", f"BIC-SAC: {sm['bic_sac_mean']:.5f}")
        m4.metric("Fixed / Opp. Fixed", f"{sm['fixed_points']} / {sm['opposite_fixed_points']}", "Aman" if sm["fixed_points"] == 0 and sm["opposite_fixed_points"] == 0 else "Ada titik tetap")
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
                title=f"Matriks SAC 8×8: {sel['name']} (ideal 0,500)",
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
                title=f"Matriks BIC-SAC 8×8: {sel['name']} (ideal 0,500)",
            )
            st.plotly_chart(fig_bic, width="stretch")

        col_tbl1, col_tbl2 = st.columns(2)
        with col_tbl1:
            st.markdown("Tabel S-box (16×16 Hex):")
            st.dataframe(format_sbox_table(sel["sbox"]), width="stretch")
        with col_tbl2:
            st.markdown("Tabel Inverse S-box (16×16 Hex):")
            st.dataframe(format_sbox_table(sel["inv_sbox"]), width="stretch")

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            label="Unduh spesifikasi S-box (JSON)",
            data=json.dumps(sel, indent=2),
            file_name=f"{sel['key']}.json",
            mime="application/json",
        )
        csv_data = pd.DataFrame({"x": list(range(256)), "sbox": sel["sbox"], "inv_sbox": sel["inv_sbox"]}).to_csv(index=False)
        dl2.download_button(
            label="Unduh tabel S-box & invers (CSV)",
            data=csv_data,
            file_name=f"{sel['key']}_table.csv",
            mime="text/csv",
        )

    # ==========================================================================
    # TAB 4 — DEMO ENKRIPSI TEKS (AES-128 CBC)
    # ==========================================================================
    with tab4:
        st.subheader("Enkripsi dan dekripsi teks dengan AES-128 CBC (PKCS#7)")
        st.caption("AES S-box standar (FIPS-197) dibandingkan dengan Proposed ML S-box menggunakan kunci dan IV yang sama.")

        c_in1, c_in2 = st.columns([2, 1])
        with c_in1:
            plaintext = st.text_area(
                "Plaintext:",
                value="Pengujian enkripsi AES-128 mode CBC menggunakan S-box non-aljabar hasil optimasi machine learning.",
                height=90,
            )
        with c_in2:
            key_str = st.text_input("Kunci (passphrase atau 32 karakter hex):", value="KriptografiNonAljabar2026")
            if "p2_text_iv_hex" not in st.session_state:
                st.session_state["p2_text_iv_hex"] = "000102030405060708090a0b0c0d0e0f"
            iv_hex = st.text_input("IV (32 karakter hex / 16 byte):", value=st.session_state["p2_text_iv_hex"])
            if st.button("Acak IV"):
                st.session_state["p2_text_iv_hex"] = os.urandom(16).hex()
                st.rerun()

        try:
            iv_bytes = bytes.fromhex(iv_hex.strip())
            if len(iv_bytes) != 16:
                raise ValueError("IV harus tepat 16 byte (32 karakter hex).")
            key_bytes = derive_aes128_key(key_str)
            st.caption(f"Kunci AES-128 turunan (hex): `{key_bytes.hex()}`")

            res_aes = evaluate_text_encryption(plaintext, key_bytes, iv_bytes, aes_ref["sbox"], aes_ref["inv_sbox"])
            res_p2 = evaluate_text_encryption(plaintext, key_bytes, iv_bytes, prop["sbox"], prop["inv_sbox"])

            col_t1, col_t2 = st.columns(2)
            with col_t1:
                st.markdown("#### AES Standar (FIPS-197)")
                st.code(res_aes["ciphertext_hex"], language="text")
                st.success(f"Dekripsi InvSubBytes cocok: `{res_aes['roundtrip_ok']}` ({res_aes['enc_ms']:.2f} ms / {res_aes['dec_ms']:.2f} ms)")
                st.text_area("Hasil dekripsi AES:", value=res_aes["decrypted_text"], height=70, disabled=True, key="p2_dec_aes")
                a1, a2 = st.columns(2)
                a1.metric("Plaintext avalanche (1 bit)", f"{res_aes['plaintext_avalanche']['avalanche_pct']:.2f}%", "Ideal ≈ 50%")
                a2.metric("Key avalanche (1 bit)", f"{res_aes['key_avalanche']['avalanche_pct']:.2f}%", "Ideal ≈ 50%")

            with col_t2:
                st.markdown("#### Proposed ML (Non-Aljabar)")
                st.code(res_p2["ciphertext_hex"], language="text")
                st.success(f"Dekripsi InvSubBytes cocok: `{res_p2['roundtrip_ok']}` ({res_p2['enc_ms']:.2f} ms / {res_p2['dec_ms']:.2f} ms)")
                st.text_area("Hasil dekripsi Proposed ML:", value=res_p2["decrypted_text"], height=70, disabled=True, key="p2_dec_ml")
                b1, b2 = st.columns(2)
                b1.metric("Plaintext avalanche (1 bit)", f"{res_p2['plaintext_avalanche']['avalanche_pct']:.2f}%", "Ideal ≈ 50%")
                b2.metric("Key avalanche (1 bit)", f"{res_p2['key_avalanche']['avalanche_pct']:.2f}%", "Ideal ≈ 50%")

            av_df = pd.DataFrame(
                [
                    {"S-box": "AES Standar", "Skenario": "Plaintext (+1 bit)", "Avalanche (%)": res_aes["plaintext_avalanche"]["avalanche_pct"]},
                    {"S-box": "Proposed ML (Non-Aljabar)", "Skenario": "Plaintext (+1 bit)", "Avalanche (%)": res_p2["plaintext_avalanche"]["avalanche_pct"]},
                    {"S-box": "AES Standar", "Skenario": "Key (+1 bit)", "Avalanche (%)": res_aes["key_avalanche"]["avalanche_pct"]},
                    {"S-box": "Proposed ML (Non-Aljabar)", "Skenario": "Key (+1 bit)", "Avalanche (%)": res_p2["key_avalanche"]["avalanche_pct"]},
                ]
            )
            fig_av = px.bar(av_df, x="Skenario", y="Avalanche (%)", color="S-box", barmode="group", title="Avalanche effect: perubahan 1 bit plaintext dan kunci (ideal 50%)")
            fig_av.add_hline(y=50.0, line_dash="dash", line_color="red")
            fig_av.update_yaxes(range=[0, 100])
            st.plotly_chart(fig_av, width="stretch")
        except Exception as exc:
            st.error(f"Input tidak valid: {exc}")

    # ==========================================================================
    # TAB 5 — DEMO ENKRIPSI GAMBAR (AES-128 CBC)
    # ==========================================================================
    with tab5:
        st.subheader("Enkripsi dan dekripsi gambar dengan AES-128 CBC")
        st.caption(
            "Pengujian memakai kunci dan IV yang sama pada mode CBC, dilengkapi Chi-Square histogram, entropy, "
            "korelasi piksel (H/V/D), NPCR dan UACI (Wu dkk., 2011), serta verifikasi dekripsi lossless (MSE = 0)."
        )

        col_ic1, col_ic2, col_ic3 = st.columns([1.4, 1.0, 1.0])
        presets = make_preset_test_images(size=128)
        with col_ic1:
            src_mode = st.radio("Sumber gambar:", ["Preset bawaan (128×128)", "Upload gambar sendiri"], horizontal=True)
            if src_mode == "Preset bawaan (128×128)":
                preset_name = st.selectbox("Pilih preset:", list(presets.keys()))
                img_arr = presets[preset_name]
            else:
                uploaded = st.file_uploader("Upload PNG/JPG (otomatis diubah maks. 192×192):", type=["png", "jpg", "jpeg", "bmp"])
                if uploaded is not None:
                    pil_img = Image.open(uploaded)
                    pil_img.thumbnail((192, 192))
                    if pil_img.mode not in ("L", "RGB"):
                        pil_img = pil_img.convert("RGB")
                    img_arr = np.array(pil_img, dtype=np.uint8)
                else:
                    img_arr = presets[list(presets.keys())[0]]
        with col_ic2:
            img_key_str = st.text_input("Kunci enkripsi gambar:", value="KriptografiGambar2026")
        with col_ic3:
            if "p2_img_iv_hex" not in st.session_state:
                st.session_state["p2_img_iv_hex"] = "0f0e0d0c0b0a09080706050403020100"
            img_iv_hex = st.text_input("IV gambar (32 hex):", value=st.session_state["p2_img_iv_hex"])
            if st.button("Acak IV gambar"):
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
            v2.image(ev_aes["cipher_img"], caption="Cipherimage: AES Standar", width="stretch")
            v3.image(ev_p2["cipher_img"], caption="Cipherimage: Proposed ML (Non-Aljabar)", width="stretch")
            v4.image(ev_p2["decrypted_img"], caption=f"Dekripsi Proposed ML (MSE={ev_p2['mse']:.1f})", width="stretch")

            def _avg_abs_corr(cd: dict) -> float:
                return float(np.mean([abs(cd["horizontal"]), abs(cd["vertical"]), abs(cd["diagonal"])]))

            tbl_img = pd.DataFrame(
                [
                    {
                        "Metrik": "Information Entropy (ideal 8,0)",
                        "Plainimage": f"{ev_aes['plain_entropy']:.5f}",
                        "AES Standar (CBC)": f"{ev_aes['cipher_entropy']:.5f}",
                        "Proposed ML Non-Aljabar (CBC)": f"{ev_p2['cipher_entropy']:.5f}",
                    },
                    {
                        "Metrik": "Histogram Chi-Square (lulus < 293,25)",
                        "Plainimage": f"{ev_aes['plain_chi2']['chi2']:.1f}",
                        "AES Standar (CBC)": f"{ev_aes['cipher_chi2']['chi2']:.1f} ({'PASS' if ev_aes['cipher_chi2']['pass_05'] else 'FAIL'})",
                        "Proposed ML Non-Aljabar (CBC)": f"{ev_p2['cipher_chi2']['chi2']:.1f} ({'PASS' if ev_p2['cipher_chi2']['pass_05'] else 'FAIL'})",
                    },
                    {
                        "Metrik": "Rata-rata korelasi piksel |r| (ideal ≈ 0)",
                        "Plainimage": f"{_avg_abs_corr(ev_aes['plain_corr']):.5f}",
                        "AES Standar (CBC)": f"{_avg_abs_corr(ev_aes['cipher_corr']):.5f}",
                        "Proposed ML Non-Aljabar (CBC)": f"{_avg_abs_corr(ev_p2['cipher_corr']):.5f}",
                    },
                    {
                        "Metrik": "Plaintext Sens. NPCR (ideal ≈ 99,61%)",
                        "Plainimage": "-",
                        "AES Standar (CBC)": f"{ev_aes['plaintext_sensitivity']['npcr_pct']:.4f}% ({'PASS' if ev_aes['plaintext_sensitivity']['npcr_pass'] else 'FAIL'})",
                        "Proposed ML Non-Aljabar (CBC)": f"{ev_p2['plaintext_sensitivity']['npcr_pct']:.4f}% ({'PASS' if ev_p2['plaintext_sensitivity']['npcr_pass'] else 'FAIL'})",
                    },
                    {
                        "Metrik": "Plaintext Sens. UACI (ideal ≈ 33,46%)",
                        "Plainimage": "-",
                        "AES Standar (CBC)": f"{ev_aes['plaintext_sensitivity']['uaci_pct']:.4f}% ({'PASS' if ev_aes['plaintext_sensitivity']['uaci_pass'] else 'FAIL'})",
                        "Proposed ML Non-Aljabar (CBC)": f"{ev_p2['plaintext_sensitivity']['uaci_pct']:.4f}% ({'PASS' if ev_p2['plaintext_sensitivity']['uaci_pass'] else 'FAIL'})",
                    },
                    {
                        "Metrik": "Key Sens. NPCR (ideal ≈ 99,61%)",
                        "Plainimage": "-",
                        "AES Standar (CBC)": f"{ev_aes['key_sensitivity']['npcr_pct']:.4f}% ({'PASS' if ev_aes['key_sensitivity']['npcr_pass'] else 'FAIL'})",
                        "Proposed ML Non-Aljabar (CBC)": f"{ev_p2['key_sensitivity']['npcr_pct']:.4f}% ({'PASS' if ev_p2['key_sensitivity']['npcr_pass'] else 'FAIL'})",
                    },
                    {
                        "Metrik": "Key Sens. UACI (ideal ≈ 33,46%)",
                        "Plainimage": "-",
                        "AES Standar (CBC)": f"{ev_aes['key_sensitivity']['uaci_pct']:.4f}% ({'PASS' if ev_aes['key_sensitivity']['uaci_pass'] else 'FAIL'})",
                        "Proposed ML Non-Aljabar (CBC)": f"{ev_p2['key_sensitivity']['uaci_pct']:.4f}% ({'PASS' if ev_p2['key_sensitivity']['uaci_pass'] else 'FAIL'})",
                    },
                    {
                        "Metrik": "Dekripsi InvSubBytes (MSE / Lossless)",
                        "Plainimage": "-",
                        "AES Standar (CBC)": f"MSE = {ev_aes['mse']:.1f} ({'PASS' if ev_aes['lossless_ok'] else 'FAIL'})",
                        "Proposed ML Non-Aljabar (CBC)": f"MSE = {ev_p2['mse']:.1f} ({'PASS' if ev_p2['lossless_ok'] else 'FAIL'})",
                    },
                    {
                        "Metrik": "Waktu enkripsi / dekripsi (ms)",
                        "Plainimage": "-",
                        "AES Standar (CBC)": f"{ev_aes['enc_ms']:.1f} / {ev_aes['dec_ms']:.1f} ms",
                        "Proposed ML Non-Aljabar (CBC)": f"{ev_p2['enc_ms']:.1f} / {ev_p2['dec_ms']:.1f} ms",
                    },
                ]
            )
            st.dataframe(tbl_img, width="stretch", hide_index=True)

            # Histogram comparison
            bins = np.arange(256)
            h_plain = np.bincount(img_arr.ravel(), minlength=256)
            h_aes = np.bincount(ev_aes["cipher_img"].ravel(), minlength=256)
            h_p2 = np.bincount(ev_p2["cipher_img"].ravel(), minlength=256)

            ch1, ch2 = st.columns(2)
            with ch1:
                fig_hp = px.bar(x=bins, y=h_plain, title="Histogram plainimage", labels={"x": "Intensitas (0..255)", "y": "Frekuensi"})
                st.plotly_chart(fig_hp, width="stretch")
            with ch2:
                fig_hc = go.Figure()
                fig_hc.add_trace(go.Scatter(x=bins, y=h_aes, name="Cipher AES Standar", line=dict(color="#2b5c8f", width=1.6)))
                fig_hc.add_trace(go.Scatter(x=bins, y=h_p2, name="Cipher Proposed ML (Non-Aljabar)", line=dict(color="#2a9d8f", width=1.6)))
                fig_hc.update_layout(title="Histogram cipherimage", xaxis_title="Intensitas (0..255)", yaxis_title="Frekuensi")
                st.plotly_chart(fig_hc, width="stretch")
        except Exception as exc:
            st.error(f"Input gambar/IV tidak valid: {exc}")


if __name__ == "__main__":
    main()
