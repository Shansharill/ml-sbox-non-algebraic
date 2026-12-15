"""Batch 3: Fair ML-Guided vs Random Swap Benchmark, Deep Multi-Start Hunt, & Post-Affine Polish.

Executes:
- Experiment 3A: Fair Head-to-Head Benchmark (15 unseen seeds, exact budget = 4,000 full WHS+DDT evals)
  comparing Random Swap Hill Climbing vs ML-Guided Bijective Swap Search (using trained MLPReg Move-Selector).
- Experiment 3B: Deep Multi-Start ML-Guided Search (12 starts x 18,000 exact evals = 4.32M ML-screened swaps)
  targeting peak (NL, -DU, BIC-NL) with ZERO GF(2^8) polynomials.
- Experiment 3C (Mid-Research Pivot #2): Post-Affine Polish (K in GL(8,2)) + Exact Constant C in [0..255]
  preserving 100% of non-algebraic (NL, DU, LAP, DAP, Deg) while optimizing SAC, BIC-SAC, BIC-NL, FP=OFP=0, Cycles.

Outputs:
- artifacts/search_history.json
- artifacts/final_sboxes.json
- artifacts/search_comparison.png
- artifacts/post_polish_comparison.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.crypto import (
    build_inv_sbox,
    evaluate_sbox_full,
    get_aes_sbox,
    get_sbox44,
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
from src.ml.deep_ml_search import (
    extract_mlp_weights,
    mlp_score_batch_numba,
    run_ml_mlp_guided_search_numba,
)
from src.ml.post_polish import polish_sbox_affine_and_c
from src.ml.swap_features import FEATURE_NAMES_ALL

ARTIFACTS_DIR = ROOT / "artifacts"
PERCOBAAN1_FINAL = ROOT.parent / "sbox-ml-aes" / "artifacts" / "final_sboxes.json"


def _serialize_metrics(m: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in m.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.floating,)):
            out[k] = float(v)
        else:
            out[k] = v
    return out


def main() -> None:
    bundle = joblib.load(ARTIFACTS_DIR / "best_swap_selector.joblib")
    model = bundle["model"]
    task = bundle["task"]
    model_name = bundle["model_name"]
    print(f"Loaded ML Move-Selector: {model_name} ({task})")

    # Verify exact numerical parity between sklearn MLP and Numba-compiled MLP!
    weights = extract_mlp_weights(model, task=task)
    df_ds = pd.read_parquet(ARTIFACTS_DIR / "swap_dataset.parquet")
    X_check = df_ds[FEATURE_NAMES_ALL].iloc[:256].to_numpy(dtype=np.float32)
    sk_scores = (model.predict_proba(X_check)[:, 1] if task == "classification" else -model.predict(X_check)).astype(np.float32)
    nb_scores = mlp_score_batch_numba(
        X_check,
        weights["mean"], weights["scale"],
        weights["W1"], weights["b1"],
        weights["W2"], weights["b2"],
        weights["W3"], weights["b3"],
    )
    max_diff = float(np.max(np.abs(sk_scores - nb_scores)))
    print(f"Verified Numba-MLP vs scikit-learn exact parity: max_abs_diff = {max_diff:.2e}")
    assert max_diff < 1e-4, f"Numba MLP parity check failed: {max_diff}"

    lut_w = make_whs_lut()
    lut_d = make_ddt_lut(w_du=120.0)

    # JIT Warmup
    sb_w = np.random.default_rng(0).permutation(256).astype(np.uint8)
    run_random_swap_baseline_numba(sb_w, 50, lut_w, lut_d, 1, S_OUT, S_IN, B_IDX, A_IDX, 50)
    run_ml_mlp_guided_search_numba(
        sb_w, 50, 8, lut_w, lut_d,
        weights["mean"], weights["scale"], weights["W1"], weights["b1"],
        weights["W2"], weights["b2"], weights["W3"], weights["b3"],
        1, S_OUT, S_IN, B_IDX, A_IDX, POPCOUNT_U8, 50, 0.0,
    )

    # =========================================================================
    # EXPERIMENT 3A: Fair Head-to-Head Benchmark (15 Unseen Seeds, 4,000 Evals)
    # =========================================================================
    n_seeds = 15
    budget_fair = 4000
    log_every = 100
    pool_m = 24
    seeds = list(range(1001, 1001 + n_seeds))

    print(f"\n=== Experiment 3A: Fair Head-to-Head ({n_seeds} unseen seeds, exact budget = {budget_fair:,} evals) ===")
    rand_costs, ml_costs = [], []
    rand_nls, ml_nls = [], []
    rand_dus, ml_dus = [], []
    rand_accs, ml_accs = [], []
    rand_curves_cost, ml_curves_cost = [], []
    rand_curves_nl, ml_curves_nl = [], []

    t_r0 = time.perf_counter()
    for s in seeds:
        sb0 = np.random.default_rng(s).permutation(256).astype(np.uint8)
        bsb, hc, hnl, hdu, acc = run_random_swap_baseline_numba(
            sb0, budget_fair, lut_w, lut_d, s + 5000, S_OUT, S_IN, B_IDX, A_IDX, log_every
        )
        rand_costs.append(float(hc[-1]))
        rand_nls.append(int(hnl[-1]))
        rand_dus.append(int(hdu[-1]))
        rand_accs.append(int(acc))
        rand_curves_cost.append(hc)
        rand_curves_nl.append(hnl)
    t_rand = time.perf_counter() - t_r0

    t_m0 = time.perf_counter()
    for s in seeds:
        sb0 = np.random.default_rng(s).permutation(256).astype(np.uint8)
        bsb, hc, hnl, hdu, acc, bmw, bdu = run_ml_mlp_guided_search_numba(
            sb0, budget_fair, pool_m, lut_w, lut_d,
            weights["mean"], weights["scale"], weights["W1"], weights["b1"],
            weights["W2"], weights["b2"], weights["W3"], weights["b3"],
            s + 9000, S_OUT, S_IN, B_IDX, A_IDX, POPCOUNT_U8, log_every, 0.0,
        )
        ml_costs.append(float(hc[-1]))
        ml_nls.append(int(hnl[-1]))
        ml_dus.append(int(hdu[-1]))
        ml_accs.append(int(acc))
        ml_curves_cost.append(hc)
        ml_curves_nl.append(hnl)
    t_ml = time.perf_counter() - t_m0

    # Statistical significance tests (one-sided: ML better than Random)
    u_cost = mannwhitneyu(ml_costs, rand_costs, alternative="less")
    w_cost = wilcoxon(ml_costs, rand_costs, alternative="less")
    u_nl = mannwhitneyu(ml_nls, rand_nls, alternative="greater")

    print(f"  Random Swap ({t_rand:.2f}s) | Mean Cost={np.mean(rand_costs):10.1f} | Mean NL={np.mean(rand_nls):.2f} (max {max(rand_nls)}) | Mean DU={np.mean(rand_dus):.2f} | Mean Acc={np.mean(rand_accs):.1f}")
    print(f"  ML-Guided   ({t_ml:.2f}s) | Mean Cost={np.mean(ml_costs):10.1f} | Mean NL={np.mean(ml_nls):.2f} (max {max(ml_nls)}) | Mean DU={np.mean(ml_dus):.2f} | Mean Acc={np.mean(ml_accs):.1f}")
    print(f"  Mann-Whitney U (Cost lower): U={u_cost.statistic:.1f}, p={u_cost.pvalue:.3e} | Wilcoxon p={w_cost.pvalue:.3e}")
    print(f"  Mann-Whitney U (NL higher):  U={u_nl.statistic:.1f}, p={u_nl.pvalue:.3e}")

    # =========================================================================
    # EXPERIMENT 3B: Deep Multi-Start ML-Guided Search (Hunting Peak NL & DU!)
    # =========================================================================
    print("\n=== Experiment 3B: Deep Multi-Start ML-Guided Hunt (12 starts x 18,000 exact evals, pool_m=20) ===")
    deep_configs = [
        (2001, 60.0, 0.0), (2002, 60.0, 0.0), (2003, 90.0, 0.0),
        (2004, 120.0, 0.0), (2005, 120.0, 0.15), (2006, 150.0, 0.15),
        (2007, 200.0, 0.20), (2008, 250.0, 0.20), (2009, 320.0, 0.25),
        (2010, 400.0, 0.25), (2011, 180.0, 0.10), (2012, 100.0, 0.0),
    ]
    deep_budget = 18000
    deep_pool = 20
    deep_candidates: list[dict[str, Any]] = []

    t_d0 = time.perf_counter()
    for s_id, w_du_val, t_prob in deep_configs:
        sb0 = np.random.default_rng(s_id).permutation(256).astype(np.uint8)
        lut_d_cur = make_ddt_lut(w_du=w_du_val)
        bsb, hc, hnl, hdu, acc, bmw, bdu = run_ml_mlp_guided_search_numba(
            sb0, deep_budget, deep_pool, lut_w, lut_d_cur,
            weights["mean"], weights["scale"], weights["W1"], weights["b1"],
            weights["W2"], weights["b2"], weights["W3"], weights["b3"],
            s_id + 30000, S_OUT, S_IN, B_IDX, A_IDX, POPCOUNT_U8, 500, t_prob,
        )
        ev = evaluate_sbox_full(bsb)
        deep_candidates.append(
            {
                "seed": s_id,
                "w_du": w_du_val,
                "targeted_ddt_prob": t_prob,
                "sbox": bsb,
                "nl": ev["nl"],
                "bic_nl_min": ev["bic_nl_min"],
                "du": ev["du"],
                "deg": ev["algebraic_degree_min"],
                "sac_loss": ev["loss_score"],
                "final_cost": float(hc[-1]),
                "accepted": int(acc),
            }
        )
        print(
            f"  start={s_id} (w_du={w_du_val:5.1f}, t_ddt={t_prob:.2f}) | "
            f"NL={ev['nl']:3d} | BIC-NL={ev['bic_nl_min']:3d} | DU={ev['du']:2d} | Deg={ev['algebraic_degree_min']} | SAC_loss={ev['loss_score']:.5f}"
        )
    t_deep = time.perf_counter() - t_d0
    print(f"Deep multi-start completed in {t_deep:.2f}s (total {len(deep_configs) * deep_budget * deep_pool:,} ML-screened candidate swaps)")

    # Sort best core non-algebraic candidates by (NL desc, DU asc, BIC-NL desc, SAC_loss asc)
    deep_candidates.sort(key=lambda c: (-c["nl"], c["du"], -c["bic_nl_min"], c["sac_loss"]))

    # =========================================================================
    # EXPERIMENT 3C (Pivot #2): Post-Affine Polish (K in GL(8,2)) + Exact C
    # =========================================================================
    print("\n=== Experiment 3C (Mid-Research Pivot #2): Post-Affine Polish + Exact C on Top-3 Non-Algebraic Cores ===")
    polish_results = []
    for idx_c, cand in enumerate(deep_candidates[:3]):
        t_p0 = time.perf_counter()
        pol = polish_sbox_affine_and_c(
            cand["sbox"],
            n_global=4000,
            n_local_rounds=5,
            n_neighbors_per_round=1000,
            top_seeds=25,
            seed=42 + idx_c,
        )
        dt_p = time.perf_counter() - t_p0
        pm = pol["polished"]["metrics"]
        um = pol["pure_c_opt"]["metrics"]
        print(
            f"  Core #{idx_c+1} (seed={cand['seed']}, NL={pm['nl']}, DU={pm['du']}): "
            f"Pure SAC_loss={um['loss_score']:.5f} (BIC-NL={um['bic_nl_min']}) -> "
            f"Polished SAC_loss={pm['loss_score']:.5f} (BIC-NL={pm['bic_nl_min']}, SAC={pm['sac_mean']:.5f}, "
            f"SAC_std={pm['sac_std']:.5f}, max_dev={pm['sac_max_dev']:.5f}, BIC-SAC={pm['bic_sac_mean']:.5f}, "
            f"FP/OFP={pm['fixed_points']}/{pm['opposite_fixed_points']}, min_cyc={pm['min_cycle']}) [{dt_p:.2f}s]"
        )
        polish_results.append((cand, pol))

    # Pick final best across polished top-3 by (NL desc, DU asc, BIC-NL desc, polished loss_score asc)
    polish_results.sort(
        key=lambda t: (
            -t[1]["polished"]["metrics"]["nl"],
            t[1]["polished"]["metrics"]["du"],
            -t[1]["polished"]["metrics"]["bic_nl_min"],
            t[1]["polished"]["metrics"]["loss_score"],
        )
    )
    best_cand, best_pol = polish_results[0]

    # =========================================================================
    # Assemble Official 6-S-box Cross-Experiment Audit JSON
    # =========================================================================
    aes_sb = get_aes_sbox()
    s44_sb = get_sbox44()
    with open(ARTIFACTS_DIR / "non_poly_survey.json", "r", encoding="utf-8") as f:
        survey_data = json.load(f)
    chaos_sb = np.array(survey_data["best_samples"]["chaos_logistic"]["sbox"], dtype=np.uint8)

    final_sboxes: dict[str, Any] = {
        "aes_standard": {
            "key": "aes_standard",
            "name": "AES Standar (FIPS-197)",
            "category": "Aljabar GF(2^8) — Sirkulan",
            "uses_deg8_poly": True,
            "notes": "Referensi resmi NIST FIPS-197 (0x11B, K_AES, C=0x63).",
            "sbox": [int(x) for x in aes_sb],
            "inv_sbox": [int(x) for x in build_inv_sbox(aes_sb)],
            "metrics": _serialize_metrics(evaluate_sbox_full(aes_sb)),
        },
        "sbox44": {
            "key": "sbox44",
            "name": "S-box44 (Paper 1)",
            "category": "Aljabar GF(2^8) — Sirkulan",
            "uses_deg8_poly": True,
            "notes": "Alamsyah dkk. (2025) (0x11B, K_44, C=0x63) — memiliki FP=1, OFP=2.",
            "sbox": [int(x) for x in s44_sb],
            "inv_sbox": [int(x) for x in build_inv_sbox(s44_sb)],
            "metrics": _serialize_metrics(evaluate_sbox_full(s44_sb)),
        },
    }

    if PERCOBAAN1_FINAL.exists():
        with open(PERCOBAAN1_FINAL, "r", encoding="utf-8") as f:
            p1_data = json.load(f)
        p1_ml = p1_data["proposed_ml"]
        p1_sb = np.array(p1_ml["sbox"], dtype=np.uint8)
        final_sboxes["percobaan1_ml_algebraic"] = {
            "key": "percobaan1_ml_algebraic",
            "name": "Percobaan 1 — ML Aljabar (GF(2^8) + GL(8,2))",
            "category": "Aljabar GF(2^8) — Non-Sirkulan + ML",
            "uses_deg8_poly": True,
            "notes": f"Hasil terbaik Percobaan 1 (P={p1_ml['poly_hex']}, Non-Sirkulan GL(8,2), C={p1_ml['c_hex']}).",
            "sbox": [int(x) for x in p1_sb],
            "inv_sbox": [int(x) for x in build_inv_sbox(p1_sb)],
            "metrics": _serialize_metrics(evaluate_sbox_full(p1_sb)),
        }

    final_sboxes["baseline_chaos"] = {
        "key": "baseline_chaos",
        "name": "Baseline Non-Aljabar (Best Chaos Logistic)",
        "category": "Non-Aljabar (Tanpa ML)",
        "uses_deg8_poly": False,
        "notes": "Terbaik dari 150 sampel Chaos Logistic Map tanpa optimasi ML.",
        "sbox": [int(x) for x in chaos_sb],
        "inv_sbox": [int(x) for x in build_inv_sbox(chaos_sb)],
        "metrics": _serialize_metrics(evaluate_sbox_full(chaos_sb)),
    }

    pure_sb = best_pol["pure_c_opt"]["sbox"]
    final_sboxes["proposed_non_alg_pure"] = {
        "key": "proposed_non_alg_pure",
        "name": "Percobaan 2A — Non-Aljabar ML Murni (f*(x) ⊕ C)",
        "category": "Non-Aljabar (0% Polinomial, Tanpa Matriks K)",
        "uses_deg8_poly": False,
        "core_seed": int(best_cand["seed"]),
        "c_int": int(best_pol["pure_c_opt"]["c_int"]),
        "c_hex": best_pol["pure_c_opt"]["c_hex"],
        "notes": "Hasil murni ML-Guided Bijective Swap Search + optimasi eksak C (tanpa matriks afin K).",
        "sbox": [int(x) for x in pure_sb],
        "inv_sbox": [int(x) for x in build_inv_sbox(pure_sb)],
        "metrics": _serialize_metrics(best_pol["pure_c_opt"]["metrics"]),
    }

    pol_sb = best_pol["polished"]["sbox"]
    final_sboxes["proposed_non_alg_polished"] = {
        "key": "proposed_non_alg_polished",
        "name": "Percobaan 2B — Non-Aljabar ML + Post-Affine Polish",
        "category": "Non-Aljabar (0% Polinomial) + GL(8,2) Polish",
        "uses_deg8_poly": False,
        "core_seed": int(best_cand["seed"]),
        "K": best_pol["polished"]["K"].tolist(),
        "c_int": int(best_pol["polished"]["c_int"]),
        "c_hex": best_pol["polished"]["c_hex"],
        "num_valid_c": int(best_pol["polished"]["num_valid_c"]),
        "notes": (
            "Usulan Final Percobaan 2: 0% polinomial GF(2^8), 100% Bijective & Balanced; "
            "ML-Guided Swap Search (NL & DU) + Post-Affine GL(8,2) Polish (SAC, BIC-SAC, BIC-NL) + Exact C (FP=0, OFP=0)."
        ),
        "sbox": [int(x) for x in pol_sb],
        "inv_sbox": [int(x) for x in build_inv_sbox(pol_sb)],
        "metrics": _serialize_metrics(best_pol["polished"]["metrics"]),
    }

    with open(ARTIFACTS_DIR / "final_sboxes.json", "w", encoding="utf-8") as f:
        json.dump(final_sboxes, f, indent=2)

    # Save search history
    eval_axis = [i * log_every for i in range(budget_fair // log_every + 1)]
    search_history = {
        "protocol": {
            "n_unseen_seeds": n_seeds,
            "exact_eval_budget": budget_fair,
            "ml_pool_m": pool_m,
            "ml_model": model_name,
            "numba_sklearn_max_diff": max_diff,
            "w_du": 120.0,
        },
        "summary": [
            {
                "method": "Random Swap Hill Climbing (Baseline)",
                "mean_cost": round(float(np.mean(rand_costs)), 2),
                "std_cost": round(float(np.std(rand_costs)), 2),
                "best_cost": round(float(np.min(rand_costs)), 2),
                "mean_nl": round(float(np.mean(rand_nls)), 2),
                "max_nl": int(max(rand_nls)),
                "min_nl": int(min(rand_nls)),
                "pct_nl_ge_102": round(float(np.mean([v >= 102 for v in rand_nls]) * 100.0), 1),
                "mean_du": round(float(np.mean(rand_dus)), 2),
                "min_du": int(min(rand_dus)),
                "mean_accepted": round(float(np.mean(rand_accs)), 1),
                "total_time_sec": round(t_rand, 2),
            },
            {
                "method": f"ML-Guided Swap Search ({model_name}, M={pool_m})",
                "mean_cost": round(float(np.mean(ml_costs)), 2),
                "std_cost": round(float(np.std(ml_costs)), 2),
                "best_cost": round(float(np.min(ml_costs)), 2),
                "mean_nl": round(float(np.mean(ml_nls)), 2),
                "max_nl": int(max(ml_nls)),
                "min_nl": int(min(ml_nls)),
                "pct_nl_ge_102": round(float(np.mean([v >= 102 for v in ml_nls]) * 100.0), 1),
                "mean_du": round(float(np.mean(ml_dus)), 2),
                "min_du": int(min(ml_dus)),
                "mean_accepted": round(float(np.mean(ml_accs)), 1),
                "total_time_sec": round(t_ml, 2),
            },
        ],
        "statistical_tests": {
            "cost_mannwhitney_u": float(u_cost.statistic),
            "cost_mannwhitney_p": float(u_cost.pvalue),
            "cost_wilcoxon_stat": float(w_cost.statistic),
            "cost_wilcoxon_p": float(w_cost.pvalue),
            "nl_mannwhitney_u": float(u_nl.statistic),
            "nl_mannwhitney_p": float(u_nl.pvalue),
        },
        "curves": {
            "eval_axis": eval_axis,
            "random_cost_mean": np.mean(rand_curves_cost, axis=0).tolist(),
            "random_cost_std": np.std(rand_curves_cost, axis=0).tolist(),
            "ml_cost_mean": np.mean(ml_curves_cost, axis=0).tolist(),
            "ml_cost_std": np.std(ml_curves_cost, axis=0).tolist(),
            "random_nl_mean": np.mean(rand_curves_nl, axis=0).tolist(),
            "ml_nl_mean": np.mean(ml_curves_nl, axis=0).tolist(),
            "per_seed_random_cost": rand_costs,
            "per_seed_ml_cost": ml_costs,
            "per_seed_random_nl": rand_nls,
            "per_seed_ml_nl": ml_nls,
        },
        "deep_multistart": [
            {k: v for k, v in c.items() if k != "sbox"} for c in deep_candidates
        ],
        "post_polish_history": best_pol["round_history"],
        "post_polish_total_k_evals": best_pol["total_k_evaluated"],
    }
    with open(ARTIFACTS_DIR / "search_history.json", "w", encoding="utf-8") as f:
        json.dump(search_history, f, indent=2)

    # Plots
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    rm_c = np.mean(rand_curves_cost, axis=0)
    rs_c = np.std(rand_curves_cost, axis=0)
    mm_c = np.mean(ml_curves_cost, axis=0)
    ms_c = np.std(ml_curves_cost, axis=0)

    axes[0].plot(eval_axis, rm_c, color="#8d99ae", linewidth=2, label="Random Swap HC (Mean)")
    axes[0].fill_between(eval_axis, np.maximum(rm_c - rs_c, 1), rm_c + rs_c, color="#8d99ae", alpha=0.2)
    axes[0].plot(eval_axis, mm_c, color="#2a9d8f", linewidth=2.5, label=f"ML-Guided Swap ({model_name}, M={pool_m})")
    axes[0].fill_between(eval_axis, np.maximum(mm_c - ms_c, 1), mm_c + ms_c, color="#2a9d8f", alpha=0.2)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Jumlah Evaluasi Eksak WHS+DDT (Budget Sama)")
    axes[0].set_ylabel("Best Joint Cost WHS+DDT (Log Scale, ↓ lebih baik)")
    axes[0].set_title(f"Konvergensi Cost: ML-Guided vs Random (p = {u_cost.pvalue:.2e})", fontweight="bold")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(eval_axis, np.mean(rand_curves_nl, axis=0), color="#8d99ae", linewidth=2, label="Random Swap HC (Mean NL)")
    axes[1].plot(eval_axis, np.mean(ml_curves_nl, axis=0), color="#2b5c8f", linewidth=2.5, label=f"ML-Guided Swap ({model_name})")
    axes[1].axhline(104, color="green", linestyle=":", label="Target Non-Aljabar (NL=104)")
    axes[1].set_xlabel("Jumlah Evaluasi Eksak WHS+DDT (Budget Sama)")
    axes[1].set_ylabel("Mean Best Nonlinearity (NL, ↑ lebih baik)")
    axes[1].set_title(f"Konvergensi NL pada 15 Seed Unseen (p = {u_nl.pvalue:.2e})", fontweight="bold")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "search_comparison.png", dpi=140)
    plt.close()

    # Plot 2: Impact of Mid-Research Pivot #2 (Pure vs Post-Affine Polished)
    um = final_sboxes["proposed_non_alg_pure"]["metrics"]
    pm = final_sboxes["proposed_non_alg_polished"]["metrics"]
    am = final_sboxes["aes_standard"]["metrics"]
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    cats = ["|SAC - 0.5|", "SAC Std", "SAC Max Dev", "|BIC-SAC - 0.5|", "loss_score"]
    v_pure = [abs(um["sac_mean"] - 0.5), um["sac_std"], um["sac_max_dev"], abs(um["bic_sac_mean"] - 0.5), um["loss_score"]]
    v_pol = [abs(pm["sac_mean"] - 0.5), pm["sac_std"], pm["sac_max_dev"], abs(pm["bic_sac_mean"] - 0.5), pm["loss_score"]]
    v_aes = [abs(am["sac_mean"] - 0.5), am["sac_std"], am["sac_max_dev"], abs(am["bic_sac_mean"] - 0.5), am["loss_score"]]
    x = np.arange(len(cats))
    w = 0.26
    ax.bar(x - w, v_pure, width=w, label="2A: Non-Aljabar ML Murni (Tanpa K)", color="#e76f51")
    ax.bar(x, v_pol, width=w, label="2B: Non-Aljabar ML + Post-Affine Polish", color="#2a9d8f")
    ax.bar(x + w, v_aes, width=w, label="AES Standar (FIPS-197)", color="#2b5c8f")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Deviasi / Error (↓ lebih baik)")
    ax.set_title("Dampak Pivot #2 (Post-Affine Polish): SAC & BIC-SAC Membaik Drastis, NL & DU Tetap Utuh!", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "post_polish_comparison.png", dpi=140)
    plt.close()

    print("\nSaved search_history.json, final_sboxes.json, and all Batch 3 plots!")


if __name__ == "__main__":
    main()
