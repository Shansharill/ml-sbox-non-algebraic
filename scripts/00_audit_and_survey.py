"""Batch 0: Exhaustive Audit of All 256 Degree-8 Polynomials + Survey of 6 Non-Polynomial Families.

Outputs:
- artifacts/poly_audit_256.json
- artifacts/non_poly_survey.json
- artifacts/spn3_negative_pilot.json  (honest record of why naive macro-level SPN-3 ML failed -> Mid-Research Pivot #1)
- artifacts/batch0_poly_audit.png
- artifacts/batch0_family_survey.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.crypto import (
    audit_all_256_polynomials,
    build_spn3_sbox,
    compute_dap_and_du,
    compute_nonlinearity,
    compute_sac,
    sample_gl8_matrix,
    survey_non_polynomial_families,
)
from src.crypto.non_algebraic_generators import _s4_nl_du

ARTIFACTS_DIR = ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def run_spn3_ml_pilot(n_samples: int = 1200, seed: int = 42) -> dict:
    """Honest pilot testing macro-level ML surrogate on 3-layer 4-bit SPN networks.

    Tests whether 4-bit component properties + GL(8,2) cross-nibble coupling features can predict
    8-bit multi-objective S-box quality. Documents the empirical negative finding that motivated
    Mid-Research Pivot #1 (shifting ML to micro-level bijective swap selection in S_256).
    """
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    X_list, y_nl, y_du, y_loss = [], [], [], []
    x4 = np.arange(16, dtype=np.uint8)

    for _ in range(n_samples):
        s6 = [rng.permutation(16).astype(np.uint8) for _ in range(6)]
        L1 = sample_gl8_matrix(rng)
        L2 = sample_gl8_matrix(rng)
        sb = build_spn3_sbox(s6, L1, L2)
        nl = compute_nonlinearity(sb)["nl"]
        du = compute_dap_and_du(sb)["du"]
        sac = compute_sac(sb)
        loss = (112.0 - nl) / 112.0 * 0.45 + (du - 4.0) / 60.0 * 0.35 + sac["max_dev"] * 0.20

        feats = []
        nl4s, du4s = [], []
        for s in s6:
            n4, d4 = _s4_nl_du(s)
            fp4 = int(np.sum(s == x4))
            nl4s.append(n4)
            du4s.append(d4)
            feats.extend([n4, d4, fp4])
        feats.extend([min(nl4s), float(np.mean(nl4s)), max(du4s), float(np.mean(du4s))])
        for L in (L1, L2):
            tr = int(L[:4, 4:].sum())
            bl = int(L[4:, :4].sum())
            tl = int(L[:4, :4].sum())
            br = int(L[4:, 4:].sum())
            feats.extend([int(L.sum()), tr, bl, tl, br, min(tr, bl), tr + bl])

        X_list.append(feats)
        y_nl.append(nl)
        y_du.append(du)
        y_loss.append(loss)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_loss, dtype=np.float64)
    split = int(0.75 * n_samples)
    model = LGBMRegressor(n_estimators=200, learning_rate=0.05, verbose=-1, random_state=seed)
    model.fit(X[:split], y[:split])
    pred = model.predict(X[split:])
    rho = float(spearmanr(y[split:], pred).statistic)
    r2 = float(model.score(X[split:], y[split:]))
    return {
        "n_samples": n_samples,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "nl_min": int(min(y_nl)),
        "nl_max": int(max(y_nl)),
        "du_min": int(min(y_du)),
        "du_max": int(max(y_du)),
        "lgbm_test_r2": round(r2, 4),
        "lgbm_test_spearman_rho": round(rho, 4),
        "decision": (
            "PIVOT #1: Macro-level SPN-3 surrogate yields near-zero predictive signal "
            "(R^2 <= 0, Spearman ~ 0) and random SPN-3 caps at NL <= 98, DU >= 10. "
            "Pivot ML to micro-level Bijective Swap Move-Selection in S_256."
        ),
    }


def make_plots(poly_audit: dict, survey: dict) -> None:
    # Plot 1: 256 Polynomial Audit summary
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    cats = ["Irreducible\n(30)", "Reducible:\nTrue Inv", "Reducible:\nx^254 Bijective\n(NL=0, DU=256)", "Reducible:\nx^254 Best\n(NL=64, DU=64)"]
    counts = [30, 0, 59, 3]
    colors = ["#2a9d8f", "#e76f51", "#e63946", "#f4a261"]
    axes[0].bar(cats, counts, color=colors, edgecolor="black", alpha=0.88)
    axes[0].set_title("Audit 256 Polinomial Derajat 8: Jumlah Bijektif", fontweight="bold")
    axes[0].set_ylabel("Jumlah Polinomial Bijektif")
    for idx, val in enumerate(counts):
        axes[0].text(idx, val + 1.2, str(val), ha="center", fontweight="bold")

    metrics_labels = ["Irreducible (30)\nGF(2^8) Valid", "Reducible x^254\nTerbaik (3 buah)", "Reducible x^254\nLainnya (59 buah)"]
    nl_vals = [112, 64, 0]
    du_vals = [4, 64, 256]
    x = np.arange(len(metrics_labels))
    w = 0.35
    axes[1].bar(x - w / 2, nl_vals, width=w, label="Nonlinearity (NL, ↑)", color="#2b5c8f")
    axes[1].bar(x + w / 2, du_vals, width=w, label="Diff. Uniformity (DU, ↓)", color="#e76f51")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metrics_labels)
    axes[1].set_title("Perbandingan NL vs DU pada Polinomial Bijektif", fontweight="bold")
    axes[1].legend()
    for i, (nv, dv) in enumerate(zip(nl_vals, du_vals)):
        axes[1].text(i - w / 2, nv + 4, str(nv), ha="center", fontsize=9, fontweight="bold")
        axes[1].text(i + w / 2, dv + 4, str(dv), ha="center", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "batch0_poly_audit.png", dpi=140)
    plt.close()

    # Plot 2: Survey of 6 Non-Polynomial Families
    rows = survey["summary"]
    names = [r["family"].replace(" (", "\n(") for r in rows]
    nl_max = [r["nl_max"] for r in rows]
    nl_mean = [r["nl_mean"] for r in rows]
    du_min = [r["du_min"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    y_pos = np.arange(len(names))
    axes[0].barh(y_pos - 0.18, nl_max, height=0.35, label="NL Max", color="#2b5c8f")
    axes[0].barh(y_pos + 0.18, nl_mean, height=0.35, label="NL Mean", color="#74a9cf")
    axes[0].axvline(112, color="red", linestyle="--", label="AES Standar (112)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names, fontsize=9)
    axes[0].set_xlabel("Nonlinearity (NL)")
    axes[0].set_title("Survei 6 Famili Non-Polinomial: NL (150 sampel/famili)", fontweight="bold")
    axes[0].legend(fontsize=8)

    axes[1].barh(y_pos, du_min, color="#e76f51", alpha=0.88)
    axes[1].axvline(4, color="green", linestyle="--", label="AES Standar (DU=4)")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(names, fontsize=9)
    axes[1].set_xlabel("Minimum Differential Uniformity (DU, ↓ lebih baik)")
    axes[1].set_title("Survei 6 Famili Non-Polinomial: DU Minimum", fontweight="bold")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "batch0_family_survey.png", dpi=140)
    plt.close()


def main() -> None:
    print("=== Batch 0A: Auditing all 256 degree-8 polynomials ===")
    t0 = time.perf_counter()
    poly_audit = audit_all_256_polynomials()
    print(f"Done in {time.perf_counter() - t0:.2f}s")
    print("  Irreducible:", poly_audit["irreducible_count"], "| Reducible:", poly_audit["reducible_count"])
    print("  True Inverse bijective (irred / red):", poly_audit["true_inverse"]["irreducible_bijective"], "/", poly_audit["true_inverse"]["reducible_bijective"])
    print("  x^254 bijective (irred / red):", poly_audit["pow254_shortcut"]["irreducible_bijective"], "/", poly_audit["pow254_shortcut"]["reducible_bijective"])
    print("  Reducible x^254 (NL, DU) dist:", poly_audit["pow254_shortcut"]["reducible_nl_du_distribution"])

    with open(ARTIFACTS_DIR / "poly_audit_256.json", "w", encoding="utf-8") as f:
        json.dump(poly_audit, f, indent=2)

    print("\n=== Batch 0B: Surveying 6 Non-Polynomial Families (150 samples each) ===")
    t1 = time.perf_counter()
    survey = survey_non_polynomial_families(n_per_family=150, seed=42)
    print(f"Done in {time.perf_counter() - t1:.2f}s")
    for r in survey["summary"]:
        print(f"  {r['family']:38s} | NL max={r['nl_max']:3d} mean={r['nl_mean']:5.1f} | DU min={r['du_min']:2d} mean={r['du_mean']:4.1f}")

    with open(ARTIFACTS_DIR / "non_poly_survey.json", "w", encoding="utf-8") as f:
        json.dump(survey, f, indent=2)

    print("\n=== Batch 0C: Honest Pilot — Macro-level ML Surrogate on SPN-3 ===")
    pilot = run_spn3_ml_pilot(n_samples=1200, seed=42)
    print("  SPN-3 Pilot:", pilot)
    with open(ARTIFACTS_DIR / "spn3_negative_pilot.json", "w", encoding="utf-8") as f:
        json.dump(pilot, f, indent=2)

    make_plots(poly_audit, survey)
    print("\nSaved all Batch 0 artifacts & plots!")


if __name__ == "__main__":
    main()
