"""Batch 1: Generate Trajectory-Diverse Swap Dataset (Zero-Leakage GroupSplit) & EDA.

Generates 36,000 candidate bijective swaps across 50 independent S-box optimization trajectories
(4 stages each: random NL~92, mid NL~98, hard NL~100, late NL~102-104) with 22 lightweight
zero-leakage features and exact multi-objective WHS+DDT cost deltas.

Outputs:
- artifacts/swap_dataset.parquet
- artifacts/eda_summary.json
- artifacts/eda_stage_progression.png
- artifacts/eda_feature_signal.png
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
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ml.swap_features import FEATURE_NAMES_ALL, generate_swap_trajectory_dataset

ARTIFACTS_DIR = ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    print("=== Batch 1: Generating 36,000-swap trajectory dataset (50 trajectories x 4 stages x 180 swaps) ===")
    t0 = time.perf_counter()
    df, _ = generate_swap_trajectory_dataset(
        n_trajectories=50,
        snapshots_per_traj=4,
        swaps_per_snapshot=180,
        w_du=120.0,
        seed=42,
    )
    elapsed = time.perf_counter() - t0
    print(f"Generated {len(df):,} samples in {elapsed:.2f}s")

    # Strict GroupSplit by traj_id (0..34 Train=70%, 35..41 Val=14%, 42..49 Test=16%)
    df["split"] = np.where(df["traj_id"] < 35, "train", np.where(df["traj_id"] < 42, "val", "test"))

    # Save parquet
    df.to_parquet(ARTIFACTS_DIR / "swap_dataset.parquet", index=False)

    # EDA statistics by stage
    stage_labels = {
        0: "Stage 0 (Init Random, 0 steps)",
        1: "Stage 1 (Early, 250 steps)",
        2: "Stage 2 (Mid, 1.5k steps)",
        3: "Stage 3 (Late/Hard, 8k steps)",
    }
    stage_stats = []
    for st in sorted(df["stage"].unique()):
        sub = df[df["stage"] == st]
        stage_stats.append(
            {
                "stage": int(st),
                "label": stage_labels[int(st)],
                "n_samples": int(len(sub)),
                "mean_nl": round(float(sub["state_nl"].mean()), 2),
                "max_nl": int(sub["state_nl"].max()),
                "mean_du": round(float(sub["state_du"].mean()), 2),
                "min_du": int(sub["state_du"].min()),
                "improving_rate_pct": round(float(sub["is_improving"].mean() * 100.0), 2),
                "mean_dc_total": round(float(sub["dc_total"].mean()), 2),
            }
        )

    # Univariate Spearman correlation on Train set ONLY (strict anti-leakage)
    df_tr = df[df["split"] == "train"]
    corrs = []
    for col in FEATURE_NAMES_ALL:
        r_val = float(spearmanr(df_tr[col], df_tr["rel_dc"]).statistic)
        if np.isnan(r_val):
            r_val = 0.0
        corrs.append({"feature": col, "spearman_with_rel_dc": round(r_val, 4), "abs_spearman": round(abs(r_val), 4)})
    corrs.sort(key=lambda d: -d["abs_spearman"])

    eda_summary = {
        "dataset": {
            "n_samples": int(len(df)),
            "n_trajectories": 50,
            "snapshots_per_traj": 4,
            "swaps_per_snapshot": 180,
            "n_features_total": len(FEATURE_NAMES_ALL),
            "missing_values": int(df.isna().sum().sum()),
            "elapsed_sec": round(elapsed, 2),
            "overall_improving_rate_pct": round(float(df["is_improving"].mean() * 100.0), 2),
        },
        "splits": {
            s: {
                "n_samples": int((df["split"] == s).sum()),
                "n_trajectories": int(df[df["split"] == s]["traj_id"].nunique()),
                "improving_rate_pct": round(float(df[df["split"] == s]["is_improving"].mean() * 100.0), 2),
            }
            for s in ["train", "val", "test"]
        },
        "stage_stats": stage_stats,
        "top_feature_correlations": corrs,
    }
    with open(ARTIFACTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    print("\nStage breakdown:")
    for st in stage_stats:
        print(f"  {st['label']:32s} | NL mean={st['mean_nl']:5.1f} (max {st['max_nl']}) | DU mean={st['mean_du']:4.1f} (min {st['min_du']}) | Improving rate={st['improving_rate_pct']:5.2f}%")
    print("\nTop 8 features correlated with rel_dc (Train only):")
    for c in corrs[:8]:
        print(f"  {c['feature']:20s}: rho = {c['spearman_with_rel_dc']:+.4f}")

    # Plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(stage_stats))
    axes[0].bar(x, [s["improving_rate_pct"] for s in stage_stats], color=["#2a9d8f", "#2b5c8f", "#f4a261", "#e76f51"], edgecolor="black")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"Stage {s['stage']}\n(NL≈{s['mean_nl']:.0f})" for s in stage_stats])
    axes[0].set_ylabel("% Kandidat Swap yang Memperbaiki (dc < 0)")
    axes[0].set_title("Mengapa Random Swap Boros: Peluang Sukses Anjlok di Tahap Lanjut", fontweight="bold")
    for i, s in enumerate(stage_stats):
        axes[0].text(i, s["improving_rate_pct"] + 1.2, f"{s['improving_rate_pct']:.1f}%", ha="center", fontweight="bold")

    axes[1].plot(x, [s["mean_nl"] for s in stage_stats], marker="o", linewidth=2.5, color="#2b5c8f", label="Mean NL")
    axes[1].plot(x, [s["max_nl"] for s in stage_stats], marker="s", linestyle="--", color="#2a9d8f", label="Max NL")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"Stage {s['stage']}" for s in stage_stats])
    axes[1].set_ylabel("Nonlinearity (NL)")
    axes[1].set_title("Perkembangan NL Sepanjang Lintasan Pengambilan Sampel", fontweight="bold")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "eda_stage_progression.png", dpi=140)
    plt.close()

    top12 = corrs[:12][::-1]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    vals = [c["spearman_with_rel_dc"] for c in top12]
    colors = ["#2a9d8f" if v < 0 else "#e76f51" for v in vals]
    ax.barh([c["feature"] for c in top12], vals, color=colors, edgecolor="black", alpha=0.88)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Spearman ρ terhadap rel_dc (Train Set; negatif = lebih menurunkan cost)")
    ax.set_title("Top-12 Korelasi Fitur Swap (Zero-Leakage) terhadap Perbaikan Cost WHS+DDT", fontweight="bold")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "eda_feature_signal.png", dpi=140)
    plt.close()
    print("Saved Batch 1 dataset, summary, and EDA plots!")


if __name__ == "__main__":
    main()
