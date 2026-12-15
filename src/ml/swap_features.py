"""Feature metadata, dataset generation, and ML-guided swap search utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..crypto.swap_engine import (
    A_IDX,
    B_IDX,
    POPCOUNT_U8,
    S_IN,
    S_OUT,
    apply_swap_numba,
    build_ddt_numba,
    collect_hot_peaks_numba,
    eval_swap_delta_numba,
    extract_swap_features_batch_numba,
    fwht_table_numba,
    make_ddt_lut,
    make_whs_lut,
    table_stats_numba,
    total_cost_numba,
)

FEATURE_NAMES_ALL: list[str] = [
    "hw_dx",
    "hw_dy",
    "hw_x_sum",
    "hw_y_sum",
    "ddt_pair_val",
    "state_maxW",
    "state_maxD",
    "fp_involved",
    "hot_dc_w",
    "hot_dc_w_per_cell",
    "n_peak_down",
    "n_peak_up",
    "net_peak_relief",
    "n_max_down",
    "n_max_up",
    "net_max_relief",
    "n_sec_promoted",
    "frac_hot_changed",
    "ddt_hit_sum",
    "ddt_hit_max",
    "log_cntW",
    "log_cntD",
]

SET_A_INDICES: list[int] = list(range(8))
SET_B_INDICES: list[int] = list(range(22))

FEATURE_CATALOG: dict[str, dict[str, Any]] = {
    "basic_struct": {
        "name": "Set A — Basic Structural (8 fitur)",
        "n_features": 8,
        "indices": SET_A_INDICES,
        "feature_names": FEATURE_NAMES_ALL[:8],
        "summary": "Bobot Hamming pasangan (x1, x2, y1, y2), nilai DDT sel pasangan, maxW/maxD state, dan keterlibatan fixed point.",
    },
    "spectral_ddt_proxy": {
        "name": "Set B — Spectral + DDT Peak Proxy (22 fitur)",
        "n_features": 22,
        "indices": SET_B_INDICES,
        "feature_names": FEATURE_NAMES_ALL,
        "summary": "Set A + 14 fitur proksi ringan pada <=96 puncak Walsh (O(96), ~170x lebih murah dari WHS penuh) dan skor keterlibatan puncak DDT per entri.",
    },
}


def select_feature_columns(X: np.ndarray, feature_set: str) -> np.ndarray:
    """Slice 22-column raw feature array to requested feature set."""
    idx = FEATURE_CATALOG[feature_set]["indices"]
    return X[:, idx]


def generate_swap_trajectory_dataset(
    n_trajectories: int = 45,
    snapshots_per_traj: int = 4,
    swaps_per_snapshot: int = 180,
    w_du: float = 120.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate a trajectory-diverse dataset of candidate bijective swaps across S-box optimization stages.

    For each independent S-box trajectory (group_id = 0..n_trajectories-1):
    - Snapshot 0: fresh random permutation (NL ~ 92-96, easy/early stage)
    - Snapshot 1: after 250 random swaps (NL ~ 98-100, mid stage)
    - Snapshot 2: after 1,500 random swaps (NL ~ 100-102, hard stage)
    - Snapshot 3: after 8,000 random swaps (NL ~ 102-104, late/very-hard stage)

    At each snapshot, samples `swaps_per_snapshot` candidate pairs (x1, x2), extracts 22 zero-leakage
    lightweight features, and records exact (dc_w, dc_d, dc_total, is_improving).
    Grouping by `traj_id` enforces strict zero-leakage GroupSplit across completely unseen S-boxes!
    """
    rng = np.random.default_rng(seed)
    lut_w = make_whs_lut()
    lut_d = make_ddt_lut(w_du=w_du)

    stage_steps = [0, 250, 1250, 6500][:snapshots_per_traj]
    all_X: list[np.ndarray] = []
    meta_rows: list[dict[str, Any]] = []

    for traj_id in range(n_trajectories):
        sb = rng.permutation(256).astype(np.uint8)
        W = fwht_table_numba(sb, S_OUT)
        D = build_ddt_numba(sb)

        for stage_idx, n_advance in enumerate(stage_steps):
            # Advance S-box via standard random-swap hill climbing to reach realistic optimization stage
            for _ in range(n_advance):
                rx1 = int(rng.integers(0, 256))
                rx2 = int(rng.integers(0, 255))
                if rx2 >= rx1:
                    rx2 += 1
                dc_w, dc_d = eval_swap_delta_numba(sb, W, D, rx1, rx2, lut_w, lut_d, S_OUT, S_IN, B_IDX, A_IDX)
                if dc_w + dc_d <= 0.0:
                    apply_swap_numba(sb, W, D, rx1, rx2, S_OUT, S_IN, B_IDX, A_IDX)

            hot_b, hot_a, n_hot, ddt_hit, maxW, cntW, maxD, cntD = collect_hot_peaks_numba(sb, W, D, max_hot_cells=96)
            cw, cd = total_cost_numba(W, D, lut_w, lut_d)
            cur_cost = max(cw + cd, 1.0)

            cand_x1 = rng.integers(0, 256, size=swaps_per_snapshot, dtype=np.int16)
            cand_x2 = rng.integers(0, 255, size=swaps_per_snapshot, dtype=np.int16)
            cand_x2 = np.where(cand_x2 >= cand_x1, cand_x2 + 1, cand_x2).astype(np.int16)

            X_snap = extract_swap_features_batch_numba(
                sb, W, D, cand_x1, cand_x2, lut_w, hot_b, hot_a, n_hot, ddt_hit,
                maxW, cntW, maxD, cntD, S_OUT, S_IN, POPCOUNT_U8,
            )
            all_X.append(X_snap)

            cur_nl = 128 - maxW // 2
            for j in range(swaps_per_snapshot):
                x1 = int(cand_x1[j])
                x2 = int(cand_x2[j])
                dc_w, dc_d = eval_swap_delta_numba(sb, W, D, x1, x2, lut_w, lut_d, S_OUT, S_IN, B_IDX, A_IDX)
                dc_tot = float(dc_w + dc_d)
                meta_rows.append(
                    {
                        "traj_id": traj_id,
                        "stage": stage_idx,
                        "state_nl": cur_nl,
                        "state_du": int(maxD),
                        "state_cost": cur_cost,
                        "dc_w": float(dc_w),
                        "dc_d": float(dc_d),
                        "dc_total": dc_tot,
                        "rel_dc": float(dc_tot / cur_cost),
                        "is_improving": int(dc_tot < 0.0),
                    }
                )

    X_full = np.vstack(all_X).astype(np.float32)
    df_meta = pd.DataFrame(meta_rows)
    for col_idx, col_name in enumerate(FEATURE_NAMES_ALL):
        df_meta[col_name] = X_full[:, col_idx]
    return df_meta, X_full


def run_ml_guided_swap_search(
    sb_init: np.ndarray,
    model: Any,
    feature_set: str,
    task: str,
    budget_evals: int,
    pool_m: int = 24,
    w_du: float = 120.0,
    seed: int = 42,
    log_every: int = 100,
    refresh_peaks_every: int = 1,
) -> dict[str, Any]:
    """Run ML-Guided Bijective Swap Search with exact budget = `budget_evals` full WHS+DDT evals.

    At each budget step:
    1. Propose `pool_m` random candidate swaps (x1, x2).
    2. Extract lightweight O(K) features (NO exact WHS/DDT evaluation).
    3. Score all `pool_m` candidates with the trained ML model and pick Top-1.
    4. Execute ONE exact WHS+DDT evaluation on that ML-selected swap and accept if dc <= 0.
    """
    rng = np.random.default_rng(seed)
    lut_w = make_whs_lut()
    lut_d = make_ddt_lut(w_du=w_du)

    sb = sb_init.copy().astype(np.uint8)
    W = fwht_table_numba(sb, S_OUT)
    D = build_ddt_numba(sb)
    cw, cd = total_cost_numba(W, D, lut_w, lut_d)
    cur_cost = cw + cd
    hot_b, hot_a, n_hot, ddt_hit, maxW, cntW, maxD, cntD = collect_hot_peaks_numba(sb, W, D, max_hot_cells=96)

    best_sb = sb.copy()
    best_cost = cur_cost
    best_maxW = maxW
    best_maxD = maxD

    n_logs = budget_evals // log_every + 1
    hist_cost = np.empty(n_logs, dtype=np.float64)
    hist_nl = np.empty(n_logs, dtype=np.int16)
    hist_du = np.empty(n_logs, dtype=np.int16)
    hist_cost[0] = best_cost
    hist_nl[0] = 128 - best_maxW // 2
    hist_du[0] = best_maxD
    log_idx = 1
    accepted = 0
    since_refresh = 0
    feat_idx = FEATURE_CATALOG[feature_set]["indices"]

    # Extract fast scoring callable (avoid sklearn overhead inside hot loop if Ridge/LogReg!)
    is_linear_coef = hasattr(model, "coef_") and not hasattr(model, "named_steps")
    is_pipeline_linear = (
        hasattr(model, "named_steps")
        and "scaler" in model.named_steps
        and hasattr(list(model.named_steps.values())[-1], "coef_")
    )
    if is_pipeline_linear:
        scaler = model.named_steps["scaler"]
        est = list(model.named_steps.values())[-1]
        w_vec = (est.coef_.ravel() / scaler.scale_).astype(np.float64)
        sign_mult = 1.0 if task == "classification" else -1.0
        w_vec = w_vec * sign_mult
        def score_fn(Xc: np.ndarray) -> np.ndarray:
            return Xc @ w_vec
    elif is_linear_coef:
        w_vec = model.coef_.ravel().astype(np.float64) * (1.0 if task == "classification" else -1.0)
        def score_fn(Xc: np.ndarray) -> np.ndarray:
            return Xc @ w_vec
    elif task == "classification":
        def score_fn(Xc: np.ndarray) -> np.ndarray:
            return model.predict_proba(Xc)[:, 1]
    else:
        def score_fn(Xc: np.ndarray) -> np.ndarray:
            return -model.predict(Xc)

    for step in range(1, budget_evals + 1):
        cand_x1 = rng.integers(0, 256, size=pool_m, dtype=np.int16)
        cand_x2 = rng.integers(0, 255, size=pool_m, dtype=np.int16)
        cand_x2 = np.where(cand_x2 >= cand_x1, cand_x2 + 1, cand_x2).astype(np.int16)

        X_cand = extract_swap_features_batch_numba(
            sb, W, D, cand_x1, cand_x2, lut_w, hot_b, hot_a, n_hot, ddt_hit,
            maxW, cntW, maxD, cntD, S_OUT, S_IN, POPCOUNT_U8,
        )
        if len(feat_idx) != 22:
            X_cand = X_cand[:, feat_idx]

        scores = score_fn(X_cand)
        pick = int(np.argmax(scores))
        x1 = int(cand_x1[pick])
        x2 = int(cand_x2[pick])

        dc_w, dc_d = eval_swap_delta_numba(sb, W, D, x1, x2, lut_w, lut_d, S_OUT, S_IN, B_IDX, A_IDX)
        dc = dc_w + dc_d
        if dc <= 0.0:
            apply_swap_numba(sb, W, D, x1, x2, S_OUT, S_IN, B_IDX, A_IDX)
            cur_cost += dc
            accepted += 1
            since_refresh += 1
            if since_refresh >= refresh_peaks_every:
                hot_b, hot_a, n_hot, ddt_hit, maxW, cntW, maxD, cntD = collect_hot_peaks_numba(sb, W, D, max_hot_cells=96)
                since_refresh = 0
            if cur_cost < best_cost:
                best_cost = cur_cost
                maxW, _, maxD, _ = table_stats_numba(W, D)
                best_maxW = maxW
                best_maxD = maxD
                best_sb = sb.copy()

        if step % log_every == 0 and log_idx < n_logs:
            hist_cost[log_idx] = best_cost
            hist_nl[log_idx] = 128 - best_maxW // 2
            hist_du[log_idx] = best_maxD
            log_idx += 1

    return {
        "best_sbox": best_sb,
        "best_cost": float(best_cost),
        "best_nl": int(128 - best_maxW // 2),
        "best_du": int(best_maxD),
        "accepted": int(accepted),
        "hist_cost": hist_cost,
        "hist_nl": hist_nl,
        "hist_du": hist_du,
    }
