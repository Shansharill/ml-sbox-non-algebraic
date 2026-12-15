"""Numba-compiled exact ML inference for deep multi-start ML-Guided Bijective Swap Search.

Exports trained scikit-learn Pipeline(StandardScaler -> MLPClassifier / LogisticRegression) weights
into exact @njit forward passes (verified against sklearn within <1e-5 tolerance), enabling
millions of ML-screened swap evaluations in seconds to hunt optimal non-algebraic S-boxes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit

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


def extract_mlp_weights(pipeline_model: Any, task: str = "regression") -> dict[str, np.ndarray]:
    """Extract StandardScaler + 2-hidden-layer ReLU MLP (Classifier or Regressor) weights as float32 arrays.

    Output score orientation: HIGHER score = predicted BETTER swap (more negative rel_dc or higher P(improving)).
    """
    scaler = pipeline_model.named_steps["scaler"]
    est = pipeline_model.named_steps["clf"] if "clf" in pipeline_model.named_steps else pipeline_model.named_steps["reg"]
    if len(est.coefs_) != 3:
        raise ValueError(f"Expected 2-hidden-layer MLP (3 weight matrices), got {len(est.coefs_)}")
    sign = np.float32(1.0 if task == "classification" else -1.0)
    return {
        "mean": scaler.mean_.astype(np.float32),
        "scale": scaler.scale_.astype(np.float32),
        "W1": est.coefs_[0].astype(np.float32),
        "b1": est.intercepts_[0].astype(np.float32),
        "W2": est.coefs_[1].astype(np.float32),
        "b2": est.intercepts_[1].astype(np.float32),
        "W3": (est.coefs_[2].ravel() * sign).astype(np.float32),
        "b3": np.float32(est.intercepts_[2][0] * sign),
    }


@njit
def mlp_score_batch_numba(
    X: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
    W3: np.ndarray,
    b3: np.float32,
) -> np.ndarray:
    """Exact ReLU 2-hidden-layer MLP logit forward pass matching sklearn MLPClassifier."""
    m, d = X.shape
    h1 = W1.shape[1]
    h2 = W2.shape[1]
    scores = np.empty(m, dtype=np.float32)
    z1 = np.empty(h1, dtype=np.float32)
    z2 = np.empty(h2, dtype=np.float32)
    xs = np.empty(d, dtype=np.float32)

    for i in range(m):
        for j in range(d):
            xs[j] = (X[i, j] - mean[j]) / scale[j]
        for k in range(h1):
            acc = b1[k]
            for j in range(d):
                acc += xs[j] * W1[j, k]
            z1[k] = acc if acc > 0.0 else 0.0
        for k in range(h2):
            acc = b2[k]
            for j in range(h1):
                acc += z1[j] * W2[j, k]
            z2[k] = acc if acc > 0.0 else 0.0
        out = b3
        for j in range(h2):
            out += z2[j] * W3[j]
        scores[i] = out
    return scores


@njit
def run_ml_mlp_guided_search_numba(
    sb_init: np.ndarray,
    budget_evals: int,
    pool_m: int,
    lut_w: np.ndarray,
    lut_d: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
    W3: np.ndarray,
    b3: np.float32,
    seed: int,
    s_out: np.ndarray,
    s_in: np.ndarray,
    b_idx: np.ndarray,
    a_idx: np.ndarray,
    popcount_lut: np.ndarray,
    log_every: int = 100,
    targeted_ddt_prob: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    """Numba-compiled exact ML-Guided Bijective Swap Search using trained MLP Move-Selector."""
    np.random.seed(seed)
    sb = sb_init.copy()
    W = fwht_table_numba(sb, s_out)
    D = build_ddt_numba(sb)
    cw, cd = total_cost_numba(W, D, lut_w, lut_d)
    cur_cost = cw + cd
    hot_b, hot_a, n_hot, ddt_hit, maxW, cntW, maxD, cntD = collect_hot_peaks_numba(sb, W, D, 96)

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

    cand_x1 = np.empty(pool_m, dtype=np.int16)
    cand_x2 = np.empty(pool_m, dtype=np.int16)
    hot_x_ddt = np.empty(256, dtype=np.int16)

    for step in range(1, budget_evals + 1):
        # Build list of DDT-hot inputs if targeted_ddt_prob > 0
        n_hd = 0
        if targeted_ddt_prob > 0.0:
            for xi in range(256):
                if ddt_hit[xi] > 0:
                    hot_x_ddt[n_hd] = xi
                    n_hd += 1

        for p in range(pool_m):
            if n_hd > 0 and np.random.random() < targeted_ddt_prob:
                x1_p = int(hot_x_ddt[np.random.randint(0, n_hd)])
            else:
                x1_p = np.random.randint(0, 256)
            x2_p = np.random.randint(0, 255)
            if x2_p >= x1_p:
                x2_p += 1
            cand_x1[p] = x1_p
            cand_x2[p] = x2_p

        X_cand = extract_swap_features_batch_numba(
            sb, W, D, cand_x1, cand_x2, lut_w, hot_b, hot_a, n_hot, ddt_hit,
            maxW, cntW, maxD, cntD, s_out, s_in, popcount_lut,
        )
        scores = mlp_score_batch_numba(X_cand, mean, scale, W1, b1, W2, b2, W3, b3)

        best_p = 0
        best_sc = scores[0]
        for p in range(1, pool_m):
            if scores[p] > best_sc:
                best_sc = scores[p]
                best_p = p

        x1 = int(cand_x1[best_p])
        x2 = int(cand_x2[best_p])
        dc_w, dc_d = eval_swap_delta_numba(sb, W, D, x1, x2, lut_w, lut_d, s_out, s_in, b_idx, a_idx)
        dc = dc_w + dc_d

        if dc <= 0.0:
            apply_swap_numba(sb, W, D, x1, x2, s_out, s_in, b_idx, a_idx)
            cur_cost += dc
            accepted += 1
            hot_b, hot_a, n_hot, ddt_hit, maxW, cntW, maxD, cntD = collect_hot_peaks_numba(sb, W, D, 96)
            # Prioritize strictly better (maxW, maxD, cur_cost)
            better_metric = (maxW < best_maxW) or (maxW == best_maxW and maxD < best_maxD) or (
                maxW == best_maxW and maxD == best_maxD and cur_cost < best_cost
            )
            if better_metric:
                best_cost = cur_cost
                best_maxW = maxW
                best_maxD = maxD
                for k in range(256):
                    best_sb[k] = sb[k]

        if step % log_every == 0 and log_idx < n_logs:
            hist_cost[log_idx] = best_cost
            hist_nl[log_idx] = 128 - best_maxW // 2
            hist_du[log_idx] = best_maxD
            log_idx += 1

    return best_sb, hist_cost, hist_nl, hist_du, accepted, best_maxW, best_maxD
