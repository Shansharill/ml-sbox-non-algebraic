"""Numba-accelerated incremental Walsh-Hadamard (WHS) + DDT bijective swap engine.

All operations strictly operate on bijective permutations in S_256 via 2-element swaps:
    swap(S[x1], S[x2])
preserving 100% Bijective and 100% Balanced properties at every step without ever using
GF(2^8) polynomials or finite-field inversion.
"""

from __future__ import annotations

import numpy as np
from numba import njit

# Precomputed sign parity tables and nonzero index lookup tables
_POP = np.array([bin(i).count("1") & 1 for i in range(256)], dtype=np.int8)
S_IN: np.ndarray = np.empty((256, 256), dtype=np.int8)
for _i in range(256):
    for _j in range(256):
        S_IN[_i, _j] = 1 if (_POP[_i & _j] == 0) else -1
S_OUT: np.ndarray = S_IN[1:, :].copy()  # (255, 256)

B_IDX: np.ndarray = np.empty((256, 128), dtype=np.int16)
A_IDX: np.ndarray = np.empty((256, 128), dtype=np.int16)
B_IDX[0] = 0
A_IDX[0] = 0
for _m in range(1, 256):
    B_IDX[_m] = np.flatnonzero(S_OUT[:, _m] == -1)
    A_IDX[_m] = np.flatnonzero(S_IN[:, _m] == -1)

POPCOUNT_U8: np.ndarray = np.array([bin(i).count("1") for i in range(256)], dtype=np.int8)


def make_whs_lut(threshold: float = 24.0, scale_div: float = 2.0) -> np.ndarray:
    """Create exponential WCFS cost lookup table for |W(b,a)| in 0..256."""
    w = np.arange(257, dtype=np.float64)
    return np.where(w >= threshold, 2.0 ** ((w - threshold) / scale_div), 0.0)


def make_ddt_lut(w_du: float = 120.0) -> np.ndarray:
    """Create DDT penalty lookup table pushing DU from >=10 -> 8 -> 6."""
    d = np.arange(257, dtype=np.float64)
    lut = np.zeros(257, dtype=np.float64)
    for v in range(6, 257):
        if v >= 8:
            lut[v] = w_du * (2.0 ** ((v - 6.0) / 1.5))
        elif v == 6:
            lut[v] = 0.05 * w_du
    return lut


@njit
def fwht_table_numba(sb: np.ndarray, s_out: np.ndarray) -> np.ndarray:
    """Compute exact (255, 256) Walsh-Hadamard transform table W[b-1, a]."""
    W = np.empty((255, 256), dtype=np.int16)
    for b in range(255):
        for x in range(256):
            W[b, x] = s_out[b, sb[x]]
        h = 1
        while h < 256:
            for i in range(0, 256, 2 * h):
                for j in range(h):
                    u = W[b, i + j]
                    v = W[b, i + j + h]
                    W[b, i + j] = u + v
                    W[b, i + j + h] = u - v
            h *= 2
    return W


@njit
def build_ddt_numba(sb: np.ndarray) -> np.ndarray:
    """Compute exact (256, 256) Differential Distribution Table D[dx, dy]."""
    D = np.zeros((256, 256), dtype=np.int16)
    for dx in range(1, 256):
        for x in range(256):
            D[dx, sb[x] ^ sb[x ^ dx]] += 1
    return D


@njit
def table_stats_numba(W: np.ndarray, D: np.ndarray) -> tuple[int, int, int, int]:
    """Return (maxW, count_maxW, maxD, count_maxD)."""
    maxW = 0
    for b in range(255):
        for a in range(256):
            av = abs(W[b, a])
            if av > maxW:
                maxW = av
    cntW = 0
    for b in range(255):
        for a in range(256):
            if abs(W[b, a]) == maxW:
                cntW += 1

    maxD = 0
    for dx in range(1, 256):
        for dy in range(256):
            v = D[dx, dy]
            if v > maxD:
                maxD = v
    cntD = 0
    for dx in range(1, 256):
        for dy in range(256):
            if D[dx, dy] == maxD:
                cntD += 1
    return maxW, cntW, maxD, cntD


@njit
def total_cost_numba(W: np.ndarray, D: np.ndarray, lut_w: np.ndarray, lut_d: np.ndarray) -> tuple[float, float]:
    """Compute exact (cost_w, cost_d) from W and D tables."""
    cw = 0.0
    for b in range(255):
        for a in range(256):
            cw += lut_w[abs(W[b, a])]
    cd = 0.0
    for dx in range(1, 256):
        for dy in range(256):
            cd += lut_d[D[dx, dy]]
    return cw, cd


@njit
def eval_swap_delta_numba(
    sb: np.ndarray,
    W: np.ndarray,
    D: np.ndarray,
    x1: int,
    x2: int,
    lut_w: np.ndarray,
    lut_d: np.ndarray,
    s_out: np.ndarray,
    s_in: np.ndarray,
    b_idx: np.ndarray,
    a_idx: np.ndarray,
) -> tuple[float, float]:
    """Compute exact (dc_w, dc_d) for candidate swap (x1, x2) WITHOUT mutating state."""
    y1 = int(sb[x1])
    y2 = int(sb[x2])
    bi = b_idx[y1 ^ y2]
    ai = a_idx[x1 ^ x2]

    dc_w = 0.0
    for ib in range(128):
        b = bi[ib]
        sb_s = 4 * s_out[b, y2]
        for ia in range(128):
            a = ai[ia]
            ov = W[b, a]
            nv = ov + sb_s * s_in[a, x1]
            dc_w += lut_w[abs(nv)] - lut_w[abs(ov)]

    # Temporarily modify D and revert so multi-collisions inside the loop are exact
    dc_d = 0.0
    for x in range(256):
        if x == x1 or x == x2:
            continue
        yx = int(sb[x])
        dx1 = x ^ x1
        o1 = yx ^ y1
        n1 = yx ^ y2
        v = D[dx1, o1]
        dc_d += lut_d[v - 2] - lut_d[v]
        D[dx1, o1] = v - 2
        v = D[dx1, n1]
        dc_d += lut_d[v + 2] - lut_d[v]
        D[dx1, n1] = v + 2

        dx2 = x ^ x2
        o2 = yx ^ y2
        n2 = yx ^ y1
        v = D[dx2, o2]
        dc_d += lut_d[v - 2] - lut_d[v]
        D[dx2, o2] = v - 2
        v = D[dx2, n2]
        dc_d += lut_d[v + 2] - lut_d[v]
        D[dx2, n2] = v + 2

    # Revert D cleanly
    for x in range(256):
        if x == x1 or x == x2:
            continue
        yx = int(sb[x])
        dx1 = x ^ x1
        D[dx1, yx ^ y1] += 2
        D[dx1, yx ^ y2] -= 2
        dx2 = x ^ x2
        D[dx2, yx ^ y2] += 2
        D[dx2, yx ^ y1] -= 2

    return dc_w, dc_d


@njit
def apply_swap_numba(
    sb: np.ndarray,
    W: np.ndarray,
    D: np.ndarray,
    x1: int,
    x2: int,
    s_out: np.ndarray,
    s_in: np.ndarray,
    b_idx: np.ndarray,
    a_idx: np.ndarray,
) -> None:
    """Apply swap (x1, x2) in-place to sb, W, and D."""
    y1 = int(sb[x1])
    y2 = int(sb[x2])
    bi = b_idx[y1 ^ y2]
    ai = a_idx[x1 ^ x2]

    for ib in range(128):
        b = bi[ib]
        sb_s = 4 * s_out[b, y2]
        for ia in range(128):
            a = ai[ia]
            W[b, a] += sb_s * s_in[a, x1]

    for x in range(256):
        if x == x1 or x == x2:
            continue
        yx = int(sb[x])
        dx1 = x ^ x1
        D[dx1, yx ^ y1] -= 2
        D[dx1, yx ^ y2] += 2
        dx2 = x ^ x2
        D[dx2, yx ^ y2] -= 2
        D[dx2, yx ^ y1] += 2

    sb[x1] = y2
    sb[x2] = y1


@njit
def collect_hot_peaks_numba(
    sb: np.ndarray,
    W: np.ndarray,
    D: np.ndarray,
    max_hot_cells: int = 96,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, int, int, int, int]:
    """Collect lightweight peak metadata from current (W, D) tables for O(K) feature extraction.

    Returns:
        hot_b, hot_a, n_hot (up to max_hot_cells entries with |W| >= maxW - 4, prioritizing |W|==maxW),
        ddt_hit (length 256: count of peak DDT entries D[dx,dy] >= maxD involving input x),
        maxW, cntW, maxD, cntD.
    """
    maxW, cntW, maxD, cntD = table_stats_numba(W, D)
    hot_b = np.empty(max_hot_cells, dtype=np.int16)
    hot_a = np.empty(max_hot_cells, dtype=np.int16)
    n_hot = 0

    # First collect all cells with |W| == maxW (highest priority)
    for b in range(255):
        for a in range(256):
            if abs(W[b, a]) == maxW:
                if n_hot < max_hot_cells:
                    hot_b[n_hot] = b
                    hot_a[n_hot] = a
                    n_hot += 1

    # Fill remaining slots up to max_hot_cells with |W| == maxW - 4
    if n_hot < max_hot_cells and maxW >= 8:
        sec_w = maxW - 4
        # Deterministic strided scan so sample spans all output masks
        for b in range(255):
            for a in range(256):
                if abs(W[b, a]) == sec_w:
                    if n_hot < max_hot_cells:
                        hot_b[n_hot] = b
                        hot_a[n_hot] = a
                        n_hot += 1
                    else:
                        break
            if n_hot >= max_hot_cells:
                break

    # DDT peak participation per input x in 0..255
    ddt_hit = np.zeros(256, dtype=np.int16)
    thresh_d = maxD if maxD >= 8 else 6
    for dx in range(1, 256):
        # Quick check if row dx even contains a peak
        has_peak = False
        for dy in range(256):
            if D[dx, dy] >= thresh_d:
                has_peak = True
                break
        if has_peak:
            for x in range(256):
                if D[dx, sb[x] ^ sb[x ^ dx]] >= thresh_d:
                    ddt_hit[x] += 1

    return hot_b, hot_a, n_hot, ddt_hit, maxW, cntW, maxD, cntD


@njit
def extract_swap_features_batch_numba(
    sb: np.ndarray,
    W: np.ndarray,
    D: np.ndarray,
    cand_x1: np.ndarray,
    cand_x2: np.ndarray,
    lut_w: np.ndarray,
    hot_b: np.ndarray,
    hot_a: np.ndarray,
    n_hot: int,
    ddt_hit: np.ndarray,
    maxW: int,
    cntW: int,
    maxD: int,
    cntD: int,
    s_out: np.ndarray,
    s_in: np.ndarray,
    popcount_lut: np.ndarray,
) -> np.ndarray:
    """Extract 22 lightweight zero-leakage features for M candidate swaps in O(M * n_hot).

    Feature groups:
    - Set A (basic_struct, indices 0..7):
      0: hw_dx = popcount(x1 ^ x2)
      1: hw_dy = popcount(y1 ^ y2)
      2: hw_x_sum = popcount(x1) + popcount(x2)
      3: hw_y_sum = popcount(y1) + popcount(y2)
      4: ddt_pair_val = D[x1 ^ x2, y1 ^ y2]
      5: state_maxW = maxW
      6: state_maxD = maxD
      7: fp_involved = int(x1 == y1) + int(x2 == y2) + int(x1 == y2) + int(x2 == y1)
    - Set B (spectral_ddt_proxy, indices 0..21 — adds 14 domain features):
      8:  hot_dc_w (WHS cost change ONLY on the <=96 sampled peak cells)
      9:  hot_dc_w_per_cell = hot_dc_w / max(n_hot, 1)
      10: n_peak_down (count of hot cells whose |W| decreases by 4)
      11: n_peak_up (count of hot cells whose |W| increases by 4)
      12: net_peak_relief = n_peak_down - n_peak_up
      13: n_max_down (count of |W|==maxW cells reduced to maxW-4)
      14: n_max_up (count of |W|==maxW cells increased to maxW+4)
      15: net_max_relief = n_max_down - n_max_up
      16: n_sec_promoted (count of |W|==maxW-4 cells promoted to maxW)
      17: frac_hot_changed = (n_peak_down + n_peak_up) / max(n_hot, 1)
      18: ddt_hit_sum = ddt_hit[x1] + ddt_hit[x2]
      19: ddt_hit_max = max(ddt_hit[x1], ddt_hit[x2])
      20: log_cntW = log(1 + cntW)
      21: log_cntD = log(1 + cntD)
    """
    m = len(cand_x1)
    out = np.empty((m, 22), dtype=np.float32)
    denom = float(n_hot) if n_hot > 0 else 1.0
    log_cw = np.log1p(float(cntW))
    log_cd = np.log1p(float(cntD))

    for i in range(m):
        x1 = int(cand_x1[i])
        x2 = int(cand_x2[i])
        y1 = int(sb[x1])
        y2 = int(sb[x2])

        # Set A: basic structural features
        out[i, 0] = float(popcount_lut[x1 ^ x2])
        out[i, 1] = float(popcount_lut[y1 ^ y2])
        out[i, 2] = float(popcount_lut[x1] + popcount_lut[x2])
        out[i, 3] = float(popcount_lut[y1] + popcount_lut[y2])
        out[i, 4] = float(D[x1 ^ x2, y1 ^ y2])
        out[i, 5] = float(maxW)
        out[i, 6] = float(maxD)
        fp_inv = (1 if x1 == y1 else 0) + (1 if x2 == y2 else 0) + (1 if x1 == y2 else 0) + (1 if x2 == y1 else 0)
        out[i, 7] = float(fp_inv)

        # Set B: spectral & DDT peak proxy features (O(n_hot), never computes full 16,384 update)
        hot_dc = 0.0
        n_down = 0
        n_up = 0
        n_max_down = 0
        n_max_up = 0
        n_sec_up = 0
        sec_w = maxW - 4

        for k in range(n_hot):
            b = hot_b[k]
            a = hot_a[k]
            db = int(s_out[b, y2]) - int(s_out[b, y1])
            if db == 0:
                continue
            da = int(s_in[a, x1]) - int(s_in[a, x2])
            if da == 0:
                continue
            ov = int(W[b, a])
            nv = ov + db * da
            aov = abs(ov)
            anv = abs(nv)
            hot_dc += lut_w[anv] - lut_w[aov]
            if anv < aov:
                n_down += 1
                if aov == maxW:
                    n_max_down += 1
            elif anv > aov:
                n_up += 1
                if aov == maxW:
                    n_max_up += 1
                elif aov == sec_w:
                    n_sec_up += 1

        h1 = int(ddt_hit[x1])
        h2 = int(ddt_hit[x2])
        out[i, 8] = float(hot_dc)
        out[i, 9] = float(hot_dc / denom)
        out[i, 10] = float(n_down)
        out[i, 11] = float(n_up)
        out[i, 12] = float(n_down - n_up)
        out[i, 13] = float(n_max_down)
        out[i, 14] = float(n_max_up)
        out[i, 15] = float(n_max_down - n_max_up)
        out[i, 16] = float(n_sec_up)
        out[i, 17] = float(n_down + n_up) / denom
        out[i, 18] = float(h1 + h2)
        out[i, 19] = float(h1 if h1 >= h2 else h2)
        out[i, 20] = float(log_cw)
        out[i, 21] = float(log_cd)

    return out


@njit
def run_random_swap_baseline_numba(
    sb_init: np.ndarray,
    budget_evals: int,
    lut_w: np.ndarray,
    lut_d: np.ndarray,
    seed: int,
    s_out: np.ndarray,
    s_in: np.ndarray,
    b_idx: np.ndarray,
    a_idx: np.ndarray,
    log_every: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Run fair Random Swap Hill Climbing for exact `budget_evals` WHS+DDT evaluations."""
    np.random.seed(seed)
    sb = sb_init.copy()
    W = fwht_table_numba(sb, s_out)
    D = build_ddt_numba(sb)
    cw, cd = total_cost_numba(W, D, lut_w, lut_d)
    cur_cost = cw + cd
    maxW, _, maxD, _ = table_stats_numba(W, D)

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

    for step in range(1, budget_evals + 1):
        x1 = np.random.randint(0, 256)
        x2 = np.random.randint(0, 255)
        if x2 >= x1:
            x2 += 1
        dc_w, dc_d = eval_swap_delta_numba(sb, W, D, x1, x2, lut_w, lut_d, s_out, s_in, b_idx, a_idx)
        dc = dc_w + dc_d
        if dc <= 0.0:
            apply_swap_numba(sb, W, D, x1, x2, s_out, s_in, b_idx, a_idx)
            cur_cost += dc
            accepted += 1
            if cur_cost < best_cost:
                best_cost = cur_cost
                maxW, _, maxD, _ = table_stats_numba(W, D)
                best_maxW = maxW
                best_maxD = maxD
                for k in range(256):
                    best_sb[k] = sb[k]

        if step % log_every == 0 and log_idx < n_logs:
            hist_cost[log_idx] = best_cost
            hist_nl[log_idx] = 128 - best_maxW // 2
            hist_du[log_idx] = best_maxD
            log_idx += 1

    return best_sb, hist_cost, hist_nl, hist_du, accepted
