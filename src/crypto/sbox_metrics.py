"""Vectorized cryptographic metrics engine for 8x8 S-boxes.

Includes:
- Validity: is_bijective, is_balanced
- Standard invariants: NL (via FWHT), BIC-NL, LAP (via 2D FWHT), DAP & DU, Algebraic Degree (via ANF)
- Optimization targets: SAC (8x8 matrix + stats), BIC-SAC (28 pairs x 8 flips + stats), loss_score
- Security audit extras: fixed_points, opposite_fixed_points, cycle_structure
"""

from __future__ import annotations

import numpy as np

# Precomputed helpers for fast vectorized evaluation
_X = np.arange(256, dtype=np.uint8)
_BIT_MASKS = (1 << np.arange(8, dtype=np.uint8)).astype(np.uint8)  # [1,2,4,...,128]
_X_FLIPPED = _X[None, :] ^ _BIT_MASKS[:, None]  # (8, 256): input x with bit i flipped
_PAIR_J, _PAIR_K = np.triu_indices(8, k=1)       # 28 unordered pairs (j, k), j < k
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_PARITY_TABLE = (
    _POPCOUNT_LUT[np.arange(256, dtype=np.uint8)[:, None] & np.arange(256, dtype=np.uint8)[None, :]]
    & 1
).astype(np.int16)  # (256, 256): parity of (mask & val)
_SIGN_PARITY_TABLE = (1 - 2 * _PARITY_TABLE).astype(np.int32)  # (-1)^(popcount(mask & val))


def is_bijective(sbox: np.ndarray) -> bool:
    """Return True iff `sbox` is a bijection on {0..255}."""
    sb = np.asarray(sbox, dtype=np.uint8)
    if sb.shape != (256,):
        return False
    return int(np.unique(sb).size) == 256


def is_balanced(sbox: np.ndarray) -> bool:
    """Return True iff every output bit position has exactly 128 zeros and 128 ones."""
    sb = np.asarray(sbox, dtype=np.uint8)
    bits = (sb[:, None] >> np.arange(8, dtype=np.uint8)[None, :]) & 1
    return bool(np.all(bits.sum(axis=0) == 128))


def fwht(arr: np.ndarray) -> np.ndarray:
    """Fast Walsh-Hadamard Transform along the last axis (length must be power of 2)."""
    x = np.array(arr, dtype=np.int32, copy=True)
    n = x.shape[-1]
    h = 1
    while h < n:
        x = x.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        a = x[..., 0, :].copy()
        b = x[..., 1, :].copy()
        x[..., 0, :] = a + b
        x[..., 1, :] = a - b
        x = x.reshape(*x.shape[:-3], n)
        h *= 2
    return x


def compute_nonlinearity(sbox: np.ndarray) -> dict:
    """Compute Nonlinearity (NL) for all 8 component functions and all 255 nonzero linear combinations.

    For an 8-bit Boolean function f: GF(2)^8 -> GF(2),
        NL(f) = 128 - (1/2) * max_w |W_f(w)|
    where W_f = FWHT((-1)^f).
    """
    sb = np.asarray(sbox, dtype=np.uint8)
    # Component functions f_0..f_7: shape (8, 256)
    bits = ((sb[None, :] >> np.arange(8, dtype=np.uint8)[:, None]) & 1).astype(np.int32)
    signed = 1 - 2 * bits  # +1 for 0, -1 for 1
    wht_comp = fwht(signed)
    comp_nl = 128 - (np.max(np.abs(wht_comp), axis=1) // 2)

    # All 255 nonzero linear combinations b . S(x) for b in 1..255
    # _SIGN_PARITY_TABLE[b, sb[x]] gives (-1)^{b . S(x)}, shape (255, 256)
    all_signed = _SIGN_PARITY_TABLE[1:, sb]
    wht_all = fwht(all_signed)
    all_nl = 128 - (np.max(np.abs(wht_all), axis=1) // 2)

    return {
        "nl": int(np.min(all_nl)),
        "nl_min_component": int(np.min(comp_nl)),
        "nl_mean_component": float(np.mean(comp_nl)),
        "component_nls": [int(v) for v in comp_nl],
    }


def compute_lap(sbox: np.ndarray) -> float:
    """Compute Linear Approximation Probability (LAP).

    LAP = max_{a != 0, b != 0} | #{x : a.x = b.S(x)} / 256 - 1/2 |
        = max_{a != 0, b != 0} | W(a, b) | / 512
    where W(a, b) = sum_x (-1)^{a.x xor b.S(x)}.
    """
    sb = np.asarray(sbox, dtype=np.uint8)
    # For each nonzero output mask b in 1..255, FWHT of (-1)^{b.S(x)} gives W(a, b) for all a in 0..255
    wht = fwht(_SIGN_PARITY_TABLE[1:, sb])  # shape (255, 256)
    max_abs = int(np.max(np.abs(wht[:, 1:])))  # exclude a = 0
    return float(max_abs / 512.0)


def compute_dap_and_du(sbox: np.ndarray) -> dict:
    """Compute Differential Uniformity (DU) and Differential Approximation Probability (DAP).

    DU  = max_{dx != 0, dy} #{x : S(x) xor S(x xor dx) == dy}
    DAP = DU / 256
    """
    sb = np.asarray(sbox, dtype=np.uint8)
    max_count = 0
    for dx in range(1, 256):
        dy = sb ^ sb[_X ^ dx]
        cnt = int(np.bincount(dy, minlength=256).max())
        if cnt > max_count:
            max_count = cnt
    return {
        "du": max_count,
        "dap": float(max_count / 256.0),
    }


def compute_sac(sbox: np.ndarray) -> dict:
    """Compute 8x8 Strict Avalanche Criterion (SAC) dependency matrix and summary stats.

    SAC[i, j] = Pr_x[ bit_j(S(x) xor S(x xor 2^i)) == 1 ]
    where i = flipped input bit (0..7), j = output bit (0..7).
    """
    sb = np.asarray(sbox, dtype=np.uint8)
    # diff[i, x] = S(x) ^ S(x ^ (1 << i)), shape (8, 256)
    diff = sb[None, :] ^ sb[_X_FLIPPED]
    # Unpack 8 output bits: shape (8, 256, 8)
    diff_bits = (diff[:, :, None] >> np.arange(8, dtype=np.uint8)[None, None, :]) & 1
    sac_matrix = diff_bits.mean(axis=1, dtype=np.float64)  # (8, 8)

    abs_dev = np.abs(sac_matrix - 0.5)
    return {
        "matrix": sac_matrix,
        "mean": float(sac_matrix.mean()),
        "min": float(sac_matrix.min()),
        "max": float(sac_matrix.max()),
        "std": float(sac_matrix.std()),
        "max_dev": float(abs_dev.max()),
        "mean_abs_dev": float(abs_dev.mean()),
    }


def compute_bic_nl(sbox: np.ndarray) -> dict:
    """Compute Bit Independence Criterion - Nonlinearity (BIC-NL).

    Evaluates NL of f_j(x) xor f_k(x) for all 28 pairs (j < k).
    """
    sb = np.asarray(sbox, dtype=np.uint8)
    bits = ((sb[None, :] >> np.arange(8, dtype=np.uint8)[:, None]) & 1).astype(np.int32)
    pair_xor = bits[_PAIR_J] ^ bits[_PAIR_K]  # (28, 256)
    wht = fwht(1 - 2 * pair_xor)
    nls = 128 - (np.max(np.abs(wht), axis=1) // 2)

    mat = np.zeros((8, 8), dtype=np.int32)
    mat[_PAIR_J, _PAIR_K] = nls
    mat[_PAIR_K, _PAIR_J] = nls
    return {
        "min": int(nls.min()),
        "mean": float(nls.mean()),
        "max": int(nls.max()),
        "matrix": mat,
    }


def compute_bic_sac(sbox: np.ndarray) -> dict:
    """Compute Bit Independence Criterion - SAC (BIC-SAC).

    For each unordered pair (j, k) with j < k (28 pairs) and each input bit flip i in 0..7:
        g_{j,k}(x) = f_j(x) xor f_k(x)
        SAC_{i, (j,k)} = Pr_x[ g_{j,k}(x) xor g_{j,k}(x xor 2^i) == 1 ]
                       = Pr_x[ (diff_bit_j xor diff_bit_k) == 1 ]
    The 8x8 symmetric matrix entry M[j, k] is the mean over the 8 input bit flips i=0..7.
    """
    sb = np.asarray(sbox, dtype=np.uint8)
    diff = sb[None, :] ^ sb[_X_FLIPPED]  # (8, 256)
    diff_bits = (diff[:, :, None] >> np.arange(8, dtype=np.uint8)[None, None, :]) & 1  # (8, 256, 8)

    # For all 28 pairs: shape (8, 256, 28)
    pair_diff = diff_bits[:, :, _PAIR_J] ^ diff_bits[:, :, _PAIR_K]
    # Per-(flip, pair) SAC values: shape (8, 28)
    sac_per_flip_pair = pair_diff.mean(axis=1, dtype=np.float64)
    # Per-pair mean across 8 input bit flips: shape (28,)
    pair_means = sac_per_flip_pair.mean(axis=0)

    mat = np.zeros((8, 8), dtype=np.float64)
    mat[_PAIR_J, _PAIR_K] = pair_means
    mat[_PAIR_K, _PAIR_J] = pair_means

    return {
        "matrix": mat,
        "pair_values": pair_means,
        "mean": float(pair_means.mean()),
        "min": float(pair_means.min()),
        "max": float(pair_means.max()),
        "std": float(pair_means.std()),
        "max_dev": float(np.max(np.abs(pair_means - 0.5))),
        "cell_min": float(sac_per_flip_pair.min()),
        "cell_max": float(sac_per_flip_pair.max()),
        "cell_max_dev": float(np.max(np.abs(sac_per_flip_pair - 0.5))),
    }


def compute_fixed_points(sbox: np.ndarray) -> tuple[int, int]:
    """Return (fixed_points, opposite_fixed_points):
    - fixed_points: count of x where S(x) == x
    - opposite_fixed_points: count of x where S(x) == (~x & 0xFF)
    """
    sb = np.asarray(sbox, dtype=np.uint8)
    fp = int(np.sum(sb == _X))
    ofp = int(np.sum(sb == (_X ^ np.uint8(0xFF))))
    return fp, ofp


def compute_cycle_structure(sbox: np.ndarray) -> dict:
    """Decompose bijective S-box permutation into disjoint cycles."""
    sb = np.asarray(sbox, dtype=np.uint8)
    visited = np.zeros(256, dtype=bool)
    cycles: list[int] = []
    for start in range(256):
        if not visited[start]:
            length = 0
            cur = start
            while not visited[cur]:
                visited[cur] = True
                cur = int(sb[cur])
                length += 1
            cycles.append(length)
    cycles.sort(reverse=True)
    return {
        "cycles": cycles,
        "num_cycles": len(cycles),
        "min_cycle": min(cycles),
        "max_cycle": max(cycles),
    }


def compute_algebraic_degree(sbox: np.ndarray) -> dict:
    """Compute Algebraic Degree of each output component bit via Fast Mobius Transform (ANF)."""
    sb = np.asarray(sbox, dtype=np.uint8)
    # Truth table of all 8 output bits: shape (8, 256)
    anf = ((sb[None, :] >> np.arange(8, dtype=np.uint8)[:, None]) & 1).astype(np.uint8)
    # Fast Mobius Transform over GF(2)^8
    for bit in range(8):
        step = 1 << bit
        anf = anf.reshape(8, 256 // (2 * step), 2, step)
        anf[:, :, 1, :] ^= anf[:, :, 0, :]
        anf = anf.reshape(8, 256)

    degrees: list[int] = []
    for i in range(8):
        nz = np.flatnonzero(anf[i])
        deg = int(_POPCOUNT_LUT[nz].max()) if nz.size > 0 else 0
        degrees.append(deg)

    return {
        "min_degree": min(degrees),
        "max_degree": max(degrees),
        "component_degrees": degrees,
    }


def compute_loss_score(
    sac_mean: float,
    bic_sac_mean: float,
    sac_max_dev: float,
    sac_std: float,
) -> float:
    """Compute composite S-box optimization objective (closer to 0 is better).

    Formula from project specification:
        loss = 0.25*|SAC_mean - 0.5| + 0.25*|BIC_SAC_mean - 0.5|
             + 0.25*max|SAC_{i,j} - 0.5| + 0.25*std(SAC)
    """
    return float(
        0.25 * abs(sac_mean - 0.5)
        + 0.25 * abs(bic_sac_mean - 0.5)
        + 0.25 * sac_max_dev
        + 0.25 * sac_std
    )


def evaluate_sbox_fast(sbox: np.ndarray) -> dict:
    """Fast evaluation of SAC, BIC-SAC, and loss_score (for large-scale sampling/search)."""
    sac = compute_sac(sbox)
    bic_sac = compute_bic_sac(sbox)
    loss = compute_loss_score(sac["mean"], bic_sac["mean"], sac["max_dev"], sac["std"])
    return {
        "sac_mean": sac["mean"],
        "sac_min": sac["min"],
        "sac_max": sac["max"],
        "sac_std": sac["std"],
        "sac_max_dev": sac["max_dev"],
        "sac_abs_dev": abs(sac["mean"] - 0.5),
        "bic_sac_mean": bic_sac["mean"],
        "bic_sac_min": bic_sac["min"],
        "bic_sac_max": bic_sac["max"],
        "bic_sac_std": bic_sac["std"],
        "bic_sac_max_dev": bic_sac["max_dev"],
        "bic_sac_abs_dev": abs(bic_sac["mean"] - 0.5),
        "loss_score": loss,
    }


def evaluate_sbox_full(sbox: np.ndarray) -> dict:
    """Complete cryptographic audit of an 8x8 S-box."""
    sb = np.asarray(sbox, dtype=np.uint8)
    bij = is_bijective(sb)
    bal = is_balanced(sb)
    nl_res = compute_nonlinearity(sb)
    bic_nl_res = compute_bic_nl(sb)
    lap = compute_lap(sb)
    dap_res = compute_dap_and_du(sb)
    sac = compute_sac(sb)
    bic_sac = compute_bic_sac(sb)
    fp, ofp = compute_fixed_points(sb)
    cyc = compute_cycle_structure(sb) if bij else {"cycles": [], "num_cycles": 0, "min_cycle": 0, "max_cycle": 0}
    deg = compute_algebraic_degree(sb)
    loss = compute_loss_score(sac["mean"], bic_sac["mean"], sac["max_dev"], sac["std"])

    return {
        "is_bijective": bij,
        "is_balanced": bal,
        "nl": nl_res["nl"],
        "nl_min_component": nl_res["nl_min_component"],
        "nl_mean_component": nl_res["nl_mean_component"],
        "bic_nl_min": bic_nl_res["min"],
        "bic_nl_mean": bic_nl_res["mean"],
        "lap": lap,
        "dap": dap_res["dap"],
        "du": dap_res["du"],
        "sac_mean": sac["mean"],
        "sac_min": sac["min"],
        "sac_max": sac["max"],
        "sac_std": sac["std"],
        "sac_max_dev": sac["max_dev"],
        "sac_matrix": sac["matrix"],
        "bic_sac_mean": bic_sac["mean"],
        "bic_sac_min": bic_sac["min"],
        "bic_sac_max": bic_sac["max"],
        "bic_sac_std": bic_sac["std"],
        "bic_sac_max_dev": bic_sac["max_dev"],
        "bic_sac_matrix": bic_sac["matrix"],
        "fixed_points": fp,
        "opposite_fixed_points": ofp,
        "cycles": cyc["cycles"],
        "num_cycles": cyc["num_cycles"],
        "min_cycle": cyc["min_cycle"],
        "max_cycle": cyc["max_cycle"],
        "algebraic_degree_min": deg["min_degree"],
        "algebraic_degree_max": deg["max_degree"],
        "loss_score": loss,
    }
