"""Non-algebraic (zero degree-8 polynomial) bijective 8-bit S-box generators & post-polish tools.

Includes 6 non-GF(2^8) baseline families for systematic survey:
1. Random Permutation in S_256
2. Chaos Logistic Map (sorting chaotic trajectory)
3. 3-Round Feistel (4-bit S-boxes)
4. 4-Round Feistel (4-bit S-boxes)
5. 3-Round MISTY (4-bit bijective S-boxes)
6. 3-Layer SPN (six 4-bit S-boxes + two invertible 8-bit binary mixing layers)

Plus general post-affine & exact constant C optimization applicable to ANY bijective S-box f(x):
    S(x) = (K * f(x) + c) mod 2, K in GL(8, 2), c in [0..255]
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .affine import sample_gl8_matrix
from .sbox_metrics import (
    compute_cycle_structure,
    compute_fixed_points,
    evaluate_sbox_full,
    is_balanced,
    is_bijective,
)

_X4 = np.arange(16, dtype=np.uint8)
_X8 = np.arange(256, dtype=np.uint8)
_SHIFTS8 = np.arange(8, dtype=np.uint8)
_WEIGHTS8 = (1 << _SHIFTS8).astype(np.uint8)
_X8_BITS = ((_X8[:, None] >> _SHIFTS8[None, :]) & 1).astype(np.uint8)


def _s4_nl_du(s4: np.ndarray) -> tuple[int, int]:
    """Compute 4-bit nonlinearity and differential uniformity for a 4-bit S-box."""
    max_du = 0
    for dx in range(1, 16):
        c = int(np.bincount(s4 ^ s4[_X4 ^ dx], minlength=16).max())
        if c > max_du:
            max_du = c

    max_w = 0
    for mask in range(1, 16):
        bits = np.array([bin(int(v & mask)).count("1") & 1 for v in s4], dtype=np.int32)
        s = 1 - 2 * bits
        h = 1
        while h < 16:
            s = s.reshape(-1, 2, h)
            a = s[:, 0, :].copy()
            b = s[:, 1, :].copy()
            s[:, 0, :] = a + b
            s[:, 1, :] = a - b
            s = s.reshape(16)
            h *= 2
        mw = int(np.max(np.abs(s)))
        if mw > max_w:
            max_w = mw
    return 8 - max_w // 2, max_du


def sample_optimal_4bit_pool(pool_size: int = 64, seed: int = 42) -> list[np.ndarray]:
    """Generate a deterministic pool of optimal 4-bit bijective S-boxes (NL4=4, DU4=4)."""
    rng = np.random.default_rng(seed)
    pool: list[np.ndarray] = []
    seen: set[bytes] = set()
    while len(pool) < pool_size:
        cand = rng.permutation(16).astype(np.uint8)
        key = cand.tobytes()
        if key in seen:
            continue
        nl4, du4 = _s4_nl_du(cand)
        if nl4 == 4 and du4 == 4:
            seen.add(key)
            pool.append(cand)
    return pool


def gen_random_permutation(rng: np.random.Generator) -> np.ndarray:
    """Uniform random permutation in S_256 (100% bijective & balanced)."""
    return rng.permutation(256).astype(np.uint8)


def gen_chaos_logistic_sbox(rng: np.random.Generator, burn_in: int = 200) -> np.ndarray:
    """Generate a bijective 8-bit S-box by sorting 256 iterates of the Logistic map."""
    x = float(rng.uniform(0.05, 0.95))
    r = float(rng.uniform(3.90, 3.9999))
    for _ in range(burn_in):
        x = r * x * (1.0 - x)
    seq = np.empty(256, dtype=np.float64)
    for i in range(256):
        x = r * x * (1.0 - x)
        seq[i] = x
    return np.argsort(seq, kind="mergesort").astype(np.uint8)


def build_feistel_sbox(round_funcs: list[np.ndarray]) -> np.ndarray:
    """Build an 8-bit bijective S-box via k-round Feistel network on 4-bit halves."""
    L = (_X8 >> 4) & 0x0F
    R = _X8 & 0x0F
    for F in round_funcs:
        L, R = R, L ^ F[R]
    return ((L << 4) | R).astype(np.uint8)


def build_misty_sbox(round_funcs: list[np.ndarray]) -> np.ndarray:
    """Build an 8-bit bijective S-box via k-round MISTY network (bijective 4-bit F_i)."""
    L = (_X8 >> 4) & 0x0F
    R = _X8 & 0x0F
    for F in round_funcs:
        L, R = R, F[L] ^ R
    return ((L << 4) | R).astype(np.uint8)


def build_spn3_sbox(
    s4_list: list[np.ndarray],
    L1: np.ndarray,
    L2: np.ndarray,
) -> np.ndarray:
    """Build an 8-bit bijective S-box via 3-layer 4-bit SPN + two GL(8,2) mixing layers."""
    L1_lut = (((_X8_BITS @ L1.T) & 1) @ _WEIGHTS8).astype(np.uint8)
    L2_lut = (((_X8_BITS @ L2.T) & 1) @ _WEIGHTS8).astype(np.uint8)
    y = ((s4_list[0][_X8 >> 4] << 4) | s4_list[1][_X8 & 0x0F]).astype(np.uint8)
    y = L1_lut[y]
    y = ((s4_list[2][y >> 4] << 4) | s4_list[3][y & 0x0F]).astype(np.uint8)
    y = L2_lut[y]
    y = ((s4_list[4][y >> 4] << 4) | s4_list[5][y & 0x0F]).astype(np.uint8)
    return y


def apply_post_affine(sbox: np.ndarray, K: np.ndarray, c: int = 0) -> np.ndarray:
    """Apply invertible affine output transformation S'(x) = (K * S(x) + c) mod 2.

    Preserves bijectivity, balance, NL, LAP, DU, DAP, and Algebraic Degree exactly,
    while allowing optimization of SAC, BIC-SAC, BIC-NL, fixed points, and cycles.
    """
    sb = np.asarray(sbox, dtype=np.uint8)
    K_u8 = np.asarray(K, dtype=np.uint8) & 1
    sb_bits = ((sb[:, None] >> _SHIFTS8[None, :]) & 1).astype(np.uint8)
    out_bits = (sb_bits @ K_u8.T) & 1
    return ((out_bits @ _WEIGHTS8).astype(np.uint8)) ^ np.uint8(c & 0xFF)


def optimize_constant_c_arbitrary(base_sbox: np.ndarray) -> dict[str, Any]:
    """Exhaustively optimize additive constant C in [0..255] for ANY bijective S-box.

    1. Mandatory filter: fixed_points == 0 AND opposite_fixed_points == 0.
    2. Maximize (min_cycle, max_cycle, -num_cycles).
    """
    sb = np.asarray(base_sbox, dtype=np.uint8)
    best_record: dict[str, Any] | None = None
    best_key = (-1, -1, -1)
    valid_constants: list[int] = []

    for c in range(256):
        cand = sb ^ np.uint8(c)
        fp, ofp = compute_fixed_points(cand)
        if fp == 0 and ofp == 0:
            valid_constants.append(c)
            cyc = compute_cycle_structure(cand)
            key = (cyc["min_cycle"], cyc["max_cycle"], -cyc["num_cycles"])
            if key > best_key:
                best_key = key
                best_record = {
                    "c": c,
                    "c_hex": f"0x{c:02X}",
                    "sbox": cand,
                    "fixed_points": fp,
                    "opposite_fixed_points": ofp,
                    "cycles": cyc["cycles"],
                    "min_cycle": cyc["min_cycle"],
                    "max_cycle": cyc["max_cycle"],
                    "num_cycles": cyc["num_cycles"],
                }

    if best_record is None:
        # Fallback: minimize FP + OFP if no constant gives 0/0 (extremely rare)
        best_fb_key = (999, -1, -1)
        for c in range(256):
            cand = sb ^ np.uint8(c)
            fp, ofp = compute_fixed_points(cand)
            cyc = compute_cycle_structure(cand)
            fb_key = (fp + ofp, -cyc["min_cycle"], -cyc["max_cycle"])
            if fb_key < best_fb_key:
                best_fb_key = fb_key
                best_record = {
                    "c": c,
                    "c_hex": f"0x{c:02X}",
                    "sbox": cand,
                    "fixed_points": fp,
                    "opposite_fixed_points": ofp,
                    "cycles": cyc["cycles"],
                    "min_cycle": cyc["min_cycle"],
                    "max_cycle": cyc["max_cycle"],
                    "num_cycles": cyc["num_cycles"],
                }

    assert best_record is not None
    best_record["num_valid_c"] = len(valid_constants)
    return best_record


def survey_non_polynomial_families(n_per_family: int = 150, seed: int = 42) -> dict[str, Any]:
    """Benchmark 6 non-GF(2^8) bijective S-box families with identical sample sizes."""
    rng = np.random.default_rng(seed)
    opt4 = sample_optimal_4bit_pool(pool_size=64, seed=seed)

    families: list[tuple[str, str, Any]] = [
        ("Random Permutation (S_256)", "random_s256", lambda: gen_random_permutation(rng)),
        ("Chaos Logistic Map", "chaos_logistic", lambda: gen_chaos_logistic_sbox(rng)),
        (
            "3-Round Feistel (4-bit Optimal)",
            "feistel_3",
            lambda: build_feistel_sbox([opt4[int(rng.integers(len(opt4)))] for _ in range(3)]),
        ),
        (
            "4-Round Feistel (4-bit Optimal)",
            "feistel_4",
            lambda: build_feistel_sbox([opt4[int(rng.integers(len(opt4)))] for _ in range(4)]),
        ),
        (
            "3-Round MISTY (4-bit Optimal)",
            "misty_3",
            lambda: build_misty_sbox([opt4[int(rng.integers(len(opt4)))] for _ in range(3)]),
        ),
        (
            "3-Layer SPN (4-bit Optimal + GL(8,2))",
            "spn_3",
            lambda: build_spn3_sbox(
                [opt4[int(rng.integers(len(opt4)))] for _ in range(6)],
                sample_gl8_matrix(rng),
                sample_gl8_matrix(rng),
            ),
        ),
    ]

    summary: list[dict[str, Any]] = []
    best_samples: dict[str, dict[str, Any]] = {}

    for label, key, fn in families:
        nls, bic_nls, dus, sac_devs, degs = [], [], [], [], []
        best_pair = (-1, 999, 999.0)
        best_sb = None

        for _ in range(n_per_family):
            sb = fn()
            assert is_bijective(sb) and is_balanced(sb)
            m = evaluate_sbox_full(sb)
            nls.append(m["nl"])
            bic_nls.append(m["bic_nl_min"])
            dus.append(m["du"])
            sac_devs.append(m["loss_score"])
            degs.append(m["algebraic_degree_min"])
            rank_key = (m["nl"], -m["du"], -m["loss_score"])
            if rank_key > best_pair:
                best_pair = rank_key
                best_sb = sb.copy()

        assert best_sb is not None
        summary.append(
            {
                "family": label,
                "key": key,
                "n_samples": n_per_family,
                "pct_bijective": 100.0,
                "pct_balanced": 100.0,
                "nl_max": int(max(nls)),
                "nl_mean": float(np.mean(nls)),
                "bic_nl_max": int(max(bic_nls)),
                "du_min": int(min(dus)),
                "du_mean": float(np.mean(dus)),
                "sac_loss_mean": float(np.mean(sac_devs)),
                "deg_max": int(max(degs)),
            }
        )
        best_samples[key] = {
            "family": label,
            "sbox": [int(v) for v in best_sb],
            "metrics_summary": {
                "nl": int(best_pair[0]),
                "du": int(-best_pair[1]),
                "sac_loss": float(-best_pair[2]),
            },
        }

    return {
        "n_per_family": n_per_family,
        "seed": seed,
        "summary": summary,
        "best_samples": best_samples,
    }
