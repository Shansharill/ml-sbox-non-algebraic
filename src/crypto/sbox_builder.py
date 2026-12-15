"""S-box construction, Inverse S-box, and exact constant C optimization."""

from __future__ import annotations

import numpy as np

from .affine import C_AES, K_44, K_AES
from .gf256 import AES_POLY, ALL_INVERSE_TABLES, get_poly_index
from .sbox_metrics import compute_cycle_structure, compute_fixed_points

# Precomputed bit representations of all 256 bytes (LSB-first: col j = bit j)
_BIT_SHIFTS = np.arange(8, dtype=np.uint8)
_BIT_WEIGHTS = (1 << _BIT_SHIFTS).astype(np.uint8)

# Precomputed (30, 256, 8) LSB-first bit matrices for all 30 inverse tables
_ALL_INV_BITS: np.ndarray = (
    (ALL_INVERSE_TABLES[:, :, None] >> _BIT_SHIFTS[None, None, :]) & 1
).astype(np.uint8)


def _resolve_poly_idx(poly_or_idx: int) -> int:
    """Accept either poly index (0..29) or polynomial integer (e.g. 0x11B)."""
    if 0 <= poly_or_idx < 30:
        return int(poly_or_idx)
    return get_poly_index(poly_or_idx)


def build_sbox(poly_or_idx: int, K: np.ndarray, c: int = C_AES) -> np.ndarray:
    """Construct an 8-bit S-box S(x) = (K * x^{-1} + c) mod 2.

    Args:
        poly_or_idx: Irreducible polynomial index (0..29) or polynomial int (e.g. 0x11B).
        K: (8, 8) binary uint8 affine matrix (LSB-first vector convention).
        c: 8-bit additive constant (default 0x63).

    Returns:
        sbox: (256,) uint8 array.
    """
    poly_idx = _resolve_poly_idx(poly_or_idx)
    inv_bits = _ALL_INV_BITS[poly_idx]  # (256, 8)
    K_u8 = np.asarray(K, dtype=np.uint8) & 1
    # Matrix-vector product over GF(2): (256, 8) @ (8, 8)^T mod 2
    out_bits = (inv_bits @ K_u8.T) & 1
    sbox = (out_bits @ _BIT_WEIGHTS).astype(np.uint8) ^ np.uint8(c & 0xFF)
    return sbox


def build_inv_sbox(sbox: np.ndarray) -> np.ndarray:
    """Build inverse S-box verifying bijectivity."""
    sb = np.asarray(sbox, dtype=np.uint8)
    if sb.shape != (256,):
        raise ValueError(f"Expected S-box shape (256,), got {sb.shape}")
    inv = np.empty(256, dtype=np.uint8)
    seen = np.zeros(256, dtype=bool)
    seen[sb] = True
    if not np.all(seen):
        raise ValueError("S-box is not bijective; inverse S-box does not exist.")
    inv[sb] = np.arange(256, dtype=np.uint8)
    return inv


def get_aes_sbox() -> np.ndarray:
    """Construct the standard NIST FIPS-197 AES S-box."""
    return build_sbox(AES_POLY, K_AES, C_AES)


def get_sbox44() -> np.ndarray:
    """Construct S-box44 from Alamsyah et al. (2025) (Paper 1)."""
    return build_sbox(AES_POLY, K_44, C_AES)


def optimize_constant_c(poly_or_idx: int, K: np.ndarray) -> dict:
    """Exhaustively optimize constant C in [0..255] for a fixed (P, K).

    Because XORing the output with C does NOT change NL, SAC, BIC-NL, BIC-SAC,
    LAP, DAP, or Algebraic Degree, we can optimize C independently and exactly in <5 ms:
      1. Mandatory filter: fixed_points == 0 AND opposite_fixed_points == 0.
      2. Among valid constants, maximize (min_cycle_len, max_cycle_len, -num_cycles).

    Returns dict with best `c`, `sbox`, `fp`, `ofp`, `cycles`, `min_cycle`, `max_cycle`,
    `num_valid_c`, and `valid_constants`.
    """
    base_sbox = build_sbox(poly_or_idx, K, c=0)
    best_record = None
    best_key = (-1, -1, -1)
    valid_constants: list[int] = []

    for c in range(256):
        cand = base_sbox ^ np.uint8(c)
        fp, ofp = compute_fixed_points(cand)
        if fp == 0 and ofp == 0:
            valid_constants.append(c)
            cyc = compute_cycle_structure(cand)
            key = (cyc["min_cycle"], cyc["max_cycle"], -cyc["num_cycles"])
            if key > best_key:
                best_key = key
                best_record = {
                    "c": c,
                    "sbox": cand,
                    "fixed_points": fp,
                    "opposite_fixed_points": ofp,
                    "cycles": cyc["cycles"],
                    "min_cycle": cyc["min_cycle"],
                    "max_cycle": cyc["max_cycle"],
                    "num_cycles": cyc["num_cycles"],
                }

    if best_record is None:
        raise RuntimeError("No constant C in [0..255] achieved FP=0 and OFP=0 for this (P, K).")

    best_record["num_valid_c"] = len(valid_constants)
    best_record["valid_constants"] = valid_constants
    return best_record
