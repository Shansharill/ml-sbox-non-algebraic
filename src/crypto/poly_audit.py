"""Exhaustive audit of all 256 degree-8 binary polynomials over GF(2) (0x100..0x1FF).

Empirically validates two definitions of the AES Stage-1 mapping:
1. True multiplicative inverse: x * y == 1 (mod P(x)) via Extended Euclidean Algorithm (0 -> 0, non-units -> 0).
2. Modular exponentiation shortcut: x^254 mod P(x) (0 -> 0).

Proves why reducible degree-8 polynomials cannot yield cryptographically strong bijective S-boxes:
- True inverse: 30/30 irreducible are bijective; 0/226 reducible are bijective.
- x^254 mod P: 30/30 irreducible achieve NL=112, DU=4; 62/226 reducible happen to be bijective
  (square-free products with gcd(254, 2^d - 1) == 1), of which 59 have NL=0, DU=256 and
  the best 3 (products of two distinct degree-4 irreducibles) cap at NL=64, DU=64.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from .sbox_metrics import compute_dap_and_du, compute_lap, compute_nonlinearity, is_balanced, is_bijective


def poly_mul_mod(a: int, b: int, mod: int) -> int:
    """Multiply two polynomials a, b (deg < 8) modulo degree-8 polynomial `mod` over GF(2)."""
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        if a & 0x100:
            a ^= mod
        b >>= 1
    return res


def poly_pow_mod(x: int, exp: int, mod: int) -> int:
    """Compute x^exp mod `mod` over GF(2)[x]."""
    res = 1
    base = x
    while exp:
        if exp & 1:
            res = poly_mul_mod(res, base, mod)
        base = poly_mul_mod(base, base, mod)
        exp >>= 1
    return res


def poly_divmod(a: int, b: int) -> tuple[int, int]:
    """Polynomial Euclidean division in GF(2)[x], returning (quotient, remainder)."""
    q = 0
    r = a
    deg_b = b.bit_length() - 1
    while r and (r.bit_length() - 1) >= deg_b:
        shift = (r.bit_length() - 1) - deg_b
        q ^= 1 << shift
        r ^= b << shift
    return q, r


def poly_ext_gcd(a: int, b: int) -> tuple[int, int, int]:
    """Extended Euclidean algorithm in GF(2)[x]: returns (g, u, v) with u*a ^ v*b == g."""
    old_r, r = a, b
    old_u, u = 1, 0
    old_v, v = 0, 1
    while r:
        q, rem = poly_divmod(old_r, r)
        # Polynomial multiply without reduction for Bezout coefficients
        qu = 0
        qv = 0
        qq = q
        shift = 0
        while qq:
            if qq & 1:
                qu ^= u << shift
                qv ^= v << shift
            qq >>= 1
            shift += 1
        old_r, r = r, rem
        old_u, u = u, old_u ^ qu
        old_v, v = v, old_v ^ qv
    return old_r, old_u, old_v


def is_irreducible_deg8(mod: int) -> bool:
    """Check whether degree-8 binary polynomial `mod` (0x100..0x1FF) is irreducible over GF(2)."""
    if not (0x100 <= mod <= 0x1FF):
        return False
    # Must not be divisible by any polynomial of degree 1..4 (values 2..31)
    for d in range(2, 32):
        _, rem = poly_divmod(mod, d)
        if rem == 0:
            return False
    return True


def build_true_inverse_table(mod: int) -> tuple[np.ndarray, int]:
    """Build true multiplicative inverse table mod `mod` (0 -> 0; non-invertible -> 0).

    Returns (table, num_units) where num_units counts nonzero elements with gcd(x, mod) == 1.
    """
    tbl = np.zeros(256, dtype=np.uint8)
    units = 0
    for x in range(1, 256):
        g, u, _ = poly_ext_gcd(x, mod)
        if g == 1:
            _, inv_x = poly_divmod(u, mod)
            tbl[x] = inv_x & 0xFF
            units += 1
    return tbl, units


def build_pow254_table(mod: int) -> np.ndarray:
    """Build modular power table x -> x^254 mod `mod` (0 -> 0)."""
    tbl = np.zeros(256, dtype=np.uint8)
    for x in range(1, 256):
        tbl[x] = poly_pow_mod(x, 254, mod) & 0xFF
    return tbl


def audit_all_256_polynomials() -> dict[str, Any]:
    """Audit all 256 degree-8 polynomials (0x100..0x1FF) under true inverse and x^254 mod P."""
    records: list[dict[str, Any]] = []
    reducible_pow254_dist: Counter[tuple[int, int]] = Counter()
    best_reducible_examples: list[dict[str, Any]] = []

    irred_count = 0
    irred_true_bij = 0
    red_true_bij = 0
    irred_pow_bij = 0
    red_pow_bij = 0

    for p in range(0x100, 0x200):
        irred = is_irreducible_deg8(p)
        true_tbl, n_units = build_true_inverse_table(p)
        true_bij = is_bijective(true_tbl)
        pow_tbl = build_pow254_table(p)
        pow_bij = is_bijective(pow_tbl)
        pow_bal = is_balanced(pow_tbl)

        nl_val = None
        du_val = None
        lap_val = None
        dap_val = None

        if irred:
            irred_count += 1
            if true_bij:
                irred_true_bij += 1
            if pow_bij:
                irred_pow_bij += 1
                nl_val = compute_nonlinearity(pow_tbl)["nl"]
                du_res = compute_dap_and_du(pow_tbl)
                du_val = du_res["du"]
                dap_val = du_res["dap"]
                lap_val = compute_lap(pow_tbl)
        else:
            if true_bij:
                red_true_bij += 1
            if pow_bij:
                red_pow_bij += 1
                nl_val = compute_nonlinearity(pow_tbl)["nl"]
                du_res = compute_dap_and_du(pow_tbl)
                du_val = du_res["du"]
                dap_val = du_res["dap"]
                lap_val = compute_lap(pow_tbl)
                reducible_pow254_dist[(nl_val, du_val)] += 1
                if nl_val > 0:
                    best_reducible_examples.append(
                        {
                            "poly_hex": f"0x{p:03X}",
                            "poly_int": p,
                            "num_units": n_units,
                            "non_invertible_nonzero": 255 - n_units,
                            "nl": nl_val,
                            "lap": lap_val,
                            "du": du_val,
                            "dap": dap_val,
                        }
                    )

        records.append(
            {
                "poly_int": p,
                "poly_hex": f"0x{p:03X}",
                "is_irreducible": irred,
                "num_units": n_units,
                "true_inv_bijective": true_bij,
                "pow254_bijective": pow_bij,
                "pow254_balanced": pow_bal,
                "pow254_nl": nl_val,
                "pow254_du": du_val,
                "pow254_lap": lap_val,
                "pow254_dap": dap_val,
            }
        )

    red_unit_counts = [r["num_units"] for r in records if not r["is_irreducible"]]

    return {
        "total_polynomials": 256,
        "irreducible_count": irred_count,
        "reducible_count": 256 - irred_count,
        "true_inverse": {
            "irreducible_bijective": irred_true_bij,
            "reducible_bijective": red_true_bij,
            "reducible_max_units": int(max(red_unit_counts)),
            "reducible_min_units": int(min(red_unit_counts)),
        },
        "pow254_shortcut": {
            "irreducible_bijective": irred_pow_bij,
            "reducible_bijective": red_pow_bij,
            "reducible_nl_du_distribution": {
                f"NL={k[0]}, DU={k[1]}": int(v) for k, v in sorted(reducible_pow254_dist.items())
            },
            "reducible_max_nl": int(max((k[0] for k in reducible_pow254_dist), default=0)),
            "reducible_min_du": int(min((k[1] for k in reducible_pow254_dist), default=256)),
            "best_reducible_examples": best_reducible_examples,
        },
        "records": records,
    }
