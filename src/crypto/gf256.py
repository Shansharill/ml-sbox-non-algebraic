"""GF(2^8) arithmetic and exhaustive discovery of all 30 degree-8 irreducible polynomials.

By Gauss's formula for irreducible polynomials over GF(2):
    N_2(8) = (2^8 - 2^4) / 8 = 240 / 8 = 30.

Every irreducible degree-8 polynomial defines a valid finite field GF(2^8) where
every non-zero element x in {1..255} has a unique multiplicative inverse x^{-1},
with 0 mapped to 0 by convention (making the 256-element inverse table bijective).
"""

from __future__ import annotations

import numpy as np

AES_POLY: int = 0x11B     # x^8 + x^4 + x^3 + x + 1 (NIST FIPS-197)
PAPER2_POLY: int = 0x1F3  # x^8 + x^7 + x^6 + x^5 + x^4 + x + 1 (Alamsyah et al., 2023)


def _poly_mod_gf2(dividend: int, divisor: int) -> int:
    """Compute remainder of polynomial division dividend mod divisor over GF(2)."""
    deg_div = divisor.bit_length() - 1
    rem = dividend
    while rem.bit_length() - 1 >= deg_div:
        shift = (rem.bit_length() - 1) - deg_div
        rem ^= divisor << shift
    return rem


def is_irreducible_deg8(poly: int) -> bool:
    """Return True iff `poly` (0x100..0x1FF) is irreducible of degree 8 over GF(2).

    A degree-8 polynomial over GF(2) is reducible iff it is divisible by at least one
    polynomial of degree 1, 2, 3, or 4 (values 0x02..0x1F).
    """
    if not (0x100 <= poly <= 0x1FF):
        return False
    # Must have constant term 1 (otherwise divisible by x)
    if (poly & 1) == 0:
        return False
    # Check divisibility by all polynomials of degree 1..4 (integers 2..31)
    for divisor in range(2, 32):
        if _poly_mod_gf2(poly, divisor) == 0:
            return False
    return True


def find_irreducible_polynomials() -> tuple[int, ...]:
    """Programmatically find all 30 irreducible degree-8 polynomials over GF(2)."""
    polys = tuple(p for p in range(0x101, 0x200, 2) if is_irreducible_deg8(p))
    if len(polys) != 30:
        raise RuntimeError(f"Expected 30 irreducible polynomials, found {len(polys)}")
    return polys


def gf_mul(a: int, b: int, poly: int = AES_POLY) -> int:
    """Multiply two elements a, b in GF(2^8) modulo `poly`."""
    res = 0
    x = a & 0xFF
    y = b & 0xFF
    while y:
        if y & 1:
            res ^= x
        x <<= 1
        if x & 0x100:
            x ^= poly
        y >>= 1
    return res & 0xFF


def gf_pow(a: int, exp: int, poly: int = AES_POLY) -> int:
    """Raise element `a` in GF(2^8) to integer power `exp` modulo `poly`."""
    res = 1
    base = a & 0xFF
    e = exp
    while e > 0:
        if e & 1:
            res = gf_mul(res, base, poly)
        base = gf_mul(base, base, poly)
        e >>= 1
    return res


def gf_inv(a: int, poly: int = AES_POLY) -> int:
    """Multiplicative inverse of `a` in GF(2^8) modulo `poly`, with 0 -> 0.

    Uses Lagrange's / Fermat's theorem in GF(2^8)*: a^{255} = 1 => a^{-1} = a^{254}.
    """
    a &= 0xFF
    if a == 0:
        return 0
    return gf_pow(a, 254, poly)


def build_inverse_table(poly: int = AES_POLY) -> np.ndarray:
    """Build 256-entry multiplicative inverse table (uint8) for GF(2^8) / (poly)."""
    table = np.zeros(256, dtype=np.uint8)
    for x in range(1, 256):
        table[x] = gf_inv(x, poly)
    return table


def poly_to_str(poly: int) -> str:
    """Format polynomial integer (e.g. 0x11B) as readable string 'x^8 + x^4 + x^3 + x + 1'."""
    terms: list[str] = []
    for deg in range(poly.bit_length() - 1, -1, -1):
        if (poly >> deg) & 1:
            if deg == 0:
                terms.append("1")
            elif deg == 1:
                terms.append("x")
            else:
                terms.append(f"x^{deg}")
    return " + ".join(terms) if terms else "0"


# Pre-compute all 30 irreducible polynomials and their 30 x 256 inverse tables once at import
IRREDUCIBLE_POLYS: tuple[int, ...] = find_irreducible_polynomials()
POLY_TO_INDEX: dict[int, int] = {p: idx for idx, p in enumerate(IRREDUCIBLE_POLYS)}
ALL_INVERSE_TABLES: np.ndarray = np.stack(
    [build_inverse_table(p) for p in IRREDUCIBLE_POLYS], axis=0
)  # shape: (30, 256), dtype: uint8


def get_poly_index(poly: int) -> int:
    """Return index 0..29 of an irreducible degree-8 polynomial."""
    if poly not in POLY_TO_INDEX:
        raise ValueError(f"0x{poly:03X} is not one of the 30 irreducible degree-8 polynomials.")
    return POLY_TO_INDEX[poly]
