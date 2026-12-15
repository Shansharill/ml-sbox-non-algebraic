"""Affine matrix utilities over GL(8, 2).

Bit-ordering convention (matches NIST FIPS-197 Section 5.1.1 & Alamsyah et al., 2025):
- An 8-bit integer x is treated as a column vector v = [b_0, b_1, ..., b_7]^T
  where b_0 = (x >> 0) & 1 is LSB and b_7 = (x >> 7) & 1 is MSB.
- An 8x8 binary matrix K has entries K[i, j] in {0, 1}.
- The affine transformation y = (K * x + c) mod 2 computes output bit i as:
      y_i = (sum_{j=0..7} K[i, j] * b_j + c_i) mod 2
- A right-circulant matrix generated from row0 has:
      K[i, j] = row0[(j - i) % 8]
  which matches both FIPS-197 K_AES (row0 = [1,0,0,0,1,1,1,1]) and Paper 1 K_44
  (row0 = [0,1,0,1,0,1,1,1], binary 01010111 = 87).
"""

from __future__ import annotations

import numpy as np

C_AES: int = 0x63  # 99 decimal = 01100011_2 -> LSB-first [1,1,0,0,0,1,1,0]


def make_circulant_matrix(row0_int: int) -> np.ndarray:
    """Create an 8x8 right-cyclic-shift circulant matrix from 8-bit integer `row0_int`.

    `row0_int` is interpreted MSB-to-LSB left-to-right matching Paper 1 & FIPS-197 notation:
        row0 = [(row0_int >> (7 - j)) & 1 for j in range(8)]
    Example:
        AES standard row0 = 0b10001111 (0x8F) -> [1,0,0,0,1,1,1,1]
        Paper 1 K_44 row0 = 0b01010111 (87)   -> [0,1,0,1,0,1,1,1]
    """
    row0 = np.array([(row0_int >> (7 - j)) & 1 for j in range(8)], dtype=np.uint8)
    K = np.zeros((8, 8), dtype=np.uint8)
    for i in range(8):
        K[i] = np.roll(row0, i)
    return K


# Standard reference matrices
K_AES: np.ndarray = make_circulant_matrix(0b10001111)  # FIPS-197 Section 5.1.1
K_44: np.ndarray = make_circulant_matrix(0b01010111)   # Alamsyah et al. (2025) S-box44


def det_gf2(K: np.ndarray) -> int:
    """Compute determinant of an 8x8 binary matrix over GF(2) (returns 0 or 1)."""
    # Convert rows to 8-bit integers for fast Gaussian elimination
    rows = [0] * 8
    for i in range(8):
        val = 0
        for j in range(8):
            if K[i, j] & 1:
                val |= 1 << j
        rows[i] = val

    rank = 0
    for col in range(8):
        bit = 1 << col
        pivot = -1
        for r in range(rank, 8):
            if rows[r] & bit:
                pivot = r
                break
        if pivot == -1:
            return 0
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        piv_val = rows[rank]
        for r in range(rank + 1, 8):
            if rows[r] & bit:
                rows[r] ^= piv_val
        rank += 1
    return 1


def is_invertible_gf2(K: np.ndarray) -> bool:
    """Return True iff 8x8 binary matrix K is invertible over GF(2) (i.e. K in GL(8,2))."""
    return det_gf2(K) == 1


def inv_matrix_gf2(K: np.ndarray) -> np.ndarray:
    """Compute the exact inverse K^{-1} over GF(2) via Gauss-Jordan elimination."""
    M = np.array(K, dtype=np.uint8) & 1
    if M.shape != (8, 8):
        raise ValueError(f"Expected (8, 8) matrix, got {M.shape}")
    inv = np.eye(8, dtype=np.uint8)

    for col in range(8):
        pivot = -1
        for r in range(col, 8):
            if M[r, col]:
                pivot = r
                break
        if pivot == -1:
            raise ValueError("Matrix is singular over GF(2) and has no inverse.")
        if pivot != col:
            M[[col, pivot]] = M[[pivot, col]]
            inv[[col, pivot]] = inv[[pivot, col]]
        for r in range(8):
            if r != col and M[r, col]:
                M[r] ^= M[col]
                inv[r] ^= inv[col]
    return inv


def get_all_invertible_circulant_matrices() -> list[tuple[int, np.ndarray]]:
    """Return all 128 invertible 8x8 circulant matrices over GF(2).

    An 8x8 circulant matrix over GF(2) is invertible iff its first row has odd Hamming weight.
    Returned as list of (row0_int, K) sorted by row0_int in ascending order.
    Note: 1-based index 44 (list index 43) is row0_int = 87 = 0b01010111 (Paper 1 K_44).
    """
    result: list[tuple[int, np.ndarray]] = []
    for row0_int in range(256):
        if bin(row0_int).count("1") % 2 == 1:
            result.append((row0_int, make_circulant_matrix(row0_int)))
    return result


def _row_ints_to_matrix(row_ints: list[int]) -> np.ndarray:
    """Convert 8 row bitmasks (bit j = col j) into an (8, 8) uint8 matrix."""
    K = np.empty((8, 8), dtype=np.uint8)
    for i, r in enumerate(row_ints):
        for j in range(8):
            K[i, j] = (r >> j) & 1
    return K


def sample_gl8_matrix(rng: np.random.Generator) -> np.ndarray:
    """Sample a single matrix K uniformly at random from GL(8, 2).

    Method: Pick 8 rows sequentially; each row r is rejected if it lies in the GF(2)-span
    of rows 0..r-1 (checked in O(8) via an incremental echelon basis).
    Since each step samples uniformly from the remaining (256 - 2^r) independent vectors,
    the joint distribution is mathematically exact Uniform(GL(8, 2)).
    Expected draws per matrix: sum_{r=0..7} 256 / (256 - 2^r) ~= 9.6 bytes.
    """
    basis = [0] * 8  # basis[b] holds basis vector whose highest set bit is b, or 0
    rows: list[int] = []
    while len(rows) < 8:
        cand = int(rng.integers(1, 256))
        v = cand
        # Reduce v against current basis
        while v:
            msb = v.bit_length() - 1
            if basis[msb]:
                v ^= basis[msb]
            else:
                basis[msb] = v
                rows.append(cand)
                break
    return _row_ints_to_matrix(rows)


def sample_gl8_batch(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample `n` matrices uniformly and independently from GL(8, 2).

    Returns uint8 array of shape (n, 8, 8).
    """
    # Pre-generate random uint8 buffer (avg ~9.6 bytes per matrix -> 16*n is plenty)
    out = np.empty((n, 8, 8), dtype=np.uint8)
    buf = rng.integers(1, 256, size=max(n * 16, 256), dtype=np.uint8)
    idx = 0
    buf_len = len(buf)
    shifts = np.arange(8, dtype=np.uint8)

    row_ints = np.empty((n, 8), dtype=np.uint8)
    for m in range(n):
        basis = [0] * 8
        count = 0
        while count < 8:
            if idx >= buf_len:
                buf = rng.integers(1, 256, size=max((n - m) * 16, 256), dtype=np.uint8)
                idx = 0
                buf_len = len(buf)
            cand = int(buf[idx])
            idx += 1
            v = cand
            while v:
                msb = v.bit_length() - 1
                b_val = basis[msb]
                if b_val:
                    v ^= b_val
                else:
                    basis[msb] = v
                    row_ints[m, count] = cand
                    count += 1
                    break

    # Vectorized unpack of (n, 8) uint8 into (n, 8, 8) bit array
    out = ((row_ints[:, :, None] >> shifts[None, None, :]) & 1).astype(np.uint8)
    return out


def matrix_to_uint64(K: np.ndarray) -> np.uint64:
    """Pack an (8, 8) binary matrix into a unique uint64 key (row i, col j -> bit 8*i + j)."""
    val = 0
    for i in range(8):
        row_byte = 0
        for j in range(8):
            if K[i, j] & 1:
                row_byte |= 1 << j
        val |= row_byte << (8 * i)
    return np.uint64(val)


def canonicalize_matrix_rows(K: np.ndarray) -> np.ndarray:
    """Return row-canonicalized copy of K by sorting its 8 rows by their 8-bit integer value.

    Because permuting the rows of K only permutes the output bit positions of S(x),
    all SAC and BIC-SAC summary statistics (and loss_score) are 100% invariant to
    row permutations (8! = 40,320 matrices collapse to 1 canonical representative).
    """
    K_u8 = np.asarray(K, dtype=np.uint8) & 1
    row_vals = np.zeros(8, dtype=np.uint8)
    for i in range(8):
        val = 0
        for j in range(8):
            if K_u8[i, j]:
                val |= 1 << j
        row_vals[i] = val
    order = np.argsort(row_vals, kind="mergesort")
    return K_u8[order].copy()


def matrix_to_canonical_uint64(K: np.ndarray) -> np.uint64:
    """Pack the row-canonicalized representative of K into a uint64 key."""
    return matrix_to_uint64(canonicalize_matrix_rows(K))


def uint64_to_matrix(val: int | np.uint64) -> np.ndarray:
    """Unpack a uint64 key back into its (8, 8) binary uint8 matrix."""
    v = int(val)
    K = np.empty((8, 8), dtype=np.uint8)
    for i in range(8):
        row_byte = (v >> (8 * i)) & 0xFF
        for j in range(8):
            K[i, j] = (row_byte >> j) & 1
    return K


def apply_elementary_row_op(
    K: np.ndarray,
    rng: np.random.Generator,
    n_ops: int = 1,
) -> np.ndarray:
    """Apply `n_ops` random elementary row operations (row swap or row XOR) to K.

    Elementary row operations preserve det(K) mod 2 == 1, so the result is guaranteed
    to remain inside GL(8, 2). Useful for local neighborhood exploration around strong K.
    """
    M = np.array(K, dtype=np.uint8, copy=True) & 1
    for _ in range(n_ops):
        i, j = rng.choice(8, size=2, replace=False)
        if rng.random() < 0.25:
            # Row swap
            M[[i, j]] = M[[j, i]]
        else:
            # Row addition: R_i <- R_i XOR R_j
            M[i] ^= M[j]
    return M
