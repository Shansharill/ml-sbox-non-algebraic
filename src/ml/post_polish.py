"""Post-Affine Matrix Polish (K in GL(8,2)) + Exact Constant C Optimization for arbitrary bijective S-boxes.

Because S'(x) = (K * f(x) + c) mod 2 with K in GL(8,2) is an invertible linear output transform:
- Bijectivity, Balance, NL, LAP, DU, DAP, and Algebraic Degree remain 100% INVARIANT.
- SAC (mean, std, max_dev), BIC-SAC, BIC-NL, Fixed Points, Opposite Fixed Points, and Cycle Structure
  are dramatically improved without altering the non-algebraic core's security invariants.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..crypto.affine import det_gf2, matrix_to_uint64, sample_gl8_batch
from ..crypto.non_algebraic_generators import apply_post_affine, optimize_constant_c_arbitrary
from ..crypto.sbox_metrics import (
    compute_bic_nl,
    evaluate_sbox_fast,
    evaluate_sbox_full,
)


def mutate_gl8_row_op(K: np.ndarray, rng: np.random.Generator, n_ops: int = 1) -> np.ndarray:
    """Apply `n_ops` elementary row additions (row_i ^= row_j, i != j) preserving det(K) == 1 mod 2."""
    M = K.copy()
    for _ in range(n_ops):
        i = int(rng.integers(0, 8))
        j = int(rng.integers(0, 7))
        if j >= i:
            j += 1
        M[i] ^= M[j]
    return M


def polish_sbox_affine_and_c(
    core_sbox: np.ndarray,
    n_global: int = 4000,
    n_local_rounds: int = 5,
    n_neighbors_per_round: int = 1000,
    top_seeds: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """Optimize (K in GL(8,2), C in [0..255]) on top of an arbitrary non-algebraic bijective `core_sbox`.

    Returns dict containing:
    - pure_c_opt: core_sbox ^ C_best (no matrix K, pure non-affine version for transparent comparison)
    - polished: (K_best * core_sbox) ^ C_best with full cryptographic audit & history
    """
    rng = np.random.default_rng(seed)
    core = np.asarray(core_sbox, dtype=np.uint8)
    core_full = evaluate_sbox_full(core)

    # 1. Pure version (K = Identity, exact optimal C only)
    pure_c = optimize_constant_c_arbitrary(core)
    pure_full = evaluate_sbox_full(pure_c["sbox"])

    # 2. Global uniform search in GL(8,2)
    Ks_global = sample_gl8_batch(n_global, rng)
    seen_keys: set[int] = set()
    candidates: list[tuple[float, np.ndarray]] = []

    for idx in range(n_global):
        K = Ks_global[idx]
        key = int(matrix_to_uint64(K))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        cand_sb = apply_post_affine(core, K, c=0)
        fast = evaluate_sbox_fast(cand_sb)
        candidates.append((fast["loss_score"], K))

    candidates.sort(key=lambda t: t[0])
    best_global_loss = candidates[0][0]
    elite = candidates[:top_seeds]
    round_history = [{"round": 0, "stage": "global_gl8", "evals": len(candidates), "best_loss": round(best_global_loss, 6)}]

    # 3. Local neighborhood refinement via elementary row operations in GL(8,2)
    for r in range(1, n_local_rounds + 1):
        new_cands: list[tuple[float, np.ndarray]] = []
        for _ in range(n_neighbors_per_round):
            parent_K = elite[int(rng.integers(0, len(elite)))][1]
            n_ops = 1 if rng.random() < 0.7 else 2
            child_K = mutate_gl8_row_op(parent_K, rng, n_ops=n_ops)
            key = int(matrix_to_uint64(child_K))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            cand_sb = apply_post_affine(core, child_K, c=0)
            fast = evaluate_sbox_fast(cand_sb)
            new_cands.append((fast["loss_score"], child_K))

        pool = elite + new_cands
        pool.sort(key=lambda t: t[0])
        elite = pool[:top_seeds]
        round_history.append(
            {
                "round": r,
                "stage": "local_row_ops",
                "evals": len(new_cands),
                "best_loss": round(float(elite[0][0]), 6),
            }
        )

    # 4. Among top-15 elite K matrices, pick one maximizing BIC-NL & minimizing loss_score + valid FP=OFP=0
    best_final = None
    best_rank = None
    for loss_val, K in elite[:15]:
        assert det_gf2(K) == 1
        base_sb = apply_post_affine(core, K, c=0)
        bic_nl = compute_bic_nl(base_sb)["min"]
        c_opt = optimize_constant_c_arbitrary(base_sb)
        if c_opt["fixed_points"] != 0 or c_opt["opposite_fixed_points"] != 0:
            continue
        # Rank: prioritize high BIC-NL (if >= core NL) and lowest SAC loss_score!
        # Since NL is invariant, prefer low loss_score with strong BIC-NL and long min cycle
        rank = (round(loss_val, 6) - 0.0005 * (bic_nl - 100), -c_opt["min_cycle"])
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_final = (K, c_opt)

    if best_final is None:
        K0 = elite[0][1]
        best_final = (K0, optimize_constant_c_arbitrary(apply_post_affine(core, K0, c=0)))

    best_K, best_c_opt = best_final
    polished_full = evaluate_sbox_full(best_c_opt["sbox"])

    # Strict cryptographic invariance checks!
    assert polished_full["is_bijective"] and polished_full["is_balanced"]
    assert polished_full["nl"] == core_full["nl"], "Post-affine must preserve NL exactly!"
    assert polished_full["du"] == core_full["du"], "Post-affine must preserve DU exactly!"
    assert polished_full["algebraic_degree_min"] == core_full["algebraic_degree_min"], "Post-affine must preserve Deg!"

    return {
        "core_metrics": core_full,
        "pure_c_opt": {
            "c_int": int(pure_c["c"]),
            "c_hex": pure_c["c_hex"],
            "num_valid_c": int(pure_c["num_valid_c"]),
            "sbox": pure_c["sbox"],
            "metrics": pure_full,
        },
        "polished": {
            "K": best_K,
            "c_int": int(best_c_opt["c"]),
            "c_hex": best_c_opt["c_hex"],
            "num_valid_c": int(best_c_opt["num_valid_c"]),
            "sbox": best_c_opt["sbox"],
            "metrics": polished_full,
        },
        "round_history": round_history,
        "total_k_evaluated": len(seen_keys),
    }
