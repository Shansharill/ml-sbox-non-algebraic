"""Comprehensive unit tests for Percobaan 2 (Non-Algebraic Bijective S-box + ML)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.crypto import (
    AES128CustomSBox,
    apply_post_affine,
    audit_all_256_polynomials,
    build_feistel_sbox,
    build_inv_sbox,
    build_misty_sbox,
    build_spn3_sbox,
    evaluate_sbox_full,
    gen_chaos_logistic_sbox,
    gen_random_permutation,
    get_aes_sbox,
    is_balanced,
    is_bijective,
    optimize_constant_c_arbitrary,
    sample_gl8_matrix,
    sample_optimal_4bit_pool,
)
from src.crypto.swap_engine import (
    A_IDX,
    B_IDX,
    S_IN,
    S_OUT,
    apply_swap_numba,
    build_ddt_numba,
    eval_swap_delta_numba,
    fwht_table_numba,
    make_ddt_lut,
    make_whs_lut,
    total_cost_numba,
)
from src.ml.deep_ml_search import extract_mlp_weights, mlp_score_batch_numba
from src.ml.swap_features import FEATURE_NAMES_ALL

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"


def test_audit_all_256_polynomials_invariants() -> None:
    res = audit_all_256_polynomials()
    assert res["total_polynomials"] == 256
    assert res["irreducible_count"] == 30
    assert res["reducible_count"] == 226
    assert res["true_inverse"]["irreducible_bijective"] == 30
    assert res["true_inverse"]["reducible_bijective"] == 0
    assert res["pow254_shortcut"]["irreducible_bijective"] == 30
    assert res["pow254_shortcut"]["reducible_bijective"] == 62
    assert res["pow254_shortcut"]["reducible_max_nl"] == 64
    assert res["pow254_shortcut"]["reducible_min_du"] == 64


def test_all_six_non_polynomial_generators_bijective_and_balanced() -> None:
    rng = np.random.default_rng(123)
    opt4 = sample_optimal_4bit_pool(pool_size=16, seed=123)
    samples = [
        gen_random_permutation(rng),
        gen_chaos_logistic_sbox(rng),
        build_feistel_sbox([opt4[0], opt4[1], opt4[2]]),
        build_feistel_sbox([opt4[0], opt4[1], opt4[2], opt4[3]]),
        build_misty_sbox([opt4[0], opt4[1], opt4[2]]),
        build_spn3_sbox(opt4[:6], sample_gl8_matrix(rng), sample_gl8_matrix(rng)),
    ]
    for sb in samples:
        assert is_bijective(sb)
        assert is_balanced(sb)


def test_incremental_whs_ddt_matches_exact_recomputation() -> None:
    rng = np.random.default_rng(7)
    sb = rng.permutation(256).astype(np.uint8)
    W = fwht_table_numba(sb, S_OUT)
    D = build_ddt_numba(sb)
    lut_w = make_whs_lut()
    lut_d = make_ddt_lut(w_du=120.0)
    cw0, cd0 = total_cost_numba(W, D, lut_w, lut_d)

    for _ in range(15):
        x1 = int(rng.integers(0, 256))
        x2 = int(rng.integers(0, 255))
        if x2 >= x1:
            x2 += 1
        dc_w, dc_d = eval_swap_delta_numba(sb, W, D, x1, x2, lut_w, lut_d, S_OUT, S_IN, B_IDX, A_IDX)
        apply_swap_numba(sb, W, D, x1, x2, S_OUT, S_IN, B_IDX, A_IDX)

        W_ref = fwht_table_numba(sb, S_OUT)
        D_ref = build_ddt_numba(sb)
        assert np.array_equal(W, W_ref)
        assert np.array_equal(D, D_ref)

        cw1, cd1 = total_cost_numba(W_ref, D_ref, lut_w, lut_d)
        assert np.isclose(cw0 + dc_w, cw1, rtol=1e-9, atol=1e-6)
        assert np.isclose(cd0 + dc_d, cd1, rtol=1e-9, atol=1e-6)
        cw0, cd0 = cw1, cd1


def test_post_affine_preserves_non_algebraic_invariants() -> None:
    rng = np.random.default_rng(99)
    core = rng.permutation(256).astype(np.uint8)
    K = sample_gl8_matrix(rng)
    transformed = apply_post_affine(core, K, c=0)
    c_opt = optimize_constant_c_arbitrary(transformed)
    sb_final = c_opt["sbox"]

    m_core = evaluate_sbox_full(core)
    m_fin = evaluate_sbox_full(sb_final)
    assert m_fin["is_bijective"] and m_fin["is_balanced"]
    assert m_fin["nl"] == m_core["nl"]
    assert m_fin["du"] == m_core["du"]
    assert np.isclose(m_fin["lap"], m_core["lap"])
    assert np.isclose(m_fin["dap"], m_core["dap"])
    assert m_fin["algebraic_degree_min"] == m_core["algebraic_degree_min"]


def test_numba_mlp_parity_and_final_sbox_artifacts() -> None:
    bundle = joblib.load(ARTIFACTS / "best_swap_selector.joblib")
    df = pd.read_parquet(ARTIFACTS / "swap_dataset.parquet")
    # Verify strict GroupSplit anti-leakage (zero overlap of traj_id across train/val/test)
    tr_ids = set(df[df["split"] == "train"]["traj_id"].unique())
    va_ids = set(df[df["split"] == "val"]["traj_id"].unique())
    te_ids = set(df[df["split"] == "test"]["traj_id"].unique())
    assert tr_ids.isdisjoint(va_ids) and tr_ids.isdisjoint(te_ids) and va_ids.isdisjoint(te_ids)

    # Verify Numba MLP matches scikit-learn MLP
    weights = extract_mlp_weights(bundle["model"], task=bundle["task"])
    X_chk = df[FEATURE_NAMES_ALL].iloc[:128].to_numpy(dtype=np.float32)
    sk_pred = (-bundle["model"].predict(X_chk)).astype(np.float32)
    nb_pred = mlp_score_batch_numba(
        X_chk,
        weights["mean"], weights["scale"],
        weights["W1"], weights["b1"],
        weights["W2"], weights["b2"],
        weights["W3"], weights["b3"],
    )
    assert float(np.max(np.abs(sk_pred - nb_pred))) < 1e-4

    # Verify final S-boxes & AES-128 CBC lossless roundtrip + NIST FIPS-197 Appendix B test vector
    with open(ARTIFACTS / "final_sboxes.json", "r", encoding="utf-8") as f:
        final_sboxes = json.load(f)

    # NIST FIPS-197 Appendix B check
    nist_key = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
    nist_pt = bytes.fromhex("3243f6a8885a308d313198a2e0370734")
    nist_ct = bytes.fromhex("3925841d02dc09fbdc118597196a0b32")
    aes_std = AES128CustomSBox(nist_key, get_aes_sbox())
    assert aes_std.encrypt_block(nist_pt) == nist_ct
    assert aes_std.decrypt_block(nist_ct) == nist_pt

    for key in ["proposed_non_alg_pure", "proposed_non_alg_polished"]:
        entry = final_sboxes[key]
        sb = np.array(entry["sbox"], dtype=np.uint8)
        inv_sb = np.array(entry["inv_sbox"], dtype=np.uint8)
        assert is_bijective(sb) and is_balanced(sb)
        assert np.array_equal(inv_sb, build_inv_sbox(sb))
        assert entry["metrics"]["fixed_points"] == 0
        assert entry["metrics"]["opposite_fixed_points"] == 0
        assert entry["metrics"]["nl"] >= 104

        # AES-128 CBC roundtrip verification using explicit InvSubBytes
        cipher = AES128CustomSBox(nist_key, sb, inv_sb)
        iv = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
        msg = b"Verifikasi S-box Non-Aljabar ML pada AES-128 CBC!"
        ct = cipher.encrypt_cbc(msg, iv)
        assert cipher.decrypt_cbc(ct, iv) == msg
        assert ct != aes_std.encrypt_cbc(msg, iv)
