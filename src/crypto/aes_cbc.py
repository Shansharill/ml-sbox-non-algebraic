"""AES-128 CBC implementation supporting custom S-boxes, plus text & image security metrics.

Verified against:
- NIST FIPS-197 Appendix B (AES-128 Cipher Example)
- NIST FIPS-197 Appendix C.1 (AES-128 Known Answer Test)
- NIST SP 800-38A Appendix F.2.1 (CBC-AES128.Encrypt)

Uses GF(2^8) multiplication lookup tables + per-cipher fast tables for responsive
image encryption in pure Python/NumPy without external crypto dependencies.
"""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any

import numpy as np

from .sbox_builder import build_inv_sbox, get_aes_sbox

# Standard AES round constants (FIPS-197 Section 5.2)
_RCON: tuple[int, ...] = (0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36)


def _xtime(a: int) -> int:
    return ((a << 1) ^ 0x1B) & 0xFF if (a & 0x80) else (a << 1) & 0xFF


def _gf_mul_aes(a: int, b: int) -> int:
    res = 0
    x, y = a & 0xFF, b & 0xFF
    while y:
        if y & 1:
            res ^= x
        x = _xtime(x)
        y >>= 1
    return res


# Precomputed GF(2^8) multiplication lookup tables for MixColumns & InvMixColumns
_MUL2 = tuple(_gf_mul_aes(i, 2) for i in range(256))
_MUL3 = tuple(_gf_mul_aes(i, 3) for i in range(256))
_MUL9 = tuple(_gf_mul_aes(i, 9) for i in range(256))
_MUL11 = tuple(_gf_mul_aes(i, 11) for i in range(256))
_MUL13 = tuple(_gf_mul_aes(i, 13) for i in range(256))
_MUL14 = tuple(_gf_mul_aes(i, 14) for i in range(256))
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def derive_aes128_key(key_input: str | bytes) -> bytes:
    """Convert raw 16-byte key, 32-char hex string, or arbitrary passphrase into a 16-byte AES-128 key."""
    if isinstance(key_input, (bytes, bytearray)):
        if len(key_input) == 16:
            return bytes(key_input)
        return hashlib.sha256(bytes(key_input)).digest()[:16]
    s = key_input.strip()
    if len(s) == 32:
        try:
            return bytes.fromhex(s)
        except ValueError:
            pass
    return hashlib.sha256(s.encode("utf-8")).digest()[:16]


def pkcs7_pad(data: bytes, block_size: int = 16) -> bytes:
    pad_len = block_size - (len(data) % block_size)
    return data + bytes([pad_len] * pad_len)


def pkcs7_unpad(data: bytes, block_size: int = 16) -> bytes:
    if not data or len(data) % block_size != 0:
        raise ValueError("Invalid padded data length.")
    pad_len = data[-1]
    if pad_len < 1 or pad_len > block_size:
        raise ValueError("Invalid PKCS#7 padding byte.")
    if data[-pad_len:] != bytes([pad_len] * pad_len):
        raise ValueError("Corrupted PKCS#7 padding.")
    return data[:-pad_len]


class AES128CustomSBox:
    """AES-128 block cipher (10 rounds) parameterized by any bijective 8-bit S-box.

    Uses standard AES MixColumns/InvMixColumns and Key Expansion using the supplied S-box,
    and precomputes 32-bit T-tables for fast encryption while explicitly using `inv_sbox`
    in decryption (InvSubBytes) to guarantee bijective round-trip verification.
    """

    def __init__(self, key: bytes, sbox: np.ndarray | list[int] | None = None, inv_sbox: np.ndarray | list[int] | None = None):
        if len(key) != 16:
            raise ValueError(f"AES-128 requires a 16-byte key, got {len(key)} bytes.")
        sb = get_aes_sbox() if sbox is None else np.asarray(sbox, dtype=np.uint8)
        inv_sb = build_inv_sbox(sb) if inv_sbox is None else np.asarray(inv_sbox, dtype=np.uint8)

        self.sbox: tuple[int, ...] = tuple(int(x) for x in sb)
        self.inv_sbox: tuple[int, ...] = tuple(int(x) for x in inv_sb)
        self._build_tables()
        self.round_keys: list[tuple[int, int, int, int]] = self._expand_key(key)
        self.dec_round_keys: list[tuple[int, int, int, int]] = self._build_dec_round_keys()

    def _build_tables(self) -> None:
        sb = self.sbox
        isb = self.inv_sbox
        m2, m3 = _MUL2, _MUL3
        m9, m11, m13, m14 = _MUL9, _MUL11, _MUL13, _MUL14

        # Forward T-tables combining SubBytes + MixColumns into 32-bit words
        t0, t1, t2, t3 = [], [], [], []
        td0, td1, td2, td3 = [], [], [], []
        for x in range(256):
            s = sb[x]
            s2, s3 = m2[s], m3[s]
            t0.append((s2 << 24) | (s << 16) | (s << 8) | s3)
            t1.append((s3 << 24) | (s2 << 16) | (s << 8) | s)
            t2.append((s << 24) | (s3 << 16) | (s2 << 8) | s)
            t3.append((s << 24) | (s << 16) | (s3 << 8) | s2)

            # Equivalent inverse T-tables combining InvSubBytes + InvMixColumns
            iv = isb[x]
            i9, i11, i13, i14 = m9[iv], m11[iv], m13[iv], m14[iv]
            td0.append((i14 << 24) | (i9 << 16) | (i13 << 8) | i11)
            td1.append((i11 << 24) | (i14 << 16) | (i9 << 8) | i13)
            td2.append((i13 << 24) | (i11 << 16) | (i14 << 8) | i9)
            td3.append((i9 << 24) | (i13 << 16) | (i11 << 8) | i14)

        self._t0, self._t1, self._t2, self._t3 = tuple(t0), tuple(t1), tuple(t2), tuple(t3)
        self._td0, self._td1, self._td2, self._td3 = tuple(td0), tuple(td1), tuple(td2), tuple(td3)

    def _expand_key(self, key: bytes) -> list[tuple[int, int, int, int]]:
        sb = self.sbox
        w = [int.from_bytes(key[i : i + 4], "big") for i in range(0, 16, 4)]
        for i in range(4, 44):
            temp = w[i - 1]
            if i % 4 == 0:
                # RotWord + SubWord + Rcon
                b0 = sb[(temp >> 16) & 0xFF] ^ _RCON[i // 4]
                b1 = sb[(temp >> 8) & 0xFF]
                b2 = sb[temp & 0xFF]
                b3 = sb[(temp >> 24) & 0xFF]
                temp = (b0 << 24) | (b1 << 16) | (b2 << 8) | b3
            w.append(w[i - 4] ^ temp)
        return [(w[4 * r], w[4 * r + 1], w[4 * r + 2], w[4 * r + 3]) for r in range(11)]

    @staticmethod
    def _inv_mix_word(word: int) -> int:
        b0 = (word >> 24) & 0xFF
        b1 = (word >> 16) & 0xFF
        b2 = (word >> 8) & 0xFF
        b3 = word & 0xFF
        c0 = _MUL14[b0] ^ _MUL11[b1] ^ _MUL13[b2] ^ _MUL9[b3]
        c1 = _MUL9[b0] ^ _MUL14[b1] ^ _MUL11[b2] ^ _MUL13[b3]
        c2 = _MUL13[b0] ^ _MUL9[b1] ^ _MUL14[b2] ^ _MUL11[b3]
        c3 = _MUL11[b0] ^ _MUL13[b1] ^ _MUL9[b2] ^ _MUL14[b3]
        return (c0 << 24) | (c1 << 16) | (c2 << 8) | c3

    def _build_dec_round_keys(self) -> list[tuple[int, int, int, int]]:
        # Equivalent Inverse Cipher key schedule (FIPS-197 Section 5.3.5)
        rk = self.round_keys
        dk = [rk[10]]
        for r in range(9, 0, -1):
            k0, k1, k2, k3 = rk[r]
            dk.append(
                (
                    self._inv_mix_word(k0),
                    self._inv_mix_word(k1),
                    self._inv_mix_word(k2),
                    self._inv_mix_word(k3),
                )
            )
        dk.append(rk[0])
        return dk

    def encrypt_block(self, block: bytes) -> bytes:
        """Encrypt a single 16-byte block using AES-128 (10 rounds)."""
        rk = self.round_keys
        t0, t1, t2, t3 = self._t0, self._t1, self._t2, self._t3
        sb = self.sbox

        s0 = int.from_bytes(block[0:4], "big") ^ rk[0][0]
        s1 = int.from_bytes(block[4:8], "big") ^ rk[0][1]
        s2 = int.from_bytes(block[8:12], "big") ^ rk[0][2]
        s3 = int.from_bytes(block[12:16], "big") ^ rk[0][3]

        for r in range(1, 10):
            k0, k1, k2, k3 = rk[r]
            n0 = t0[s0 >> 24] ^ t1[(s1 >> 16) & 0xFF] ^ t2[(s2 >> 8) & 0xFF] ^ t3[s3 & 0xFF] ^ k0
            n1 = t0[s1 >> 24] ^ t1[(s2 >> 16) & 0xFF] ^ t2[(s3 >> 8) & 0xFF] ^ t3[s0 & 0xFF] ^ k1
            n2 = t0[s2 >> 24] ^ t1[(s3 >> 16) & 0xFF] ^ t2[(s0 >> 8) & 0xFF] ^ t3[s1 & 0xFF] ^ k2
            n3 = t0[s3 >> 24] ^ t1[(s0 >> 16) & 0xFF] ^ t2[(s1 >> 8) & 0xFF] ^ t3[s2 & 0xFF] ^ k3
            s0, s1, s2, s3 = n0, n1, n2, n3

        # Final round (SubBytes + ShiftRows + AddRoundKey, no MixColumns)
        k0, k1, k2, k3 = rk[10]
        o0 = ((sb[s0 >> 24] << 24) | (sb[(s1 >> 16) & 0xFF] << 16) | (sb[(s2 >> 8) & 0xFF] << 8) | sb[s3 & 0xFF]) ^ k0
        o1 = ((sb[s1 >> 24] << 24) | (sb[(s2 >> 16) & 0xFF] << 16) | (sb[(s3 >> 8) & 0xFF] << 8) | sb[s0 & 0xFF]) ^ k1
        o2 = ((sb[s2 >> 24] << 24) | (sb[(s3 >> 16) & 0xFF] << 16) | (sb[(s0 >> 8) & 0xFF] << 8) | sb[s1 & 0xFF]) ^ k2
        o3 = ((sb[s3 >> 24] << 24) | (sb[(s0 >> 16) & 0xFF] << 16) | (sb[(s1 >> 8) & 0xFF] << 8) | sb[s2 & 0xFF]) ^ k3
        return o0.to_bytes(4, "big") + o1.to_bytes(4, "big") + o2.to_bytes(4, "big") + o3.to_bytes(4, "big")

    def decrypt_block(self, block: bytes) -> bytes:
        """Decrypt a single 16-byte block using AES-128 Equivalent Inverse Cipher (InvSubBytes)."""
        dk = self.dec_round_keys
        td0, td1, td2, td3 = self._td0, self._td1, self._td2, self._td3
        isb = self.inv_sbox

        s0 = int.from_bytes(block[0:4], "big") ^ dk[0][0]
        s1 = int.from_bytes(block[4:8], "big") ^ dk[0][1]
        s2 = int.from_bytes(block[8:12], "big") ^ dk[0][2]
        s3 = int.from_bytes(block[12:16], "big") ^ dk[0][3]

        for r in range(1, 10):
            k0, k1, k2, k3 = dk[r]
            n0 = td0[s0 >> 24] ^ td1[(s3 >> 16) & 0xFF] ^ td2[(s2 >> 8) & 0xFF] ^ td3[s1 & 0xFF] ^ k0
            n1 = td0[s1 >> 24] ^ td1[(s0 >> 16) & 0xFF] ^ td2[(s3 >> 8) & 0xFF] ^ td3[s2 & 0xFF] ^ k1
            n2 = td0[s2 >> 24] ^ td1[(s1 >> 16) & 0xFF] ^ td2[(s0 >> 8) & 0xFF] ^ td3[s3 & 0xFF] ^ k2
            n3 = td0[s3 >> 24] ^ td1[(s2 >> 16) & 0xFF] ^ td2[(s1 >> 8) & 0xFF] ^ td3[s0 & 0xFF] ^ k3
            s0, s1, s2, s3 = n0, n1, n2, n3

        # Final inverse round (InvSubBytes + InvShiftRows + AddRoundKey)
        k0, k1, k2, k3 = dk[10]
        o0 = ((isb[s0 >> 24] << 24) | (isb[(s3 >> 16) & 0xFF] << 16) | (isb[(s2 >> 8) & 0xFF] << 8) | isb[s1 & 0xFF]) ^ k0
        o1 = ((isb[s1 >> 24] << 24) | (isb[(s0 >> 16) & 0xFF] << 16) | (isb[(s3 >> 8) & 0xFF] << 8) | isb[s2 & 0xFF]) ^ k1
        o2 = ((isb[s2 >> 24] << 24) | (isb[(s1 >> 16) & 0xFF] << 16) | (isb[(s0 >> 8) & 0xFF] << 8) | isb[s3 & 0xFF]) ^ k2
        o3 = ((isb[s3 >> 24] << 24) | (isb[(s2 >> 16) & 0xFF] << 16) | (isb[(s1 >> 8) & 0xFF] << 8) | isb[s0 & 0xFF]) ^ k3
        return o0.to_bytes(4, "big") + o1.to_bytes(4, "big") + o2.to_bytes(4, "big") + o3.to_bytes(4, "big")

    def encrypt_cbc(self, plaintext: bytes, iv: bytes, pad: bool = True) -> bytes:
        """Encrypt arbitrary byte stream in AES-128 CBC mode."""
        if len(iv) != 16:
            raise ValueError("IV must be exactly 16 bytes.")
        data = pkcs7_pad(plaintext) if pad else plaintext
        if len(data) % 16 != 0:
            raise ValueError("Unpadded plaintext length must be a multiple of 16 bytes.")

        # Fast inline word-level CBC loop
        rk = self.round_keys
        t0, t1, t2, t3 = self._t0, self._t1, self._t2, self._t3
        sb = self.sbox
        rk0 = rk[0]
        rk10 = rk[10]

        p0 = int.from_bytes(iv[0:4], "big")
        p1 = int.from_bytes(iv[4:8], "big")
        p2 = int.from_bytes(iv[8:12], "big")
        p3 = int.from_bytes(iv[12:16], "big")

        out = bytearray(len(data))
        mv = memoryview(data)
        for off in range(0, len(data), 16):
            s0 = int.from_bytes(mv[off : off + 4], "big") ^ p0 ^ rk0[0]
            s1 = int.from_bytes(mv[off + 4 : off + 8], "big") ^ p1 ^ rk0[1]
            s2 = int.from_bytes(mv[off + 8 : off + 12], "big") ^ p2 ^ rk0[2]
            s3 = int.from_bytes(mv[off + 12 : off + 16], "big") ^ p3 ^ rk0[3]

            for r in range(1, 10):
                k0, k1, k2, k3 = rk[r]
                n0 = t0[s0 >> 24] ^ t1[(s1 >> 16) & 0xFF] ^ t2[(s2 >> 8) & 0xFF] ^ t3[s3 & 0xFF] ^ k0
                n1 = t0[s1 >> 24] ^ t1[(s2 >> 16) & 0xFF] ^ t2[(s3 >> 8) & 0xFF] ^ t3[s0 & 0xFF] ^ k1
                n2 = t0[s2 >> 24] ^ t1[(s3 >> 16) & 0xFF] ^ t2[(s0 >> 8) & 0xFF] ^ t3[s1 & 0xFF] ^ k2
                n3 = t0[s3 >> 24] ^ t1[(s0 >> 16) & 0xFF] ^ t2[(s1 >> 8) & 0xFF] ^ t3[s2 & 0xFF] ^ k3
                s0, s1, s2, s3 = n0, n1, n2, n3

            p0 = ((sb[s0 >> 24] << 24) | (sb[(s1 >> 16) & 0xFF] << 16) | (sb[(s2 >> 8) & 0xFF] << 8) | sb[s3 & 0xFF]) ^ rk10[0]
            p1 = ((sb[s1 >> 24] << 24) | (sb[(s2 >> 16) & 0xFF] << 16) | (sb[(s3 >> 8) & 0xFF] << 8) | sb[s0 & 0xFF]) ^ rk10[1]
            p2 = ((sb[s2 >> 24] << 24) | (sb[(s3 >> 16) & 0xFF] << 16) | (sb[(s0 >> 8) & 0xFF] << 8) | sb[s1 & 0xFF]) ^ rk10[2]
            p3 = ((sb[s3 >> 24] << 24) | (sb[(s0 >> 16) & 0xFF] << 16) | (sb[(s1 >> 8) & 0xFF] << 8) | sb[s2 & 0xFF]) ^ rk10[3]

            out[off : off + 4] = p0.to_bytes(4, "big")
            out[off + 4 : off + 8] = p1.to_bytes(4, "big")
            out[off + 8 : off + 12] = p2.to_bytes(4, "big")
            out[off + 12 : off + 16] = p3.to_bytes(4, "big")

        return bytes(out)

    def decrypt_cbc(self, ciphertext: bytes, iv: bytes, unpad: bool = True) -> bytes:
        """Decrypt AES-128 CBC ciphertext using InvSubBytes."""
        if len(iv) != 16:
            raise ValueError("IV must be exactly 16 bytes.")
        if len(ciphertext) == 0 or len(ciphertext) % 16 != 0:
            raise ValueError("Ciphertext length must be a positive multiple of 16 bytes.")

        dk = self.dec_round_keys
        td0, td1, td2, td3 = self._td0, self._td1, self._td2, self._td3
        isb = self.inv_sbox
        dk0 = dk[0]
        dk10 = dk[10]

        prev0 = int.from_bytes(iv[0:4], "big")
        prev1 = int.from_bytes(iv[4:8], "big")
        prev2 = int.from_bytes(iv[8:12], "big")
        prev3 = int.from_bytes(iv[12:16], "big")

        out = bytearray(len(ciphertext))
        mv = memoryview(ciphertext)
        for off in range(0, len(ciphertext), 16):
            c0 = int.from_bytes(mv[off : off + 4], "big")
            c1 = int.from_bytes(mv[off + 4 : off + 8], "big")
            c2 = int.from_bytes(mv[off + 8 : off + 12], "big")
            c3 = int.from_bytes(mv[off + 12 : off + 16], "big")

            s0, s1, s2, s3 = c0 ^ dk0[0], c1 ^ dk0[1], c2 ^ dk0[2], c3 ^ dk0[3]
            for r in range(1, 10):
                k0, k1, k2, k3 = dk[r]
                n0 = td0[s0 >> 24] ^ td1[(s3 >> 16) & 0xFF] ^ td2[(s2 >> 8) & 0xFF] ^ td3[s1 & 0xFF] ^ k0
                n1 = td0[s1 >> 24] ^ td1[(s0 >> 16) & 0xFF] ^ td2[(s3 >> 8) & 0xFF] ^ td3[s2 & 0xFF] ^ k1
                n2 = td0[s2 >> 24] ^ td1[(s1 >> 16) & 0xFF] ^ td2[(s0 >> 8) & 0xFF] ^ td3[s3 & 0xFF] ^ k2
                n3 = td0[s3 >> 24] ^ td1[(s2 >> 16) & 0xFF] ^ td2[(s1 >> 8) & 0xFF] ^ td3[s0 & 0xFF] ^ k3
                s0, s1, s2, s3 = n0, n1, n2, n3

            o0 = ((isb[s0 >> 24] << 24) | (isb[(s3 >> 16) & 0xFF] << 16) | (isb[(s2 >> 8) & 0xFF] << 8) | isb[s1 & 0xFF]) ^ dk10[0] ^ prev0
            o1 = ((isb[s1 >> 24] << 24) | (isb[(s0 >> 16) & 0xFF] << 16) | (isb[(s3 >> 8) & 0xFF] << 8) | isb[s2 & 0xFF]) ^ dk10[1] ^ prev1
            o2 = ((isb[s2 >> 24] << 24) | (isb[(s1 >> 16) & 0xFF] << 16) | (isb[(s0 >> 8) & 0xFF] << 8) | isb[s3 & 0xFF]) ^ dk10[2] ^ prev2
            o3 = ((isb[s3 >> 24] << 24) | (isb[(s2 >> 16) & 0xFF] << 16) | (isb[(s1 >> 8) & 0xFF] << 8) | isb[s0 & 0xFF]) ^ dk10[3] ^ prev3

            out[off : off + 4] = o0.to_bytes(4, "big")
            out[off + 4 : off + 8] = o1.to_bytes(4, "big")
            out[off + 8 : off + 12] = o2.to_bytes(4, "big")
            out[off + 12 : off + 16] = o3.to_bytes(4, "big")
            prev0, prev1, prev2, prev3 = c0, c1, c2, c3

        raw = bytes(out)
        return pkcs7_unpad(raw) if unpad else raw


# ==============================================================================
# Text & Image Encryption Security Metrics (Fixes all Paper 2 blind spots!)
# ==============================================================================

def compute_bit_avalanche(ct1: bytes, ct2: bytes) -> dict:
    """Compute bit-level Avalanche Effect (%) between two equal-length ciphertexts."""
    a = np.frombuffer(ct1, dtype=np.uint8)
    b = np.frombuffer(ct2, dtype=np.uint8)
    if a.shape != b.shape:
        raise ValueError("Ciphertexts must have equal length for avalanche test.")
    diff_bits = int(_POPCOUNT_LUT[a ^ b].sum())
    total_bits = int(a.size * 8)
    return {
        "changed_bits": diff_bits,
        "total_bits": total_bits,
        "avalanche_pct": float(diff_bits / total_bits * 100.0) if total_bits > 0 else 0.0,
    }


def evaluate_text_encryption(
    plaintext: str,
    key: bytes,
    iv: bytes,
    sbox: np.ndarray | list[int],
    inv_sbox: np.ndarray | list[int] | None = None,
) -> dict:
    """Encrypt & decrypt text with AES-128 CBC and measure Plaintext & Key Avalanche Effects."""
    pt_bytes = plaintext.encode("utf-8")
    cipher = AES128CustomSBox(key, sbox=sbox, inv_sbox=inv_sbox)

    t0 = time.perf_counter()
    ct = cipher.encrypt_cbc(pt_bytes, iv, pad=True)
    enc_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    dec_bytes = cipher.decrypt_cbc(ct, iv, unpad=True)
    dec_ms = (time.perf_counter() - t1) * 1000.0

    # Plaintext Avalanche: flip 1 LSB in byte 0 of plaintext (or padded byte 0 if empty)
    pt_mod = bytearray(pt_bytes if len(pt_bytes) > 0 else b"\x00")
    pt_mod[0] ^= 0x01
    ct_pt_mod = cipher.encrypt_cbc(bytes(pt_mod), iv, pad=True)
    min_len = min(len(ct), len(ct_pt_mod))
    av_pt = compute_bit_avalanche(ct[:min_len], ct_pt_mod[:min_len])

    # Key Avalanche: flip 1 LSB in byte 0 of key
    key_mod = bytearray(key)
    key_mod[0] ^= 0x01
    cipher_key_mod = AES128CustomSBox(bytes(key_mod), sbox=sbox, inv_sbox=inv_sbox)
    ct_key_mod = cipher_key_mod.encrypt_cbc(pt_bytes, iv, pad=True)
    av_key = compute_bit_avalanche(ct, ct_key_mod)

    return {
        "ciphertext_hex": ct.hex(),
        "ciphertext_len_bytes": len(ct),
        "decrypted_text": dec_bytes.decode("utf-8"),
        "roundtrip_ok": dec_bytes == pt_bytes,
        "enc_ms": round(enc_ms, 3),
        "dec_ms": round(dec_ms, 3),
        "plaintext_avalanche": av_pt,
        "key_avalanche": av_key,
    }


def compute_image_entropy(img: np.ndarray) -> float:
    """Compute Shannon Information Entropy (in bits, ideal = 8.0) of uint8 image."""
    counts = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    probs = counts[counts > 0] / img.size
    return float(-np.sum(probs * np.log2(probs)))


def compute_histogram_chi_square(img: np.ndarray) -> dict:
    """Chi-square goodness-of-fit test for histogram uniformity (256 bins, df=255, alpha=0.05)."""
    counts = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    expected = img.size / 256.0
    chi2 = float(np.sum((counts - expected) ** 2 / expected))
    # Critical value for chi^2(df=255, alpha=0.05) = 293.2478
    crit_05 = 293.2478
    return {
        "chi2": chi2,
        "critical_05": crit_05,
        "pass_05": chi2 < crit_05,
        "histogram": counts.astype(int).tolist(),
    }


def compute_adjacent_pixel_correlation(img: np.ndarray, max_pairs: int = 5000, seed: int = 42) -> dict:
    """Compute Horizontal, Vertical, and Diagonal adjacent pixel correlations r_xy."""
    arr = img if img.ndim == 2 else img[:, :, 0]  # use grayscale or red channel cleanly
    arr_f = arr.astype(np.float64)
    h, w = arr_f.shape
    rng = np.random.default_rng(seed)

    def _corr(x: np.ndarray, y: np.ndarray) -> float:
        if x.size > max_pairs:
            idx = rng.choice(x.size, size=max_pairs, replace=False)
            x, y = x[idx], y[idx]
        sx, sy = x.std(), y.std()
        if sx < 1e-12 or sy < 1e-12:
            return 0.0
        return float(np.corrcoef(x, y)[0, 1])

    r_h = _corr(arr_f[:, :-1].ravel(), arr_f[:, 1:].ravel())
    r_v = _corr(arr_f[:-1, :].ravel(), arr_f[1:, :].ravel())
    r_d = _corr(arr_f[:-1, :-1].ravel(), arr_f[1:, 1:].ravel())
    return {
        "horizontal": r_h,
        "vertical": r_v,
        "diagonal": r_d,
        "mean_abs": float((abs(r_h) + abs(r_v) + abs(r_d)) / 3.0),
    }


def compute_npcr_uaci_wu2011(img1: np.ndarray, img2: np.ndarray, alpha: float = 0.05) -> dict:
    """Compute NPCR (%) and UACI (%) with Wu, Noonan, & Agaian (2011) statistical Pass/Fail tests."""
    a = np.asarray(img1, dtype=np.int32).ravel()
    b = np.asarray(img2, dtype=np.int32).ravel()
    if a.shape != b.shape:
        raise ValueError("Images must have identical shape for NPCR/UACI.")
    n = int(a.size)
    F = 255.0

    npcr = float(np.mean(a != b) * 100.0)
    uaci = float(np.mean(np.abs(a - b) / F) * 100.0)

    # Wu et al. (2011) theoretical thresholds (alpha=0.05 -> z_one=1.6448536, z_two=1.959964)
    z_one = 1.6448536269514722 if math.isclose(alpha, 0.05) else 2.3263478740408408
    z_two = 1.959963984540054 if math.isclose(alpha, 0.05) else 2.5758293035489004

    npcr_crit = float((F - z_one * math.sqrt(F / n)) / (F + 1.0) * 100.0)
    uaci_mu = (F + 2.0) / (3.0 * F + 3.0)
    uaci_sigma = math.sqrt(((F + 2.0) * (F * F + 2.0 * F + 3.0)) / (18.0 * ((F + 1.0) ** 2) * F * n))
    uaci_low = float((uaci_mu - z_two * uaci_sigma) * 100.0)
    uaci_high = float((uaci_mu + z_two * uaci_sigma) * 100.0)

    return {
        "npcr_pct": npcr,
        "npcr_crit_05": npcr_crit,
        "npcr_pass": npcr >= npcr_crit,
        "uaci_pct": uaci,
        "uaci_low_05": uaci_low,
        "uaci_high_05": uaci_high,
        "uaci_pass": uaci_low <= uaci <= uaci_high,
    }


def evaluate_image_encryption(
    img: np.ndarray,
    key: bytes,
    iv: bytes,
    sbox: np.ndarray | list[int],
    inv_sbox: np.ndarray | list[int] | None = None,
) -> dict[str, Any]:
    """Full AES-128 CBC image encryption/decryption benchmark (fixing all Paper 2 flaws).

    Requires image byte size to be a multiple of 16 (automatically true for 128x128, 256x256, etc.)
    or pads transparently while preserving exact lossless roundtrip verification (MSE = 0).
    """
    arr = np.asarray(img, dtype=np.uint8)
    raw_bytes = arr.tobytes()
    need_pad = (len(raw_bytes) % 16) != 0

    cipher = AES128CustomSBox(key, sbox=sbox, inv_sbox=inv_sbox)

    t0 = time.perf_counter()
    ct_bytes = cipher.encrypt_cbc(raw_bytes, iv, pad=need_pad)
    enc_ms = (time.perf_counter() - t0) * 1000.0

    cipher_img = np.frombuffer(ct_bytes[: len(raw_bytes)], dtype=np.uint8).reshape(arr.shape)

    # Decryption via InvSubBytes & lossless check (MSE = 0)
    t1 = time.perf_counter()
    dec_bytes = cipher.decrypt_cbc(ct_bytes, iv, unpad=need_pad)
    dec_ms = (time.perf_counter() - t1) * 1000.0
    dec_img = np.frombuffer(dec_bytes, dtype=np.uint8).reshape(arr.shape)

    mse = float(np.mean((arr.astype(np.float64) - dec_img.astype(np.float64)) ** 2))
    psnr = float("inf") if mse == 0.0 else float(10.0 * math.log10((255.0 ** 2) / mse))

    # Plaintext Sensitivity: flip 1 pixel at (0, 0) in block 0 (+1 mod 256), same Key & IV
    arr_pt_mod = arr.copy()
    arr_pt_mod.ravel()[0] = np.uint8((int(arr_pt_mod.ravel()[0]) + 1) % 256)
    ct_pt_mod = cipher.encrypt_cbc(arr_pt_mod.tobytes(), iv, pad=need_pad)
    cipher_img_pt_mod = np.frombuffer(ct_pt_mod[: len(raw_bytes)], dtype=np.uint8).reshape(arr.shape)
    pt_sens = compute_npcr_uaci_wu2011(cipher_img, cipher_img_pt_mod)

    # Key Sensitivity: flip 1 LSB of key, same Plainimage & IV
    key_mod = bytearray(key)
    key_mod[0] ^= 0x01
    cipher_k = AES128CustomSBox(bytes(key_mod), sbox=sbox, inv_sbox=inv_sbox)
    ct_key_mod = cipher_k.encrypt_cbc(raw_bytes, iv, pad=need_pad)
    cipher_img_key_mod = np.frombuffer(ct_key_mod[: len(raw_bytes)], dtype=np.uint8).reshape(arr.shape)
    key_sens = compute_npcr_uaci_wu2011(cipher_img, cipher_img_key_mod)

    return {
        "cipher_img": cipher_img,
        "decrypted_img": dec_img,
        "enc_ms": round(enc_ms, 2),
        "dec_ms": round(dec_ms, 2),
        "mse": mse,
        "psnr": psnr,
        "lossless_ok": bool(mse == 0.0 and np.array_equal(arr, dec_img)),
        "plain_entropy": compute_image_entropy(arr),
        "cipher_entropy": compute_image_entropy(cipher_img),
        "plain_chi2": compute_histogram_chi_square(arr),
        "cipher_chi2": compute_histogram_chi_square(cipher_img),
        "plain_corr": compute_adjacent_pixel_correlation(arr),
        "cipher_corr": compute_adjacent_pixel_correlation(cipher_img),
        "plaintext_sensitivity": pt_sens,
        "key_sensitivity": key_sens,
    }


def make_preset_test_images(size: int = 128) -> dict[str, np.ndarray]:
    """Generate clean deterministic preset images (Grayscale & RGB) with strong visual structure."""
    y, x = np.mgrid[0:size, 0:size]
    # 1. Geometric Grayscale (high spatial correlation + distinct shapes -> ideal CBC demo)
    gray = np.full((size, size), 210, dtype=np.uint8)
    cx, cy = size // 2, size // 2
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    gray[r < size * 0.36] = 60
    gray[r < size * 0.22] = 155
    gray[(x > size // 8) & (x < size * 3 // 8) & (y > size // 8) & (y < size * 3 // 8)] = 30
    grad = np.clip((x * 255) // size, 0, 255).astype(np.uint8)
    gray[size * 3 // 4 :, :] = grad[size * 3 // 4 :, :]

    # 2. Color Pattern RGB (smooth gradients + geometric blocks)
    rgb = np.zeros((size, size, 3), dtype=np.uint8)
    rgb[:, :, 0] = np.clip((x * 255) // size, 0, 255).astype(np.uint8)
    rgb[:, :, 1] = np.clip((y * 255) // size, 0, 255).astype(np.uint8)
    rgb[:, :, 2] = np.clip(((size - x) * 200) // size + 40, 0, 255).astype(np.uint8)
    rgb[r < size * 0.28] = np.array([25, 45, 95], dtype=np.uint8)
    rgb[r < size * 0.14] = np.array([235, 195, 65], dtype=np.uint8)

    return {
        f"Preset 1 — Geometric Grayscale ({size}x{size})": gray,
        f"Preset 2 — Color Pattern RGB ({size}x{size})": rgb,
    }
