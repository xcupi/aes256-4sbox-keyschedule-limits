"""
Exact FIPS-197 reference implementation of AES-128 and AES-256 with full
round-by-round state and key-schedule tracing, plus S-box DDT/LAT utilities.
"""

from __future__ import annotations
from typing import List, Tuple, Dict

# FIPS 197 AES S-box
SBOX = [
    0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5, 0x30, 0x01, 0x67, 0x2B, 0xFE, 0xD7, 0xAB, 0x76,
    0xCA, 0x82, 0xC9, 0x7D, 0xFA, 0x59, 0x47, 0xF0, 0xAD, 0xD4, 0xA2, 0xAF, 0x9C, 0xA4, 0x72, 0xC0,
    0xB7, 0xFD, 0x93, 0x26, 0x36, 0x3F, 0xF7, 0xCC, 0x34, 0xA5, 0xE5, 0xF1, 0x71, 0xD8, 0x31, 0x15,
    0x04, 0xC7, 0x23, 0xC3, 0x18, 0x96, 0x05, 0x9A, 0x07, 0x12, 0x80, 0xE2, 0xEB, 0x27, 0xB2, 0x75,
    0x09, 0x83, 0x2C, 0x1A, 0x1B, 0x6E, 0x5A, 0xA0, 0x52, 0x3B, 0xD6, 0xB3, 0x29, 0xE3, 0x2F, 0x84,
    0x53, 0xD1, 0x00, 0xED, 0x20, 0xFC, 0xB1, 0x5B, 0x6A, 0xCB, 0xBE, 0x39, 0x4A, 0x4C, 0x58, 0xCF,
    0xD0, 0xEF, 0xAA, 0xFB, 0x43, 0x4D, 0x33, 0x85, 0x45, 0xF9, 0x02, 0x7F, 0x50, 0x3C, 0x9F, 0xA8,
    0x51, 0xA3, 0x40, 0x8F, 0x92, 0x9D, 0x38, 0xF5, 0xBC, 0xB6, 0xDA, 0x21, 0x10, 0xFF, 0xF3, 0xD2,
    0xCD, 0x0C, 0x13, 0xEC, 0x5F, 0x97, 0x44, 0x17, 0xC4, 0xA7, 0x7E, 0x3D, 0x64, 0x5D, 0x19, 0x73,
    0x60, 0x81, 0x4F, 0xDC, 0x22, 0x2A, 0x90, 0x88, 0x46, 0xEE, 0xB8, 0x14, 0xDE, 0x5E, 0x0B, 0xDB,
    0xE0, 0x32, 0x3A, 0x0A, 0x49, 0x06, 0x24, 0x5C, 0xC2, 0xD3, 0xAC, 0x62, 0x91, 0x95, 0xE4, 0x79,
    0xE7, 0xC8, 0x37, 0x6D, 0x8D, 0xD5, 0x4E, 0xA9, 0x6C, 0x56, 0xF4, 0xEA, 0x65, 0x7A, 0xAE, 0x08,
    0xBA, 0x78, 0x25, 0x2E, 0x1C, 0xA6, 0xB4, 0xC6, 0xE8, 0xDD, 0x74, 0x1F, 0x4B, 0xBD, 0x8B, 0x8A,
    0x70, 0x3E, 0xB5, 0x66, 0x48, 0x03, 0xF6, 0x0E, 0x61, 0x35, 0x57, 0xB9, 0x86, 0xC1, 0x1D, 0x9E,
    0xE1, 0xF8, 0x98, 0x11, 0x69, 0xD9, 0x8E, 0x94, 0x9B, 0x1E, 0x87, 0xE9, 0xCE, 0x55, 0x28, 0xDF,
    0x8C, 0xA1, 0x89, 0x0D, 0xBF, 0xE6, 0x42, 0x68, 0x41, 0x99, 0x2D, 0x0F, 0xB0, 0x54, 0xBB, 0x16,
]

INV_SBOX = [0] * 256
for _i, _v in enumerate(SBOX):
    INV_SBOX[_v] = _i

RCON = [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36]


def xtime(a: int) -> int:
    return ((a << 1) ^ 0x1B) & 0xFF if (a & 0x80) else (a << 1)


def gf_mul(a: int, b: int) -> int:
    p = 0
    for _ in range(8):
        if b & 1:
            p ^= a
        a = xtime(a)
        b >>= 1
    return p


def sub_bytes(state: List[int]) -> List[int]:
    return [SBOX[b] for b in state]


def inv_sub_bytes(state: List[int]) -> List[int]:
    return [INV_SBOX[b] for b in state]


def shift_rows(s: List[int]) -> List[int]:
    # Column-major layout: index = 4*col + row
    out = [0] * 16
    for col in range(4):
        for row in range(4):
            src_col = (col + row) % 4
            out[4 * col + row] = s[4 * src_col + row]
    return out


def inv_shift_rows(s: List[int]) -> List[int]:
    out = [0] * 16
    for col in range(4):
        for row in range(4):
            src_col = (col - row) % 4
            out[4 * col + row] = s[4 * src_col + row]
    return out


def mix_single_column(c: List[int]) -> List[int]:
    t = c[0] ^ c[1] ^ c[2] ^ c[3]
    return [
        c[0] ^ t ^ xtime(c[0] ^ c[1]),
        c[1] ^ t ^ xtime(c[1] ^ c[2]),
        c[2] ^ t ^ xtime(c[2] ^ c[3]),
        c[3] ^ t ^ xtime(c[3] ^ c[0]),
    ]


def mix_columns(s: List[int]) -> List[int]:
    out = [0] * 16
    for col in range(4):
        mc = mix_single_column(s[4 * col : 4 * col + 4])
        out[4 * col : 4 * col + 4] = mc
    return out


def inv_mix_single_column(c: List[int]) -> List[int]:
    return [
        gf_mul(c[0], 14) ^ gf_mul(c[1], 11) ^ gf_mul(c[2], 13) ^ gf_mul(c[3], 9),
        gf_mul(c[0], 9) ^ gf_mul(c[1], 14) ^ gf_mul(c[2], 11) ^ gf_mul(c[3], 13),
        gf_mul(c[0], 13) ^ gf_mul(c[1], 9) ^ gf_mul(c[2], 14) ^ gf_mul(c[3], 11),
        gf_mul(c[0], 11) ^ gf_mul(c[1], 13) ^ gf_mul(c[2], 9) ^ gf_mul(c[3], 14),
    ]


def inv_mix_columns(s: List[int]) -> List[int]:
    out = [0] * 16
    for col in range(4):
        mc = inv_mix_single_column(s[4 * col : 4 * col + 4])
        out[4 * col : 4 * col + 4] = mc
    return out


def xor_bytes(a: List[int], b: List[int]) -> List[int]:
    return [x ^ y for x, y in zip(a, b)]


def expand_key_128(key: bytes, rounds: int = 10) -> List[List[int]]:
    assert len(key) == 16
    Nk = 4
    w: List[List[int]] = [list(key[4 * i : 4 * i + 4]) for i in range(Nk)]
    total_words = 4 * (rounds + 1)
    for i in range(Nk, total_words):
        temp = w[i - 1][:]
        if i % Nk == 0:
            temp = temp[1:] + temp[:1]  # RotWord
            temp = [SBOX[b] for b in temp]  # SubWord
            temp[0] ^= RCON[i // Nk]
        w.append([a ^ b for a, b in zip(w[i - Nk], temp)])
    return [sum(w[4 * r : 4 * r + 4], []) for r in range(rounds + 1)]


def expand_key_256(key: bytes, rounds: int = 14) -> List[List[int]]:
    assert len(key) == 32
    Nk = 8
    w: List[List[int]] = [list(key[4 * i : 4 * i + 4]) for i in range(Nk)]
    total_words = 4 * (rounds + 1)
    for i in range(Nk, total_words):
        temp = w[i - 1][:]
        if i % Nk == 0:
            temp = temp[1:] + temp[:1]  # RotWord
            temp = [SBOX[b] for b in temp]  # SubWord
            temp[0] ^= RCON[i // Nk]
        elif i % Nk == 4:
            # NOTE: NO RotWord here! Straight SubWord preserves row alignment!
            temp = [SBOX[b] for b in temp]
        w.append([a ^ b for a, b in zip(w[i - Nk], temp)])
    return [sum(w[4 * r : 4 * r + 4], []) for r in range(rounds + 1)]


def expand_key_256_from_words(words: List[List[int]], start_word_idx: int, total_words: int = 60) -> List[List[int]]:
    """
    Invertibly expand all 60 words of AES-256 key schedule from ANY 8 consecutive words
    W[start_word_idx .. start_word_idx + 7].
    """
    assert len(words) == 8
    w: List[List[int] | None] = [None] * total_words
    for j in range(8):
        w[start_word_idx + j] = words[j][:]
    # Forward
    for i in range(start_word_idx + 8, total_words):
        temp = w[i - 1][:]
        if i % 8 == 0:
            temp = [SBOX[b] for b in (temp[1:] + temp[:1])]
            temp[0] ^= RCON[i // 8]
        elif i % 8 == 4:
            temp = [SBOX[b] for b in temp]
        w[i] = [a ^ b for a, b in zip(w[i - 8], temp)]
    # Backward
    for i in range(start_word_idx - 1, -1, -1):
        # W[i+8] = W[i] ^ f(W[i+7]) => W[i] = W[i+8] ^ f(W[i+7])
        k = i + 8
        temp = w[k - 1][:]
        if k % 8 == 0:
            temp = [SBOX[b] for b in (temp[1:] + temp[:1])]
            temp[0] ^= RCON[k // 8]
        elif k % 8 == 4:
            temp = [SBOX[b] for b in temp]
        w[i] = [a ^ b for a, b in zip(w[k], temp)]
    return [x for x in w if x is not None]


def aes_encrypt(pt: bytes, key: bytes, rounds: int | None = None, final_mc: bool = False) -> bytes:
    assert len(pt) == 16
    if len(key) == 16:
        if rounds is None:
            rounds = 10
        rks = expand_key_128(key, rounds)
    elif len(key) == 32:
        if rounds is None:
            rounds = 14
        rks = expand_key_256(key, rounds)
    else:
        raise ValueError("Key must be 16 or 32 bytes")

    state = xor_bytes(list(pt), rks[0])
    for r in range(1, rounds):
        state = sub_bytes(state)
        state = shift_rows(state)
        state = mix_columns(state)
        state = xor_bytes(state, rks[r])
    # Final round
    state = sub_bytes(state)
    state = shift_rows(state)
    if final_mc:
        state = mix_columns(state)
    state = xor_bytes(state, rks[rounds])
    return bytes(state)


def aes_decrypt(ct: bytes, key: bytes, rounds: int | None = None, final_mc: bool = False) -> bytes:
    assert len(ct) == 16
    if len(key) == 16:
        if rounds is None:
            rounds = 10
        rks = expand_key_128(key, rounds)
    elif len(key) == 32:
        if rounds is None:
            rounds = 14
        rks = expand_key_256(key, rounds)
    else:
        raise ValueError("Key must be 16 or 32 bytes")

    state = xor_bytes(list(ct), rks[rounds])
    if final_mc:
        state = inv_mix_columns(state)
    state = inv_shift_rows(state)
    state = inv_sub_bytes(state)
    for r in range(rounds - 1, 0, -1):
        state = xor_bytes(state, rks[r])
        state = inv_mix_columns(state)
        state = inv_shift_rows(state)
        state = inv_sub_bytes(state)
    state = xor_bytes(state, rks[0])
    return bytes(state)


def aes_encrypt_trace(pt: bytes, key: bytes, rounds: int | None = None) -> List[Dict[str, List[int]]]:
    """Return detailed per-round state trace."""
    if len(key) == 16:
        rounds = 10 if rounds is None else rounds
        rks = expand_key_128(key, rounds)
    else:
        rounds = 14 if rounds is None else rounds
        rks = expand_key_256(key, rounds)

    trace = []
    state = list(pt)
    after_ark = xor_bytes(state, rks[0])
    trace.append({"round": 0, "input": state, "rk": rks[0], "after_ark": after_ark})
    state = after_ark
    for r in range(1, rounds + 1):
        sb = sub_bytes(state)
        sr = shift_rows(sb)
        mc = mix_columns(sr) if r < rounds else sr
        ark = xor_bytes(mc, rks[r])
        trace.append({"round": r, "before_sb": state, "after_sb": sb, "after_sr": sr, "after_mc": mc, "rk": rks[r], "after_ark": ark})
        state = ark
    return trace


def build_ddt() -> List[List[int]]:
    ddt = [[0] * 256 for _ in range(256)]
    for x in range(256):
        sx = SBOX[x]
        for dx in range(256):
            dy = sx ^ SBOX[x ^ dx]
            ddt[dx][dy] += 1
    return ddt


def ddt_solutions(dx: int, dy: int) -> List[int]:
    """Return all x in 0..255 such that SBOX[x] ^ SBOX[x ^ dx] == dy."""
    return [x for x in range(256) if (SBOX[x] ^ SBOX[x ^ dx]) == dy]


def format_state(s: List[int]) -> str:
    rows = []
    for r in range(4):
        rows.append(" ".join(f"{s[4*c + r]:02x}" for c in range(4)))
    return "\n".join(rows)


def _self_test() -> None:
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    import os

    # FIPS 197 Appendix C.1 (AES-128)
    pt = bytes.fromhex("00112233445566778899aabbccddeeff")
    k128 = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
    ct128_expected = bytes.fromhex("69c4e0d86a7b0430d8cdb78070b4c55a")
    assert aes_encrypt(pt, k128) == ct128_expected
    assert aes_decrypt(ct128_expected, k128) == pt

    # FIPS 197 Appendix C.3 (AES-256)
    k256 = bytes.fromhex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f")
    ct256_expected = bytes.fromhex("8ea2b7ca516745bfeafc49904b496089")
    assert aes_encrypt(pt, k256) == ct256_expected
    assert aes_decrypt(ct256_expected, k256) == pt

    # Cross-check against cryptography library on 100 random keys/plaintexts
    for klen in (16, 32):
        for _ in range(100):
            k = os.urandom(klen)
            p = os.urandom(16)
            enc = Cipher(algorithms.AES(k), modes.ECB()).encryptor()
            ref_ct = enc.update(p) + enc.finalize()
            our_ct = aes_encrypt(p, k)
            assert our_ct == ref_ct
            assert aes_decrypt(our_ct, k) == p

    # Verify bidirectional key expansion from middle words
    rks_ref = expand_key_256(k256, 14)
    all_words = [rk[4 * c : 4 * c + 4] for rk in rks_ref for c in range(4)]
    for start in (0, 12, 24, 36, 52):
        rec_words = expand_key_256_from_words(all_words[start : start + 8], start, 60)
        assert rec_words == all_words

    # Verify DDT properties
    ddt = build_ddt()
    max_entry = max(ddt[dx][dy] for dx in range(1, 256) for dy in range(1, 256))
    count_4 = sum(1 for dx in range(1, 256) for dy in range(1, 256) if ddt[dx][dy] == 4)
    count_2 = sum(1 for dx in range(1, 256) for dy in range(1, 256) if ddt[dx][dy] == 2)
    assert max_entry == 4 and count_4 == 255 and count_2 == 255 * 126

    print("All FIPS-197, cryptography cross-checks, bidirectional KS, and DDT checks PASSED!")


if __name__ == "__main__":
    _self_test()
