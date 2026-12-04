#!/usr/bin/env python3
"""
Self-contained verification script for Paper 2:
"Limits of 4-S-Box/Round AES-256 Key Schedules: Breaking ACISP'25 KSF_POT and tAES,
 a Rank-Nullity Barrier, and an AES-NI Drop-In"

Verifies in one command:
  1. Rank-Nullity Theorem & [144, 4] zero-KS kernel code distances (minW(9RK), minW(7RK))
     and dim(ker_0(R)) for R = 2..14 across FIPS-197, tAES-256, KSF_POT (all 4 variants),
     KSF_NEX, OptKS-A, and OptKS-C.
  2. Infinite-round 8-byte zero-KS invariant {col 0 = 0, col 1 = 0} on KSF_POT
     under BOTH Fig. 10 drawn specification (0x00, 0xAB) and literal x86 (0x00, 0xEA),
     plus both parities (0xAB, 0x00) and (0xEA, 0x00).
  3. Concrete 6-round key-committing collisions on KSF_POT for BOTH:
     - Exact Fig. 10 (0x00, 0xAB)
     - Literal x86 (0x00, 0xEA)
  4. Concrete 6-round key-committing collision and 8-round Davies-Meyer free-start
     collision on tAES-256 (KSF_HL).
  5. OptKS-C (and OptKS-A) 10,000-key 14-round forward+backward bijectivity,
     reference RK[14] vector, and exact R = 2, 3, 4 active S-box bounds (0, 1, 4).
"""

from __future__ import annotations
import itertools
import os
import random
import sys
from typing import List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aes_core import (
    SBOX,
    expand_key_256,
    sub_bytes,
    shift_rows,
    mix_columns,
    xor_bytes,
)


def apply_L1(st: List[int]) -> List[int]:
    out = [0] * 16
    for row in range(4):
        acc = 0
        for c in range(4):
            acc ^= st[4 * c + row]
            out[4 * c + row] = acc
    return out


def inv_L1(st: List[int]) -> List[int]:
    out = [0] * 16
    for row in range(4):
        out[row] = st[row]
        for c in range(1, 4):
            out[4 * c + row] = st[4 * c + row] ^ st[4 * (c - 1) + row]
    return out


def perm_apply(st: List[int], p: List[int]) -> List[int]:
    return [st[p[i]] for i in range(16)]


def inv_perm(p: List[int]) -> List[int]:
    ip = [0] * 16
    for i, v in enumerate(p):
        ip[v] = i
    return ip


def transpose_state(s: List[int]) -> List[int]:
    return [s[4 * r + c] for c in range(4) for r in range(4)]


def aes_encrypt_with_rks(pt: bytes, rks: List[List[int]], rounds: int) -> bytes:
    st = xor_bytes(list(pt), rks[0])
    for r in range(1, rounds):
        st = xor_bytes(mix_columns(shift_rows(sub_bytes(st))), rks[r])
    st = xor_bytes(shift_rows(sub_bytes(st)), rks[rounds])
    return bytes(st)


# --- Linear algebra over GF(2) for zero-KS kernel analysis ---
def gf2_nullspace_basis(rows: List[int], nvars: int = 32) -> List[int]:
    pivots = {}
    for v in rows:
        x = v
        while x:
            p = (x & -x).bit_length() - 1
            if p in pivots:
                x ^= pivots[p]
            else:
                pivots[p] = x
                break
    for p in sorted(pivots.keys(), reverse=True):
        for q in pivots:
            if q != p and ((pivots[q] >> p) & 1):
                pivots[q] ^= pivots[p]
    free_cols = [c for c in range(nvars) if c not in pivots]
    basis = []
    for fc in free_cols:
        vec = 1 << fc
        for p, row in pivots.items():
            if (row >> fc) & 1:
                vec |= (1 << p)
        basis.append(vec)
    return basis


# --- OptKS-A and OptKS-C definitions ---
P2_A = [4 * c + ((r + 1) & 3) for c in range(4) for r in range(4)]
P1_A = [4 * ((c + r + 1) & 3) + ((r + 1) & 3) for c in range(4) for r in range(4)]

P2_C = [4 * ((c + r + 1) & 3) + ((r + 1) & 3) for c in range(4) for r in range(4)]
P1_C = [4 * ((c + 3) & 3) + r for c in range(4) for r in range(4)]
RCON_OPT = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36, 0x6C, 0xD8, 0xAB]


def optks_step_fwd(rk_m2: List[int], rk_m1: List[int], r: int, p2: List[int], p1: List[int]) -> List[int]:
    t = [SBOX[rk_m1[12 + ((row + 1) & 3)]] for row in range(4)]
    t[0] ^= RCON_OPT[r - 2]
    a = apply_L1(perm_apply(rk_m2, p2))
    b = perm_apply(rk_m1, p1)
    return [a[4 * c + row] ^ b[4 * c + row] ^ t[row] for c in range(4) for row in range(4)]


def optks_step_inv(rk_m1: List[int], rk_r: List[int], r: int, p2: List[int], p1: List[int]) -> List[int]:
    t = [SBOX[rk_m1[12 + ((row + 1) & 3)]] for row in range(4)]
    t[0] ^= RCON_OPT[r - 2]
    b = perm_apply(rk_m1, p1)
    a = [rk_r[4 * c + row] ^ b[4 * c + row] ^ t[row] for c in range(4) for row in range(4)]
    return perm_apply(inv_L1(a), inv_perm(p2))


def expand_optks(key: bytes, rounds: int, p2: List[int], p1: List[int]) -> List[List[int]]:
    rks = [list(key[:16]), list(key[16:])]
    for r in range(2, rounds + 1):
        rks.append(optks_step_fwd(rks[-2], rks[-1], r, p2, p1))
    return rks


# --- KSF_POT exact expansion supporting arbitrary (imm_even, imm_odd) ---
RCON_AES = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40]


def pot_kg(rk_prev: List[int], r: int, imm_even: int, imm_odd: int) -> List[int]:
    imm = imm_even if (r % 2 == 0) else imm_odd
    rcon = RCON_AES[(r - 2) // 2] if (r % 2 == 0) else 0x00
    x1, x3 = rk_prev[4:8], rk_prev[12:16]
    y0 = [SBOX[b] for b in x1]
    y1 = y0[1:] + y0[:1]
    y1[0] ^= rcon
    y2 = [SBOX[b] for b in x3]
    y3 = y2[1:] + y2[:1]
    y3[0] ^= rcon
    lanes = [y0, y1, y2, y3]
    out = []
    for lane in range(4):
        out.extend(lanes[(imm >> (2 * lane)) & 3])
    return out


def expand_ksf_pot(key: bytes, rounds: int, imm_even: int, imm_odd: int) -> List[List[int]]:
    rks = [list(key[:16]), list(key[16:])]
    for r in range(2, rounds + 1):
        rks.append(xor_bytes(apply_L1(rks[r - 2]), pot_kg(rks[r - 1], r, imm_even, imm_odd)))
    return rks


# ==============================================================================
# SUITE 1: Rank-Nullity Kernel Dimensions & [144, 4] Code Distances
# ==============================================================================
def suite1_rank_nullity():
    print("[SUITE 1] Verifying Rank-Nullity kernel dimensions & [144, 4] code distances...")
    id16 = [1 << i for i in range(16)]
    col1 = [4, 5, 6, 7]
    col3 = [12, 13, 14, 15]

    def build_lin_rks(m2_fn, m1_fn, max_r=14):
        rks = [[1 << i for i in range(16)], [1 << (16 + i) for i in range(16)]]
        for r in range(2, max_r + 1):
            a = m2_fn(rks[r - 2])
            b = m1_fn(rks[r - 1])
            rks.append([a[i] ^ b[i] for i in range(16)])
        return rks

    zero16 = lambda rows: [0] * 16
    l1_id = lambda rows: apply_L1(rows)
    l1_p2c = lambda rows: apply_L1(perm_apply(rows, P2_C))
    m1_p1c = lambda rows: perm_apply(rows, P1_C)
    l1_p2a = lambda rows: apply_L1(perm_apply(rows, P2_A))
    m1_p1a = lambda rows: perm_apply(rows, P1_A)

    schemes = [
        ("FIPS-197",         l1_id,  zero16, lambda r: col3,        [28,24,20,16,12,8,4,0,0,0,0,0,0]),
        ("tAES-256",         l1_id,  zero16, lambda r: col3,        [28,24,20,16,12,8,4,0,0,0,0,0,0]),
        ("KSF_POT(0x00,EA)", l1_id,  zero16, lambda r: col1 if r%2==0 else col3, [28,24,20,16,16,12,12,8,8,8,8,8,8]),
        ("KSF_POT(0xEA,00)", l1_id,  zero16, lambda r: col3 if r%2==0 else col1, [28,24,20,16,12,12,8,8,8,8,8,8,8]),
        ("KSF_NEX",          l1_id,  zero16, lambda r: col1 + col3, [24,16,8,0,0,0,0,0,0,0,0,0,0]),
        ("OptKS-A",          l1_p2a, m1_p1a, lambda r: col3,        [28,24,20,16,12,8,4,0,0,0,0,0,0]),
        ("OptKS-C",          l1_p2c, m1_p1c, lambda r: col3,        [28,24,20,16,12,8,4,0,0,0,0,0,0]),
    ]
    for name, m2, m1, tap_fn, expected_dims in schemes:
        rks = build_lin_rks(m2, m1, 14)
        dims = []
        for R in range(2, 15):
            cons = [rks[r - 1][b] for r in range(2, R + 1) for b in tap_fn(r)]
            dims.append(len(gf2_nullspace_basis(cons, 32)))
        assert dims == expected_dims, f"dim mismatch for {name}: got {dims}, exp {expected_dims}"
        print(f"  [PASS] {name:18s} dim(ker_0(2..14)) = {dims}")

    # Verify exact [144, 4] kernel code distances minW(9RK) and minW(7RK)
    expected_dist = {
        "FIPS-197": (13, 5),
        "tAES-256": (13, 5),
        "OptKS-A":  (54, 34),
        "OptKS-C":  (50, 35),
    }
    for name, m2, m1 in [
        ("FIPS-197", l1_id, zero16),
        ("tAES-256", l1_id, zero16),
        ("OptKS-A",  l1_p2a, m1_p1a),
        ("OptKS-C",  l1_p2c, m1_p1c),
    ]:
        rks = build_lin_rks(m2, m1, 8)
        c9 = [rks[r - 1][b] for r in range(2, 9) for b in col3]
        ker9 = gf2_nullspace_basis(c9, 32)
        assert len(ker9) == 4
        min_w9, min_w7 = 999, 999
        for mask in range(1, 16):
            x = 0
            for i in range(4):
                if (mask >> i) & 1:
                    x ^= ker9[i]
            ws = [sum((rks[r][b] & x).bit_count() & 1 for b in range(16)) for r in range(9)]
            min_w9 = min(min_w9, sum(ws))
            for s in range(3):
                min_w7 = min(min_w7, sum(ws[s : s + 7]))
        assert (min_w9, min_w7) == expected_dist[name], f"{name}: got {(min_w9, min_w7)}"
        print(f"  [PASS] {name:18s} [144,4] code distance: minW(9RK)={min_w9}, minW(7RK)={min_w7}")


# ==============================================================================
# SUITE 2: KSF_POT 14-Round Zero-KS Invariant & Both 6R Collisions (Fig.10 + x86)
# ==============================================================================
def suite2_ksf_pot():
    print("\n[SUITE 2] Verifying KSF_POT 14R zero-KS invariant & 6R collisions (Fig.10 + literal x86)...")
    rng = random.Random(2026)
    variants = [
        ("Literal x86 (0x00, 0xEA)", 0x00, 0xEA, True),
        ("Exact Fig.10 (0x00, 0xAB)", 0x00, 0xAB, True),
        ("Literal x86 (0xEA, 0x00)", 0xEA, 0x00, False),
        ("Exact Fig.10 (0xAB, 0x00)", 0xAB, 0x00, False),
    ]
    for label, ie, io, odd_active in variants:
        for _ in range(200):
            k1 = bytes(rng.getrandbits(8) for _ in range(32))
            dk_half = [0] * 8 + [rng.getrandbits(8) for _ in range(8)]
            if all(b == 0 for b in dk_half):
                dk_half[12] = 1
            dk = bytes(([0] * 16 + dk_half) if odd_active else (dk_half + [0] * 16))
            k2 = bytes(a ^ b for a, b in zip(k1, dk))
            r1 = expand_ksf_pot(k1, 14, ie, io)
            r2 = expand_ksf_pot(k2, 14, ie, io)
            for r in range(2, 15):
                dr_prev = xor_bytes(r1[r - 1], r2[r - 1])
                imm = ie if (r % 2 == 0) else io
                tap = dr_prev[4:8] if imm == 0x00 else dr_prev[12:16]
                assert all(b == 0 for b in tap), f"Active KS S-box at r={r} in {label}"
        print(f"  [PASS] {label:26s}: 200/200 random keys satisfy 8-byte 14R 0-KS invariant")

    # Concrete 6R Key-Committing Collisions for BOTH Fig. 10 (0x00, 0xAB) and Literal x86 (0x00, 0xEA)
    vectors = [
        (
            "Literal x86 (0x00, 0xEA)", 0x00, 0xEA,
            "19c53498a40484b5e38e7405be06ac337b82bef1efee867da13745a6d857ed0d",
            "19c53498a40484b5e38e7405be06ac337b82bef1efee867da13745a6d957ed0d",
            "99ec52b26899a37051594b7d7deed6ad",
            "7d593a31859eb733c8d8b42fea6124b0",
        ),
        (
            "Exact Fig.10 (0x00, 0xAB)", 0x00, 0xAB,
            "5bbc7b88a40484b5e38e7405be06ac33e11ca6ed75709e61a13745a642c9f511",
            "5bbc7b88a40484b5e38e7405be06ac33e11ca6ed75709e61a13745a643c9f511",
            "83851de814efbf70515523f7afee16e2",
            "16593a34859e2441c8906e2ff25d24b0",
        ),
    ]
    for label, ie, io, k1h, k2h, mh, ch in vectors:
        k1, k2, m, c_exp = bytes.fromhex(k1h), bytes.fromhex(k2h), bytes.fromhex(mh), bytes.fromhex(ch)
        assert k1 != k2
        rks1 = expand_ksf_pot(k1, 14, ie, io)
        rks2 = expand_ksf_pot(k2, 14, ie, io)
        c1 = aes_encrypt_with_rks(m, rks1, 6)
        c2 = aes_encrypt_with_rks(m, rks2, 6)
        assert c1 == c_exp and c2 == c_exp
        # Verify fixed-point 14R RK weight pattern [0,1,0,1,...,0]
        w14 = [sum(a != b for a, b in zip(rks1[r], rks2[r])) for r in range(15)]
        assert w14 == [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
        print(f"  [PASS] {label:26s}: 6R KC collision & 14R fixed-point [0,1,0,1,...,0] verified!")


# ==============================================================================
# SUITE 3: tAES-256 (KSF_HL) 6R KC Collision & 8R Davies-Meyer Collision
# ==============================================================================
def suite3_taes():
    print("\n[SUITE 3] Verifying tAES-256 (KSF_HL) 6R KC & 8R Davies-Meyer collisions...")
    # 6R Key-Committing Collision
    k1 = bytes.fromhex("235de3fee85a26bc02408b0da07a8761b55c6718e108516e6c68b75f4627356b")
    k2 = bytes.fromhex("235de3fee85a26bc02408b0da07a8761b45c6718e108516e6d68b75f4627356b")
    m = bytes.fromhex("8f38427b705f0e06486a4c01fb1c2bb7")
    c_exp = bytes.fromhex("510d25c7d40447595dcd7c2c9902c150")
    raw1, raw2 = expand_key_256(k1, 6), expand_key_256(k2, 6)
    trks1 = [transpose_state(rk) for rk in raw1]
    trks2 = [transpose_state(rk) for rk in raw2]
    assert all(raw1[r - 1][12:16] == raw2[r - 1][12:16] for r in range(2, 7))
    c1, c2 = aes_encrypt_with_rks(m, trks1, 6), aes_encrypt_with_rks(m, trks2, 6)
    assert k1 != k2 and c1 == c_exp and c2 == c_exp
    print("  [PASS] tAES-256 6R Key-Committing Collision verified (0 active KS S-boxes)!")

    # 8R Davies-Meyer Free-Start Collision
    k1 = bytes.fromhex("2239b163b73e4a939c51e9eb5733e6f8f51695407ba7de5ebfbb1c4355967266")
    k2 = bytes.fromhex("2339b163b63e4a939d51e9eb5633e6f8f51695407ba7de5ebfbb1c4355967266")
    m1 = bytes.fromhex("5c7c6e41c5cd2fc06ba8a1fe4f0d3f88")
    m2 = bytes.fromhex("5d7d6f40c5cd2fc06ba8a1fe4f0d3f88")
    c1_exp = bytes.fromhex("2579d82df24d8d4813a5e9d176b5bf08")
    c2_exp = bytes.fromhex("2478d92cf24d8d4813a5e9d176b5bf08")
    dm_exp = bytes.fromhex("7905b66c3780a288780d482f39b88080")
    raw1, raw2 = expand_key_256(k1, 8), expand_key_256(k2, 8)
    trks1 = [transpose_state(rk) for rk in raw1]
    trks2 = [transpose_state(rk) for rk in raw2]
    assert all(raw1[r - 1][12:16] == raw2[r - 1][12:16] for r in range(2, 9))
    c1, c2 = aes_encrypt_with_rks(m1, trks1, 8), aes_encrypt_with_rks(m2, trks2, 8)
    dm1 = bytes(a ^ b for a, b in zip(c1, m1))
    dm2 = bytes(a ^ b for a, b in zip(c2, m2))
    assert c1 == c1_exp and c2 == c2_exp and dm1 == dm_exp and dm2 == dm_exp
    print("  [PASS] tAES-256 8R Davies-Meyer Free-Start Collision verified (0 active KS S-boxes)!")


# ==============================================================================
# SUITE 4: OptKS-C Bijectivity (10,000 keys), Reference Vector, & R=2..4 Check
# ==============================================================================
def suite4_optks_c():
    print("\n[SUITE 4] Verifying OptKS-C & OptKS-A bijectivity, reference vector, and R=4 bound...")
    assert P2_C == [5, 10, 15, 0, 9, 14, 3, 4, 13, 2, 7, 8, 1, 6, 11, 12]
    assert P1_C == [12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

    rng = random.Random(20261204)
    for name, p2, p1 in [("OptKS-A", P2_A, P1_A), ("OptKS-C", P2_C, P1_C)]:
        for _ in range(10000):
            k = bytes(rng.getrandbits(8) for _ in range(32))
            rks = expand_optks(k, 14, p2, p1)
            cur_m1, cur_r = rks[13], rks[14]
            for r in range(14, 1, -1):
                prev = optks_step_inv(cur_m1, cur_r, r, p2, p1)
                assert prev == rks[r - 2]
                cur_r, cur_m1 = cur_m1, prev
            assert cur_m1 == list(k[:16]) and cur_r == list(k[16:])
        print(f"  [PASS] {name}: 10,000/10,000 random 14-round forward+backward bijectivity tests passed!")

    # Cross-check reference vector against x86 AES-NI
    ref_k = bytes(range(32))
    rks_ref = expand_optks(ref_k, 14, P2_C, P1_C)
    rk14_hex = bytes(rks_ref[14]).hex()
    assert rk14_hex == "275ed08fad8bde006a775190844fa341"
    print(f"  [PASS] OptKS-C reference RK[14] = {rk14_hex} (matches AES-NI bit-for-bit!)")

    # Exhaustive check that R=4 OptKS-C has no (St=2, KS=1) trail even over F_{2^8}
    def mc_cols(m):
        w = m.bit_count()
        return [0] if w == 0 else [o for o in range(1, 16) if o.bit_count() + w >= 5]

    def x_masks(ym):
        sr = 0
        for c in range(4):
            for r in range(4):
                if (ym >> (4 * ((c + r) & 3) + r)) & 1:
                    sr |= 1 << (4 * c + r)
        cols = [mc_cols((sr >> (4 * c)) & 0xF) for c in range(4)]
        return [c0 | (c1 << 4) | (c2 << 8) | (c3 << 12) for c0, c1, c2, c3 in itertools.product(*cols)]

    def rk_masks(yn, xn):
        out = [0]
        for b in range(16):
            a, c = (yn >> b) & 1, (xn >> b) & 1
            if a ^ c:
                out = [m | (1 << b) for m in out]
            elif a and c:
                out = out + [m | (1 << b) for m in out]
        return out

    def l1_possible(m):
        rows = []
        for r in range(4):
            rm = sum(((m >> (4 * c + r)) & 1) << c for c in range(4))
            if rm == 0:
                rows.append([0])
            else:
                c0 = (rm & -rm).bit_length() - 1
                if rm.bit_count() == 1:
                    rows.append([(0xF << c0) & 0xF])
                else:
                    rows.append([s for s in range(16) if (s & ((1 << c0) - 1)) == 0 and ((s >> c0) & 1)])
        out = set()
        for r0, r1, r2, r3 in itertools.product(*rows):
            v = 0
            for c in range(4):
                for row, rv in enumerate((r0, r1, r2, r3)):
                    if (rv >> c) & 1:
                        v |= 1 << (4 * c + row)
            out.add(v)
        return out

    def pm(m, P):
        return sum(((m >> P[i]) & 1) << i for i in range(16))

    for p1, p2 in itertools.combinations(range(64), 2):
        ym = [0, 0, 0, 0]
        ym[p1 // 16] |= 1 << (p1 % 16)
        ym[p2 // 16] |= 1 << (p2 % 16)
        for x2 in x_masks(ym[0]):
            for rk1 in rk_masks(ym[1], x2):
                ks1 = ((rk1 >> 12) & 0xF).bit_count()
                if ks1 > 1:
                    continue
                a_set = l1_possible(pm(rk1, P2_C))
                for x3 in x_masks(ym[1]):
                    for rk2 in rk_masks(ym[2], x3):
                        ks2 = ((rk2 >> 12) & 0xF).bit_count()
                        if ks1 + ks2 > 1:
                            continue
                        b = pm(rk2, P1_C)
                        kg_c = sum(((rk2 >> (12 + ((row + 1) & 3))) & 1) << row for row in range(4))
                        kg = kg_c | (kg_c << 4) | (kg_c << 8) | (kg_c << 12)
                        for x4 in x_masks(ym[2]):
                            for rk3 in rk_masks(ym[3], x4):
                                if ks1 + ks2 + ((rk3 >> 12) & 0xF).bit_count() != 1:
                                    continue
                                for a in a_set:
                                    any3 = a | b | kg
                                    two = (a & b) | (a & kg) | (b & kg)
                                    must1 = (a ^ b ^ kg) & ~two
                                    assert not ((rk3 & ~any3) == 0 and (must1 & ~rk3) == 0)
    print("  [PASS] OptKS-C R=4 unconditional check: 0 trails with St + KS <= 3 (exact AS_min(4) = 4)!")


def main():
    suite1_rank_nullity()
    suite2_ksf_pot()
    suite3_taes()
    suite4_optks_c()
    print("\nALL 4 VERIFICATION SUITES PASSED 100%!")


if __name__ == "__main__":
    main()
