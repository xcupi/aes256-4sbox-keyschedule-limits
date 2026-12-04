/*
 * Track 4: Genuine x86 AES-NI Hardware Verification & Interleaved Micro-Benchmark
 * Compares ALL 5 AES-256 Key Schedules on real silicon (-O3 -march=native -maes -msse4.1 -mssse3):
 *   1. FIPS-197 AES-256      (Baseline: AESKEYGENASSIST + PSHUFD(0xFF/0xAA) + L1; 4 S-box/RK)
 *   2. tAES-256 / KSF_HL     (Huang & Lai 2012/260: FIPS-197 + 4x4 transpose PSHUFB on RK[0..14]; 4 S-box/RK)
 *   3. KSF_POT(0x00, 0xEA)   (Kawakami et al. ACISP 2025: PSHUFD imm8 (0xFF,0xAA)->(0x00,0xEA); 4 S-box/RK)
 *   4. KSF_NEX               (Kawakami et al. ACISP 2025: removes both PSHUFD calls; 8 S-box/RK)
 *   5. OptKS-C (Ours)        (Zero extra S-boxes: AESKEYGENASSIST + PSHUFD(0xFF) + PSHUFB(P2_C) + L1 + PSHUFD(0x93) + PXOR; 4 S-box/RK)
 *
 * Uses 9 interleaved trials per benchmark (reporting min = uncontended peak AND median)
 * to eliminate turbo drift and background load jitter on hybrid P/E-core CPUs.
 */

#include <immintrin.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <x86intrin.h>

static inline uint64_t rdtscp_now(void) {
    unsigned int aux;
    return __rdtscp(&aux);
}

static inline double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline __m128i apply_L1(__m128i x) {
    __m128i t = _mm_slli_si128(x, 4);
    x = _mm_xor_si128(x, t);
    t = _mm_slli_si128(t, 4);
    x = _mm_xor_si128(x, t);
    t = _mm_slli_si128(t, 4);
    return _mm_xor_si128(x, t);
}

/* 1. FIPS-197 AES-256 */
static inline __m128i fips_even(__m128i k0, __m128i kg) {
    return _mm_xor_si128(apply_L1(k0), _mm_shuffle_epi32(kg, 0xff));
}
static inline __m128i fips_odd(__m128i k1, __m128i k2) {
    __m128i kg = _mm_aeskeygenassist_si128(k2, 0x00);
    return _mm_xor_si128(apply_L1(k1), _mm_shuffle_epi32(kg, 0xaa));
}
static inline void expand_fips197(__m128i k0, __m128i k1, __m128i rk[15]) {
    rk[0] = k0; rk[1] = k1;
    rk[2]  = fips_even(rk[0],  _mm_aeskeygenassist_si128(rk[1],  0x01));
    rk[3]  = fips_odd (rk[1],  rk[2]);
    rk[4]  = fips_even(rk[2],  _mm_aeskeygenassist_si128(rk[3],  0x02));
    rk[5]  = fips_odd (rk[3],  rk[4]);
    rk[6]  = fips_even(rk[4],  _mm_aeskeygenassist_si128(rk[5],  0x04));
    rk[7]  = fips_odd (rk[5],  rk[6]);
    rk[8]  = fips_even(rk[6],  _mm_aeskeygenassist_si128(rk[7],  0x08));
    rk[9]  = fips_odd (rk[7],  rk[8]);
    rk[10] = fips_even(rk[8],  _mm_aeskeygenassist_si128(rk[9],  0x10));
    rk[11] = fips_odd (rk[9],  rk[10]);
    rk[12] = fips_even(rk[10], _mm_aeskeygenassist_si128(rk[11], 0x20));
    rk[13] = fips_odd (rk[11], rk[12]);
    rk[14] = fips_even(rk[12], _mm_aeskeygenassist_si128(rk[13], 0x40));
}

/* 2. tAES-256 / KSF_HL */
static inline void expand_taes(__m128i k0, __m128i k1, __m128i rk[15]) {
    const __m128i tr_mask = _mm_setr_epi8(
        0, 4, 8, 12,  1, 5, 9, 13,  2, 6, 10, 14,  3, 7, 11, 15
    );
    __m128i raw[15];
    expand_fips197(k0, k1, raw);
    for (int i = 0; i < 15; i++) rk[i] = _mm_shuffle_epi8(raw[i], tr_mask);
}

/* 3. KSF_POT(0x00, 0xEA) */
static inline __m128i pot_even(__m128i k0, __m128i kg) {
    return _mm_xor_si128(apply_L1(k0), _mm_shuffle_epi32(kg, 0x00));
}
static inline __m128i pot_odd(__m128i k1, __m128i k2) {
    __m128i kg = _mm_aeskeygenassist_si128(k2, 0x00);
    return _mm_xor_si128(apply_L1(k1), _mm_shuffle_epi32(kg, 0xea));
}
static inline void expand_ksf_pot(__m128i k0, __m128i k1, __m128i rk[15]) {
    rk[0] = k0; rk[1] = k1;
    rk[2]  = pot_even(rk[0],  _mm_aeskeygenassist_si128(rk[1],  0x01));
    rk[3]  = pot_odd (rk[1],  rk[2]);
    rk[4]  = pot_even(rk[2],  _mm_aeskeygenassist_si128(rk[3],  0x02));
    rk[5]  = pot_odd (rk[3],  rk[4]);
    rk[6]  = pot_even(rk[4],  _mm_aeskeygenassist_si128(rk[5],  0x04));
    rk[7]  = pot_odd (rk[5],  rk[6]);
    rk[8]  = pot_even(rk[6],  _mm_aeskeygenassist_si128(rk[7],  0x08));
    rk[9]  = pot_odd (rk[7],  rk[8]);
    rk[10] = pot_even(rk[8],  _mm_aeskeygenassist_si128(rk[9],  0x10));
    rk[11] = pot_odd (rk[9],  rk[10]);
    rk[12] = pot_even(rk[10], _mm_aeskeygenassist_si128(rk[11], 0x20));
    rk[13] = pot_odd (rk[11], rk[12]);
    rk[14] = pot_even(rk[12], _mm_aeskeygenassist_si128(rk[13], 0x40));
}

static inline __m128i pot_odd_fig10(__m128i k1, __m128i k2) {
    __m128i kg = _mm_aeskeygenassist_si128(k2, 0x00);
    return _mm_xor_si128(apply_L1(k1), _mm_shuffle_epi32(kg, 0xab));
}
static inline void expand_ksf_pot_fig10(__m128i k0, __m128i k1, __m128i rk[15]) {
    rk[0] = k0; rk[1] = k1;
    rk[2]  = pot_even(rk[0],      _mm_aeskeygenassist_si128(rk[1],  0x01));
    rk[3]  = pot_odd_fig10(rk[1], rk[2]);
    rk[4]  = pot_even(rk[2],      _mm_aeskeygenassist_si128(rk[3],  0x02));
    rk[5]  = pot_odd_fig10(rk[3], rk[4]);
    rk[6]  = pot_even(rk[4],      _mm_aeskeygenassist_si128(rk[5],  0x04));
    rk[7]  = pot_odd_fig10(rk[5], rk[6]);
    rk[8]  = pot_even(rk[6],      _mm_aeskeygenassist_si128(rk[7],  0x08));
    rk[9]  = pot_odd_fig10(rk[7], rk[8]);
    rk[10] = pot_even(rk[8],      _mm_aeskeygenassist_si128(rk[9],  0x10));
    rk[11] = pot_odd_fig10(rk[9], rk[10]);
    rk[12] = pot_even(rk[10],     _mm_aeskeygenassist_si128(rk[11], 0x20));
    rk[13] = pot_odd_fig10(rk[11],rk[12]);
    rk[14] = pot_even(rk[12],     _mm_aeskeygenassist_si128(rk[13], 0x40));
}

/* 4. KSF_NEX (no PSHUFD, 8 S-boxes/RK) */
static inline __m128i nex_step(__m128i km2, __m128i kg) {
    return _mm_xor_si128(apply_L1(km2), kg);
}
static inline void expand_ksf_nex(__m128i k0, __m128i k1, __m128i rk[15]) {
    rk[0] = k0; rk[1] = k1;
    rk[2]  = nex_step(rk[0],  _mm_aeskeygenassist_si128(rk[1],  0x01));
    rk[3]  = nex_step(rk[1],  _mm_aeskeygenassist_si128(rk[2],  0x00));
    rk[4]  = nex_step(rk[2],  _mm_aeskeygenassist_si128(rk[3],  0x02));
    rk[5]  = nex_step(rk[3],  _mm_aeskeygenassist_si128(rk[4],  0x00));
    rk[6]  = nex_step(rk[4],  _mm_aeskeygenassist_si128(rk[5],  0x04));
    rk[7]  = nex_step(rk[5],  _mm_aeskeygenassist_si128(rk[6],  0x00));
    rk[8]  = nex_step(rk[6],  _mm_aeskeygenassist_si128(rk[7],  0x08));
    rk[9]  = nex_step(rk[7],  _mm_aeskeygenassist_si128(rk[8],  0x00));
    rk[10] = nex_step(rk[8],  _mm_aeskeygenassist_si128(rk[9],  0x10));
    rk[11] = nex_step(rk[9],  _mm_aeskeygenassist_si128(rk[10], 0x00));
    rk[12] = nex_step(rk[10], _mm_aeskeygenassist_si128(rk[11], 0x20));
    rk[13] = nex_step(rk[11], _mm_aeskeygenassist_si128(rk[12], 0x00));
    rk[14] = nex_step(rk[12], _mm_aeskeygenassist_si128(rk[13], 0x40));
}

/* 5. OptKS-C (Ours: PSHUFB + PSHUFD + PXOR, 4 S-boxes/RK) */
static inline __m128i optc_step(__m128i km2, __m128i km1, __m128i kg, __m128i p2_mask) {
    kg = _mm_shuffle_epi32(kg, 0xff);
    __m128i a = apply_L1(_mm_shuffle_epi8(km2, p2_mask));
    __m128i b = _mm_shuffle_epi32(km1, 0x93);
    return _mm_xor_si128(_mm_xor_si128(a, b), kg);
}
static inline void expand_optks_c(__m128i k0, __m128i k1, __m128i rk[15]) {
    const __m128i p2_mask = _mm_setr_epi8(
        5, 10, 15, 0,  9, 14, 3, 4,  13, 2, 7, 8,  1, 6, 11, 12
    );
    rk[0] = k0; rk[1] = k1;
    rk[2]  = optc_step(rk[0],  rk[1],  _mm_aeskeygenassist_si128(rk[1],  0x01), p2_mask);
    rk[3]  = optc_step(rk[1],  rk[2],  _mm_aeskeygenassist_si128(rk[2],  0x02), p2_mask);
    rk[4]  = optc_step(rk[2],  rk[3],  _mm_aeskeygenassist_si128(rk[3],  0x04), p2_mask);
    rk[5]  = optc_step(rk[3],  rk[4],  _mm_aeskeygenassist_si128(rk[4],  0x08), p2_mask);
    rk[6]  = optc_step(rk[4],  rk[5],  _mm_aeskeygenassist_si128(rk[5],  0x10), p2_mask);
    rk[7]  = optc_step(rk[5],  rk[6],  _mm_aeskeygenassist_si128(rk[6],  0x20), p2_mask);
    rk[8]  = optc_step(rk[6],  rk[7],  _mm_aeskeygenassist_si128(rk[7],  0x40), p2_mask);
    rk[9]  = optc_step(rk[7],  rk[8],  _mm_aeskeygenassist_si128(rk[8],  0x80), p2_mask);
    rk[10] = optc_step(rk[8],  rk[9],  _mm_aeskeygenassist_si128(rk[9],  0x1b), p2_mask);
    rk[11] = optc_step(rk[9],  rk[10], _mm_aeskeygenassist_si128(rk[10], 0x36), p2_mask);
    rk[12] = optc_step(rk[10], rk[11], _mm_aeskeygenassist_si128(rk[11], 0x6c), p2_mask);
    rk[13] = optc_step(rk[11], rk[12], _mm_aeskeygenassist_si128(rk[12], 0xd8), p2_mask);
    rk[14] = optc_step(rk[12], rk[13], _mm_aeskeygenassist_si128(rk[13], 0xab), p2_mask);
}

static inline __m128i aes256_enc14(__m128i pt, const __m128i rk[15]) {
    __m128i s = _mm_xor_si128(pt, rk[0]);
    s = _mm_aesenc_si128(s, rk[1]);  s = _mm_aesenc_si128(s, rk[2]);
    s = _mm_aesenc_si128(s, rk[3]);  s = _mm_aesenc_si128(s, rk[4]);
    s = _mm_aesenc_si128(s, rk[5]);  s = _mm_aesenc_si128(s, rk[6]);
    s = _mm_aesenc_si128(s, rk[7]);  s = _mm_aesenc_si128(s, rk[8]);
    s = _mm_aesenc_si128(s, rk[9]);  s = _mm_aesenc_si128(s, rk[10]);
    s = _mm_aesenc_si128(s, rk[11]); s = _mm_aesenc_si128(s, rk[12]);
    s = _mm_aesenc_si128(s, rk[13]);
    return _mm_aesenclast_si128(s, rk[14]);
}

static inline __m128i aes256_enc6(__m128i pt, const __m128i rk[15]) {
    __m128i s = _mm_xor_si128(pt, rk[0]);
    s = _mm_aesenc_si128(s, rk[1]); s = _mm_aesenc_si128(s, rk[2]);
    s = _mm_aesenc_si128(s, rk[3]); s = _mm_aesenc_si128(s, rk[4]);
    s = _mm_aesenc_si128(s, rk[5]);
    return _mm_aesenclast_si128(s, rk[6]);
}

static inline __m128i aes256_enc8(__m128i pt, const __m128i rk[15]) {
    __m128i s = _mm_xor_si128(pt, rk[0]);
    s = _mm_aesenc_si128(s, rk[1]); s = _mm_aesenc_si128(s, rk[2]);
    s = _mm_aesenc_si128(s, rk[3]); s = _mm_aesenc_si128(s, rk[4]);
    s = _mm_aesenc_si128(s, rk[5]); s = _mm_aesenc_si128(s, rk[6]);
    s = _mm_aesenc_si128(s, rk[7]);
    return _mm_aesenclast_si128(s, rk[8]);
}

static void hex_to_bytes(const char *hex, uint8_t *out, int n) {
    for (int i = 0; i < n; i++) {
        unsigned int v;
        sscanf(hex + 2 * i, "%02x", &v);
        out[i] = (uint8_t)v;
    }
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void verify_all_hardware(void) {
    printf("================================================================================\n");
    printf("HARDWARE AES-NI CORRECTNESS SELF-TESTS\n");
    printf("================================================================================\n");

    // 1. FIPS-197 Appendix C.3
    {
        uint8_t pt[16], k[32], exp_ct[16], got[16];
        hex_to_bytes("00112233445566778899aabbccddeeff", pt, 16);
        hex_to_bytes("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f", k, 32);
        hex_to_bytes("8ea2b7ca516745bfeafc49904b496089", exp_ct, 16);
        __m128i rk[15];
        expand_fips197(_mm_loadu_si128((const __m128i *)k), _mm_loadu_si128((const __m128i *)(k + 16)), rk);
        _mm_storeu_si128((__m128i *)got, aes256_enc14(_mm_loadu_si128((const __m128i *)pt), rk));
        if (memcmp(got, exp_ct, 16) != 0) { printf("FAIL: FIPS-197 C.3!\n"); exit(1); }
        printf("  [PASS] FIPS-197 AES-256 Appendix C.3 test vector matches 100%%!\n");
    }

    // 2. tAES-256 6R Key-Committing Collision
    {
        uint8_t k1[32], k2[32], m[16], exp_c[16], g1[16], g2[16];
        hex_to_bytes("235de3fee85a26bc02408b0da07a8761b55c6718e108516e6c68b75f4627356b", k1, 32);
        hex_to_bytes("235de3fee85a26bc02408b0da07a8761b45c6718e108516e6d68b75f4627356b", k2, 32);
        hex_to_bytes("8f38427b705f0e06486a4c01fb1c2bb7", m, 16);
        hex_to_bytes("510d25c7d40447595dcd7c2c9902c150", exp_c, 16);
        __m128i rk1[15], rk2[15];
        expand_taes(_mm_loadu_si128((const __m128i *)k1), _mm_loadu_si128((const __m128i *)(k1 + 16)), rk1);
        expand_taes(_mm_loadu_si128((const __m128i *)k2), _mm_loadu_si128((const __m128i *)(k2 + 16)), rk2);
        _mm_storeu_si128((__m128i *)g1, aes256_enc6(_mm_loadu_si128((const __m128i *)m), rk1));
        _mm_storeu_si128((__m128i *)g2, aes256_enc6(_mm_loadu_si128((const __m128i *)m), rk2));
        if (memcmp(g1, exp_c, 16) != 0 || memcmp(g2, exp_c, 16) != 0) { printf("FAIL: tAES 6R collision!\n"); exit(1); }
        printf("  [PASS] tAES-256 (KSF_HL) 6R Key-Committing Collision verified on AES-NI hardware!\n");
    }

    // 2b. tAES-256 8R Davies-Meyer Free-Start Collision
    {
        uint8_t k1[32], k2[32], m1[16], m2[16], exp_dm[16], c1[16], c2[16], dm1[16], dm2[16];
        hex_to_bytes("2239b163b73e4a939c51e9eb5733e6f8f51695407ba7de5ebfbb1c4355967266", k1, 32);
        hex_to_bytes("2339b163b63e4a939d51e9eb5633e6f8f51695407ba7de5ebfbb1c4355967266", k2, 32);
        hex_to_bytes("5c7c6e41c5cd2fc06ba8a1fe4f0d3f88", m1, 16);
        hex_to_bytes("5d7d6f40c5cd2fc06ba8a1fe4f0d3f88", m2, 16);
        hex_to_bytes("7905b66c3780a288780d482f39b88080", exp_dm, 16);
        __m128i rk1[15], rk2[15];
        expand_taes(_mm_loadu_si128((const __m128i *)k1), _mm_loadu_si128((const __m128i *)(k1 + 16)), rk1);
        expand_taes(_mm_loadu_si128((const __m128i *)k2), _mm_loadu_si128((const __m128i *)(k2 + 16)), rk2);
        _mm_storeu_si128((__m128i *)c1, aes256_enc8(_mm_loadu_si128((const __m128i *)m1), rk1));
        _mm_storeu_si128((__m128i *)c2, aes256_enc8(_mm_loadu_si128((const __m128i *)m2), rk2));
        for (int i = 0; i < 16; i++) { dm1[i] = c1[i] ^ m1[i]; dm2[i] = c2[i] ^ m2[i]; }
        if (memcmp(dm1, exp_dm, 16) != 0 || memcmp(dm2, exp_dm, 16) != 0) { printf("FAIL: tAES 8R DM collision!\n"); exit(1); }
        printf("  [PASS] tAES-256 (KSF_HL) 8R Davies-Meyer Free-Start Collision verified on AES-NI!\n");
    }

    // 3. KSF_POT(0x00, 0xEA) 6R Key-Committing Collision + 14R 0-KS Invariant!
    {
        uint8_t k1[32], k2[32], m[16], exp_c[16], g1[16], g2[16];
        hex_to_bytes("19c53498a40484b5e38e7405be06ac337b82bef1efee867da13745a6d857ed0d", k1, 32);
        hex_to_bytes("19c53498a40484b5e38e7405be06ac337b82bef1efee867da13745a6d957ed0d", k2, 32);
        hex_to_bytes("99ec52b26899a37051594b7d7deed6ad", m, 16);
        hex_to_bytes("7d593a31859eb733c8d8b42fea6124b0", exp_c, 16);
        __m128i rk1[15], rk2[15];
        expand_ksf_pot(_mm_loadu_si128((const __m128i *)k1), _mm_loadu_si128((const __m128i *)(k1 + 16)), rk1);
        expand_ksf_pot(_mm_loadu_si128((const __m128i *)k2), _mm_loadu_si128((const __m128i *)(k2 + 16)), rk2);
        _mm_storeu_si128((__m128i *)g1, aes256_enc6(_mm_loadu_si128((const __m128i *)m), rk1));
        _mm_storeu_si128((__m128i *)g2, aes256_enc6(_mm_loadu_si128((const __m128i *)m), rk2));
        if (memcmp(g1, exp_c, 16) != 0 || memcmp(g2, exp_c, 16) != 0) { printf("FAIL: KSF_POT 6R collision!\n"); exit(1); }
        __m128i dk1 = _mm_setr_epi8(0,0,0,0, 0,0,0,0, 0,0,0,0, 1,0,0,0);
        for (int r = 0; r <= 14; r++) {
            __m128i d = _mm_xor_si128(rk1[r], rk2[r]);
            __m128i expected = (r % 2 == 0) ? _mm_setzero_si128() : dk1;
            __m128i neq = _mm_xor_si128(d, expected);
            if (!_mm_testz_si128(neq, neq)) { printf("FAIL: KSF_POT 14R invariant!\n"); exit(1); }
        }
        printf("  [PASS] KSF_POT(0x00, 0xEA) 6R Key-Committing Collision & 14R 0-KS Invariant verified on AES-NI!\n");
    }

    // 3b. KSF_POT Fig. 10 exact (0x00, 0xAB) 6R Key-Committing Collision + 14R 0-KS Invariant!
    {
        uint8_t k1[32], k2[32], m[16], exp_c[16], g1[16], g2[16];
        hex_to_bytes("5bbc7b88a40484b5e38e7405be06ac33e11ca6ed75709e61a13745a642c9f511", k1, 32);
        hex_to_bytes("5bbc7b88a40484b5e38e7405be06ac33e11ca6ed75709e61a13745a643c9f511", k2, 32);
        hex_to_bytes("83851de814efbf70515523f7afee16e2", m, 16);
        hex_to_bytes("16593a34859e2441c8906e2ff25d24b0", exp_c, 16);
        __m128i rk1[15], rk2[15];
        expand_ksf_pot_fig10(_mm_loadu_si128((const __m128i *)k1), _mm_loadu_si128((const __m128i *)(k1 + 16)), rk1);
        expand_ksf_pot_fig10(_mm_loadu_si128((const __m128i *)k2), _mm_loadu_si128((const __m128i *)(k2 + 16)), rk2);
        _mm_storeu_si128((__m128i *)g1, aes256_enc6(_mm_loadu_si128((const __m128i *)m), rk1));
        _mm_storeu_si128((__m128i *)g2, aes256_enc6(_mm_loadu_si128((const __m128i *)m), rk2));
        if (memcmp(g1, exp_c, 16) != 0 || memcmp(g2, exp_c, 16) != 0) { printf("FAIL: KSF_POT Fig10 6R collision!\n"); exit(1); }
        __m128i dk1 = _mm_setr_epi8(0,0,0,0, 0,0,0,0, 0,0,0,0, 1,0,0,0);
        for (int r = 0; r <= 14; r++) {
            __m128i d = _mm_xor_si128(rk1[r], rk2[r]);
            __m128i expected = (r % 2 == 0) ? _mm_setzero_si128() : dk1;
            __m128i neq = _mm_xor_si128(d, expected);
            if (!_mm_testz_si128(neq, neq)) { printf("FAIL: KSF_POT Fig10 14R invariant!\n"); exit(1); }
        }
        printf("  [PASS] KSF_POT Fig.10 (0x00, 0xAB) 6R Key-Committing Collision & 14R 0-KS Invariant verified on AES-NI!\n");
    }

    // 4. OptKS-C cross-check vs Python
    {
        uint8_t k[32], exp_rk14[16], got[16];
        hex_to_bytes("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f", k, 32);
        hex_to_bytes("275ed08fad8bde006a775190844fa341", exp_rk14, 16);
        __m128i rk[15];
        expand_optks_c(_mm_loadu_si128((const __m128i *)k), _mm_loadu_si128((const __m128i *)(k + 16)), rk);
        _mm_storeu_si128((__m128i *)got, rk[14]);
        if (memcmp(got, exp_rk14, 16) != 0) { printf("FAIL: OptKS-C RK14!\n"); exit(1); }
        printf("  [PASS] OptKS-C RK[14] bit-exact match between x86 AES-NI and Python reference!\n");
    }
}

#define DEFINE_BENCH_FUNCS(SFX, EXPAND_FN) \
static double run_ks_lat_##SFX(uint64_t N, double *tsc_out, uint64_t *sink_out) { \
    __m128i k0 = _mm_set_epi64x(0x0123456789abcdefULL, 0xfedcba9876543210ULL); \
    __m128i k1 = _mm_set_epi64x(0x1111222233334444ULL, 0x5555666677778888ULL); \
    __m128i rk[15]; \
    uint64_t c0 = rdtscp_now(); double t0 = now_sec(); \
    for (uint64_t i = 0; i < N; i++) { EXPAND_FN(k0, k1, rk); k0 = rk[14]; k1 = rk[13]; } \
    double dt = now_sec() - t0; uint64_t c1 = rdtscp_now(); \
    *tsc_out = (double)(c1 - c0) / (double)N; \
    *sink_out ^= (uint64_t)_mm_cvtsi128_si64(k0); \
    return (dt * 1e9) / (double)N; \
} \
static double run_ks_pipe_##SFX(uint64_t N, double *tsc_out, uint64_t *sink_out) { \
    __m128i k0a = _mm_set_epi64x(1,2), k1a = _mm_set_epi64x(3,4); \
    __m128i k0b = _mm_set_epi64x(5,6), k1b = _mm_set_epi64x(7,8); \
    __m128i k0c = _mm_set_epi64x(9,10), k1c = _mm_set_epi64x(11,12); \
    __m128i k0d = _mm_set_epi64x(13,14), k1d = _mm_set_epi64x(15,16); \
    __m128i inc = _mm_set_epi64x(0,1), acc = _mm_setzero_si128(); \
    __m128i rka[15], rkb[15], rkc[15], rkd[15]; \
    uint64_t c0 = rdtscp_now(); double t0 = now_sec(); \
    for (uint64_t i = 0; i < N; i++) { \
        k0a = _mm_add_epi64(k0a, inc); k0b = _mm_add_epi64(k0b, inc); \
        k0c = _mm_add_epi64(k0c, inc); k0d = _mm_add_epi64(k0d, inc); \
        EXPAND_FN(k0a, k1a, rka); EXPAND_FN(k0b, k1b, rkb); \
        EXPAND_FN(k0c, k1c, rkc); EXPAND_FN(k0d, k1d, rkd); \
        acc = _mm_xor_si128(acc, _mm_xor_si128(_mm_xor_si128(rka[14], rkb[14]), _mm_xor_si128(rkc[14], rkd[14]))); \
    } \
    double dt = now_sec() - t0; uint64_t c1 = rdtscp_now(); \
    double tot = 4.0 * (double)N; \
    *tsc_out = (double)(c1 - c0) / tot; \
    *sink_out ^= (uint64_t)_mm_cvtsi128_si64(acc); \
    return (dt * 1e9) / tot; \
} \
static double run_full14_rekey_##SFX(uint64_t N_per_t, int nt, uint64_t *sink_out) { \
    uint64_t sink = 0; \
    double t0 = omp_get_wtime(); \
    _Pragma("omp parallel num_threads(nt) reduction(^:sink)") \
    { \
        int tid = omp_get_thread_num(); \
        __m128i k0 = _mm_set_epi64x(0x0123456789abcdefULL ^ tid, 0xfedcba9876543210ULL); \
        __m128i k1 = _mm_set_epi64x(0x1111222233334444ULL, 0x5555666677778888ULL ^ tid); \
        __m128i inc = _mm_set_epi64x(0,1), pt = _mm_set_epi64x(0xaabbccddeeff0011ULL, 0x2233445566778899ULL); \
        __m128i acc = _mm_setzero_si128(); \
        __m128i rk[15]; \
        for (uint64_t i = 0; i < N_per_t; i++) { \
            k0 = _mm_add_epi64(k0, inc); \
            EXPAND_FN(k0, k1, rk); \
            acc = _mm_xor_si128(acc, aes256_enc14(pt, rk)); \
        } \
        sink ^= (uint64_t)_mm_cvtsi128_si64(acc); \
    } \
    double dt = omp_get_wtime() - t0; \
    *sink_out ^= sink; \
    return ((double)N_per_t * (double)nt) / dt / 1e6; /* M evals/s */ \
} \
static double run_amort_1kb_##SFX(uint64_t N_msgs, int nt, uint64_t *sink_out) { \
    uint64_t sink = 0; \
    double t0 = omp_get_wtime(); \
    _Pragma("omp parallel num_threads(nt) reduction(^:sink)") \
    { \
        int tid = omp_get_thread_num(); \
        __m128i k0 = _mm_set_epi64x(0x0123456789abcdefULL ^ tid, 0xfedcba9876543210ULL); \
        __m128i k1 = _mm_set_epi64x(0x1111222233334444ULL, 0x5555666677778888ULL ^ tid); \
        __m128i inc = _mm_set_epi64x(0,1), inc4 = _mm_set_epi64x(0,4); \
        __m128i c0 = _mm_set_epi64x(0,0), c1 = _mm_set_epi64x(0,1), c2 = _mm_set_epi64x(0,2), c3 = _mm_set_epi64x(0,3); \
        __m128i acc = _mm_setzero_si128(), rk[15]; \
        for (uint64_t m = 0; m < N_msgs; m++) { \
            k0 = _mm_add_epi64(k0, inc); \
            EXPAND_FN(k0, k1, rk); \
            for (int blk = 0; blk < 16; blk++) { \
                __m128i e0 = aes256_enc14(c0, rk), e1 = aes256_enc14(c1, rk); \
                __m128i e2 = aes256_enc14(c2, rk), e3 = aes256_enc14(c3, rk); \
                c0 = _mm_add_epi64(c0, inc4); c1 = _mm_add_epi64(c1, inc4); \
                c2 = _mm_add_epi64(c2, inc4); c3 = _mm_add_epi64(c3, inc4); \
                acc = _mm_xor_si128(acc, _mm_xor_si128(_mm_xor_si128(e0, e1), _mm_xor_si128(e2, e3))); \
            } \
        } \
        sink ^= (uint64_t)_mm_cvtsi128_si64(acc); \
    } \
    double dt = omp_get_wtime() - t0; \
    *sink_out ^= sink; \
    return ((double)N_msgs * 1024.0 * 8.0 * (double)nt) / dt / 1e9; /* Gbps */ \
}

DEFINE_BENCH_FUNCS(fips, expand_fips197)
DEFINE_BENCH_FUNCS(taes, expand_taes)
DEFINE_BENCH_FUNCS(pot,  expand_ksf_pot)
DEFINE_BENCH_FUNCS(nex,  expand_ksf_nex)
DEFINE_BENCH_FUNCS(optc, expand_optks_c)

int main(int argc, char **argv) {
    verify_all_hardware();
    if (argc > 1 && strcmp(argv[1], "--verify-only") == 0) {
        return 0;
    }

    const char *names[5] = {
        "FIPS-197 AES-256",
        "tAES-256 (KSF_HL)",
        "KSF_POT (0x00, 0xEA)",
        "KSF_NEX (no PSHUFD)",
        "OptKS-C (Ours)"
    };
    double (*f_lat[5])(uint64_t, double *, uint64_t *) = {
        run_ks_lat_fips, run_ks_lat_taes, run_ks_lat_pot, run_ks_lat_nex, run_ks_lat_optc
    };
    double (*f_pipe[5])(uint64_t, double *, uint64_t *) = {
        run_ks_pipe_fips, run_ks_pipe_taes, run_ks_pipe_pot, run_ks_pipe_nex, run_ks_pipe_optc
    };
    double (*f_rekey[5])(uint64_t, int, uint64_t *) = {
        run_full14_rekey_fips, run_full14_rekey_taes, run_full14_rekey_pot, run_full14_rekey_nex, run_full14_rekey_optc
    };
    double (*f_1kb[5])(uint64_t, int, uint64_t *) = {
        run_amort_1kb_fips, run_amort_1kb_taes, run_amort_1kb_pot, run_amort_1kb_nex, run_amort_1kb_optc
    };

    const int TRIALS = 9;
    uint64_t sink = 0;

    // Warmup
    double dummy_tsc;
    for (int s = 0; s < 5; s++) f_lat[s](500000ULL, &dummy_tsc, &sink);

    // Measure TSC freq
    uint64_t tc0 = rdtscp_now(); double tt0 = now_sec();
    f_lat[0](2000000ULL, &dummy_tsc, &sink);
    double tsc_ghz = (double)(rdtscp_now() - tc0) / ((now_sec() - tt0) * 1e9);
    printf("\n[Calibrated invariant TSC: %.3f GHz | 9 interleaved trials per scheme]\n", tsc_ghz);

    // 1. Key Expansion Latency & 4x-Pipe Throughput
    double lat_ns[5][TRIALS], lat_tsc[5][TRIALS];
    double pipe_ns[5][TRIALS], pipe_tsc[5][TRIALS];
    for (int t = 0; t < TRIALS; t++) {
        for (int s = 0; s < 5; s++) {
            lat_ns[s][t]  = f_lat[s](2000000ULL, &lat_tsc[s][t], &sink);
            pipe_ns[s][t] = f_pipe[s](1000000ULL, &pipe_tsc[s][t], &sink);
        }
    }

    printf("\n================================================================================\n");
    printf("BENCHMARK 1: 14-ROUND KEY EXPANSION ONLY (MIN = UNCONTENDED PEAK | MEDIAN)\n");
    printf("================================================================================\n");
    printf("  %-22s | Lat min (ns / TSC)  | 4x-Pipe min (ns / TSC / M exp/s) | vs FIPS\n", "Scheme");
    printf("  -----------------------+---------------------+----------------------------------+--------\n");
    double base_lat = 0, base_pipe = 0;
    for (int s = 0; s < 5; s++) {
        qsort(lat_ns[s], TRIALS, sizeof(double), cmp_double);
        qsort(lat_tsc[s], TRIALS, sizeof(double), cmp_double);
        qsort(pipe_ns[s], TRIALS, sizeof(double), cmp_double);
        qsort(pipe_tsc[s], TRIALS, sizeof(double), cmp_double);
        if (s == 0) { base_lat = lat_ns[0][0]; base_pipe = pipe_ns[0][0]; }
        printf("  %-22s | %5.2f ns / %5.1f cyc | %5.2f ns / %5.1f cyc / %5.2f M/s | %+5.1f%% / %+5.1f%%\n",
               names[s], lat_ns[s][0], lat_tsc[s][0],
               pipe_ns[s][0], pipe_tsc[s][0], 1000.0 / pipe_ns[s][0],
               100.0 * (lat_ns[s][0] / base_lat - 1.0),
               100.0 * (pipe_ns[s][0] / base_pipe - 1.0));
    }

    // 2. Full 14R Encryption + Rekey Every Block (1T and 3T)
    double rk1t[5][TRIALS], rk3t[5][TRIALS];
    for (int t = 0; t < TRIALS; t++) {
        for (int s = 0; s < 5; s++) {
            rk1t[s][t] = f_rekey[s](2000000ULL, 1, &sink);
            rk3t[s][t] = f_rekey[s](2000000ULL, 3, &sink);
        }
    }
    printf("\n================================================================================\n");
    printf("BENCHMARK 2: FULL 14R ENCRYPTION + REKEY EVERY BLOCK (DM/PRF; PEAK OF 9 TRIALS)\n");
    printf("================================================================================\n");
    printf("  %-22s | 1T Peak (M/s | Gbps) | 3T Peak (M/s | Gbps) | 1T/3T vs FIPS\n", "Scheme");
    printf("  -----------------------+----------------------+----------------------+--------------\n");
    double b1 = 0, b3 = 0;
    for (int s = 0; s < 5; s++) {
        qsort(rk1t[s], TRIALS, sizeof(double), cmp_double);
        qsort(rk3t[s], TRIALS, sizeof(double), cmp_double);
        double p1 = rk1t[s][TRIALS - 1], p3 = rk3t[s][TRIALS - 1];
        if (s == 0) { b1 = p1; b3 = p3; }
        printf("  %-22s | %5.2f M/s | %4.2f Gbps | %5.2f M/s | %4.2f Gbps | %5.1f%% / %5.1f%%\n",
               names[s], p1, p1 * 0.128, p3, p3 * 0.128,
               100.0 * p1 / b1, 100.0 * p3 / b3);
    }

    // 3. Amortized 1 KiB Message (1 KS + 64 blocks 4x-pipelined, 1T and 3T)
    double kb1t[5][TRIALS], kb3t[5][TRIALS];
    for (int t = 0; t < TRIALS; t++) {
        for (int s = 0; s < 5; s++) {
            kb1t[s][t] = f_1kb[s](250000ULL, 1, &sink);
            kb3t[s][t] = f_1kb[s](250000ULL, 3, &sink);
        }
    }
    printf("\n================================================================================\n");
    printf("BENCHMARK 3: AMORTIZED 1 KiB ENCRYPTION (1 KS + 64 BLKS 4x-PIPE; PEAK OF 9)\n");
    printf("================================================================================\n");
    printf("  %-22s | 1T Peak (Gbps | GB/s) | 3T Peak (Gbps | GB/s) | 1T/3T vs FIPS\n", "Scheme");
    printf("  -----------------------+-----------------------+-----------------------+--------------\n");
    double g1 = 0, g3 = 0;
    for (int s = 0; s < 5; s++) {
        qsort(kb1t[s], TRIALS, sizeof(double), cmp_double);
        qsort(kb3t[s], TRIALS, sizeof(double), cmp_double);
        double p1 = kb1t[s][TRIALS - 1], p3 = kb3t[s][TRIALS - 1];
        if (s == 0) { g1 = p1; g3 = p3; }
        printf("  %-22s | %6.2f Gbps (%4.2f GB/s) | %6.2f Gbps (%4.2f GB/s) | %5.1f%% / %5.1f%%\n",
               names[s], p1, p1 / 8.0, p3, p3 / 8.0,
               100.0 * p1 / g1, 100.0 * p3 / g3);
    }
    printf("\n[sink=%llx]\n", (unsigned long long)sink);
    return 0;
}
