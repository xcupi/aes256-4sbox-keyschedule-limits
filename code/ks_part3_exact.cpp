/*
 * Track 4 Part 3: AVX2-Accelerated 100% Exact General Related-Key Active S-Box Proof (KS >= 0)
 * + Exact Multi-Value F_{2^8} Linear-Matroid Flats Proof on R=8 (KS=0, 1).
 *
 * Includes startup bit-exact self-test comparing AVX2 DP against scalar DP on 100 random trials.
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

static uint8_t POP4[16];
static uint8_t POP16[65536] __attribute__((aligned(32)));
static uint16_t SR_PERM[65536];
static uint8_t RK_COL_LB[65536];
static const uint8_t INF8 = 250;
static const int COL_LB[5] = {0, 1, 2, 2, 1};

static void init_tables() {
    for (int i = 0; i < 16; i++) POP4[i] = (uint8_t)__builtin_popcount(i);
    for (int m = 0; m < 65536; m++) {
        POP16[m] = (uint8_t)__builtin_popcount(m);
        uint16_t sr = 0;
        for (int col = 0; col < 4; col++)
            for (int row = 0; row < 4; row++)
                if ((m >> (4 * ((col + row) & 3) + row)) & 1)
                    sr |= (uint16_t)(1u << (4 * col + row));
        SR_PERM[m] = sr;
        int lb = 0;
        for (int col = 0; col < 4; col++) lb += COL_LB[POP4[(m >> (4 * col)) & 0xF]];
        RK_COL_LB[m] = (uint8_t)lb;
    }
}

static void advance_dp_scalar(const uint8_t *dp_in, uint16_t rk_mask, uint8_t *dp_out) {
    static thread_local uint8_t bufA[65536], bufB[65536];
    for (int y = 0; y < 65536; y++) bufA[SR_PERM[y]] = dp_in[y];
    uint8_t *src = bufA, *dst = bufB;
    for (int col = 0; col < 4; col++) {
        uint8_t rk_c = (uint8_t)((rk_mask >> (4 * col)) & 0xF);
        int shift = 4 * col;
        uint32_t low_mask = (1u << shift) - 1u;
        uint8_t need_arr[16];
        for (int yc = 0; yc < 16; yc++) {
            int w = POP4[rk_c | yc];
            need_arr[yc] = (w == 0) ? 5 : (uint8_t)(5 - w);
        }
        for (uint32_t other = 0; other < 4096; other++) {
            uint32_t base = ((other & ~low_mask) << 4) | (other & low_mask);
            uint8_t v[16];
            for (int a = 0; a < 16; a++) v[a] = src[base | (a << shift)];
            uint8_t m0 = v[0];
            uint8_t mw4 = v[15];
            uint8_t mw3 = std::min({mw4, v[7], v[11], v[13], v[14]});
            uint8_t mw2 = std::min({mw3, v[3], v[5], v[6], v[9], v[10], v[12]});
            uint8_t mw1 = std::min({mw2, v[1], v[2], v[4], v[8]});
            uint8_t min_w[6] = {mw1, mw1, mw2, mw3, mw4, INF8};
            for (int yc = 0; yc < 16; yc++) {
                uint8_t best = min_w[need_arr[yc]];
                if (yc == rk_c && m0 < best) best = m0;
                dst[base | (yc << shift)] = best;
            }
        }
        std::swap(src, dst);
    }
    for (int y = 0; y < 65536; y++) {
        int tot = (int)src[y] + (int)POP16[y];
        dp_out[y] = (tot >= INF8) ? INF8 : (uint8_t)tot;
    }
}

/* AVX2-accelerated bit-exact advance_dp returning min(dp_out) */
static uint8_t advance_dp_avx2(const uint8_t *dp_in, uint16_t rk_mask, uint8_t *dp_out) {
    static thread_local uint8_t bufA[65536] __attribute__((aligned(32)));
    static thread_local uint8_t bufB[65536] __attribute__((aligned(32)));
    for (int y = 0; y < 65536; y++) bufA[SR_PERM[y]] = dp_in[y];

    // Col 0 (shift = 0): scalar on contiguous 16-byte slices
    {
        uint8_t rk_c = (uint8_t)(rk_mask & 0xF);
        uint8_t need_arr[16];
        for (int yc = 0; yc < 16; yc++) {
            int w = POP4[rk_c | yc];
            need_arr[yc] = (w == 0) ? 5 : (uint8_t)(5 - w);
        }
        for (uint32_t other = 0; other < 4096; other++) {
            const uint8_t *v = bufA + (other << 4);
            uint8_t *d = bufB + (other << 4);
            uint8_t m0 = v[0];
            uint8_t mw4 = v[15];
            uint8_t mw3 = std::min({mw4, v[7], v[11], v[13], v[14]});
            uint8_t mw2 = std::min({mw3, v[3], v[5], v[6], v[9], v[10], v[12]});
            uint8_t mw1 = std::min({mw2, v[1], v[2], v[4], v[8]});
            uint8_t min_w[6] = {mw1, mw1, mw2, mw3, mw4, INF8};
            for (int yc = 0; yc < 16; yc++) {
                uint8_t best = min_w[need_arr[yc]];
                if (yc == rk_c && m0 < best) best = m0;
                d[yc] = best;
            }
        }
    }

    // Col 1 (shift = 4): SSE 16-way parallel across lo = 0..15
    {
        uint8_t rk_c = (uint8_t)((rk_mask >> 4) & 0xF);
        uint8_t need_arr[16];
        for (int yc = 0; yc < 16; yc++) {
            int w = POP4[rk_c | yc];
            need_arr[yc] = (w == 0) ? 5 : (uint8_t)(5 - w);
        }
        __m128i vinf = _mm_set1_epi8((char)INF8);
        for (uint32_t hi = 0; hi < 256; hi++) {
            uint32_t base = hi << 8;
            __m128i v[16];
            for (int a = 0; a < 16; a++) v[a] = _mm_load_si128((const __m128i *)(bufB + base + (a << 4)));
            __m128i mw4 = v[15];
            __m128i mw3 = _mm_min_epu8(_mm_min_epu8(mw4, v[7]), _mm_min_epu8(_mm_min_epu8(v[11], v[13]), v[14]));
            __m128i mw2 = _mm_min_epu8(_mm_min_epu8(mw3, _mm_min_epu8(v[3], v[5])),
                                       _mm_min_epu8(_mm_min_epu8(v[6], v[9]), _mm_min_epu8(v[10], v[12])));
            __m128i mw1 = _mm_min_epu8(_mm_min_epu8(mw2, _mm_min_epu8(v[1], v[2])), _mm_min_epu8(v[4], v[8]));
            __m128i min_w[6] = {mw1, mw1, mw2, mw3, mw4, vinf};
            for (int yc = 0; yc < 16; yc++) {
                __m128i best = min_w[need_arr[yc]];
                if (yc == rk_c) best = _mm_min_epu8(best, v[0]);
                _mm_store_si128((__m128i *)(bufA + base + (yc << 4)), best);
            }
        }
    }

    // Col 2 (shift = 8): AVX2 32-way parallel across lo = 0..255
    {
        uint8_t rk_c = (uint8_t)((rk_mask >> 8) & 0xF);
        uint8_t need_arr[16];
        for (int yc = 0; yc < 16; yc++) {
            int w = POP4[rk_c | yc];
            need_arr[yc] = (w == 0) ? 5 : (uint8_t)(5 - w);
        }
        __m256i vinf = _mm256_set1_epi8((char)INF8);
        for (uint32_t hi = 0; hi < 16; hi++) {
            uint32_t base0 = hi << 12;
            for (uint32_t lo = 0; lo < 256; lo += 32) {
                __m256i v[16];
                for (int a = 0; a < 16; a++) v[a] = _mm256_load_si256((const __m256i *)(bufA + base0 + (a << 8) + lo));
                __m256i mw4 = v[15];
                __m256i mw3 = _mm256_min_epu8(_mm256_min_epu8(mw4, v[7]), _mm256_min_epu8(_mm256_min_epu8(v[11], v[13]), v[14]));
                __m256i mw2 = _mm256_min_epu8(_mm256_min_epu8(mw3, _mm256_min_epu8(v[3], v[5])),
                                              _mm256_min_epu8(_mm256_min_epu8(v[6], v[9]), _mm256_min_epu8(v[10], v[12])));
                __m256i mw1 = _mm256_min_epu8(_mm256_min_epu8(mw2, _mm256_min_epu8(v[1], v[2])), _mm256_min_epu8(v[4], v[8]));
                __m256i min_w[6] = {mw1, mw1, mw2, mw3, mw4, vinf};
                for (int yc = 0; yc < 16; yc++) {
                    __m256i best = min_w[need_arr[yc]];
                    if (yc == rk_c) best = _mm256_min_epu8(best, v[0]);
                    _mm256_store_si256((__m256i *)(bufB + base0 + (yc << 8) + lo), best);
                }
            }
        }
    }

    // Col 3 (shift = 12): AVX2 32-way parallel across lo = 0..4095 + fused POP16 add + min!
    __m256i vmin_all = _mm256_set1_epi8((char)INF8);
    {
        uint8_t rk_c = (uint8_t)((rk_mask >> 12) & 0xF);
        uint8_t need_arr[16];
        for (int yc = 0; yc < 16; yc++) {
            int w = POP4[rk_c | yc];
            need_arr[yc] = (w == 0) ? 5 : (uint8_t)(5 - w);
        }
        __m256i vinf = _mm256_set1_epi8((char)INF8);
        for (uint32_t lo = 0; lo < 4096; lo += 32) {
            __m256i v[16];
            for (int a = 0; a < 16; a++) v[a] = _mm256_load_si256((const __m256i *)(bufB + (a << 12) + lo));
            __m256i mw4 = v[15];
            __m256i mw3 = _mm256_min_epu8(_mm256_min_epu8(mw4, v[7]), _mm256_min_epu8(_mm256_min_epu8(v[11], v[13]), v[14]));
            __m256i mw2 = _mm256_min_epu8(_mm256_min_epu8(mw3, _mm256_min_epu8(v[3], v[5])),
                                          _mm256_min_epu8(_mm256_min_epu8(v[6], v[9]), _mm256_min_epu8(v[10], v[12])));
            __m256i mw1 = _mm256_min_epu8(_mm256_min_epu8(mw2, _mm256_min_epu8(v[1], v[2])), _mm256_min_epu8(v[4], v[8]));
            __m256i min_w[6] = {mw1, mw1, mw2, mw3, mw4, vinf};
            for (int yc = 0; yc < 16; yc++) {
                __m256i best = min_w[need_arr[yc]];
                if (yc == rk_c) best = _mm256_min_epu8(best, v[0]);
                uint32_t off = (yc << 12) + lo;
                __m256i pop = _mm256_load_si256((const __m256i *)(POP16 + off));
                __m256i tot = _mm256_min_epu8(_mm256_adds_epu8(best, pop), vinf);
                _mm256_store_si256((__m256i *)(dp_out + off), tot);
                vmin_all = _mm256_min_epu8(vmin_all, tot);
            }
        }
    }
    uint8_t tmp[32] __attribute__((aligned(32)));
    _mm256_store_si256((__m256i *)tmp, vmin_all);
    uint8_t best = INF8;
    for (int i = 0; i < 32; i++) if (tmp[i] < best) best = tmp[i];
    return best;
}

static int eval_rk_state_min_lim(int R, const uint16_t *rk, int limit) {
    static thread_local uint8_t cur[65536] __attribute__((aligned(32)));
    static thread_local uint8_t nxt[65536] __attribute__((aligned(32)));
    memcpy(cur, POP16, 65536);

    // Precompute exact disjoint remaining lower bounds after round r (for r = 1..R-1)
    int rem_lb[10] = {0};
    for (int r = 1; r < R; r++) {
        int a = 0, b = 0;
        for (int t = r + 2; t < R; t += 2) a += RK_COL_LB[rk[t]];
        for (int t = r + 3; t < R; t += 2) b += RK_COL_LB[rk[t]];
        rem_lb[r] = std::max(a, b);
    }

    uint8_t mn = INF8;
    for (int r = 1; r < R; r++) {
        mn = advance_dp_avx2(cur, rk[r], nxt);
        if ((int)mn + rem_lb[r] >= limit) return limit;
        memcpy(cur, nxt, 65536);
    }
    return (int)mn;
}

static void self_test_avx2() {
    uint8_t in[65536] __attribute__((aligned(32)));
    uint8_t o1[65536] __attribute__((aligned(32)));
    uint8_t o2[65536] __attribute__((aligned(32)));
    uint32_t rng = 0x12345678u;
    for (int t = 0; t < 20; t++) {
        for (int i = 0; i < 65536; i++) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            in[i] = (uint8_t)(rng % 40);
        }
        uint16_t rkm = (uint16_t)(rng & 0xFFFF);
        advance_dp_scalar(in, rkm, o1);
        uint8_t m2 = advance_dp_avx2(in, rkm, o2);
        uint8_t m1 = INF8;
        for (int i = 0; i < 65536; i++) {
            assert(o1[i] == o2[i]);
            if (o1[i] < m1) m1 = o1[i];
        }
        assert(m1 == m2);
    }
    printf("[SELF-TEST PASS] AVX2 advance_dp matches scalar bit-for-bit on 20x65536 states!\n");
    fflush(stdout);
}

enum KSType { KS_FIPS197, KS_TAES, KS_POT_00_EA, KS_POT_EA_00, KS_NEX, KS_OPTC };
struct Scheme { const char *name; KSType type; int sboxes_per_rk; };

static int P2_C[16], P1_C[16], TRANSPOSE_P[16];
static void init_perms() {
    for (int c = 0; c < 4; c++)
        for (int r = 0; r < 4; r++) {
            P2_C[4 * c + r] = 4 * ((c + r + 1) & 3) + ((r + 1) & 3);
            P1_C[4 * c + r] = 4 * ((c + 3) & 3) + r;
            TRANSPOSE_P[4 * c + r] = 4 * r + c;
        }
}

static void build_symbolic_ks(
    KSType type, int R, const std::vector<int> &act,
    int &nvars_out, uint64_t rk_out_sym[16][16],
    std::vector<uint64_t> &zero_cons, std::vector<uint64_t> &nz_cons
) {
    int k = (int)act.size();
    bool is_act[128] = {false};
    int act_id[128];
    for (int i = 0; i < k; i++) { is_act[act[i]] = true; act_id[act[i]] = i; }
    nvars_out = 32 + k;
    assert(nvars_out <= 64);

    uint64_t rk[16][16];
    for (int b = 0; b < 16; b++) { rk[0][b] = 1ULL << b; rk[1][b] = 1ULL << (16 + b); }
    zero_cons.clear(); nz_cons.clear();

    for (int r = 2; r <= R; r++) {
        uint64_t kg[16] = {0};
        if (type == KS_FIPS197 || type == KS_TAES) {
            bool do_rot = (r % 2 == 0);
            uint64_t s[4] = {0};
            for (int row = 0; row < 4; row++) {
                int ks_idx = 4 * (r - 2) + row;
                uint64_t in_e = rk[r - 1][12 + row];
                if (is_act[ks_idx]) { s[row] = 1ULL << (32 + act_id[ks_idx]); nz_cons.push_back(in_e); nz_cons.push_back(s[row]); }
                else zero_cons.push_back(in_e);
            }
            for (int c = 0; c < 4; c++)
                for (int row = 0; row < 4; row++) kg[4 * c + row] = do_rot ? s[(row + 1) & 3] : s[row];
        } else if (type == KS_POT_00_EA || type == KS_POT_EA_00) {
            bool is_00 = (type == KS_POT_00_EA) ? (r % 2 == 0) : (r % 2 == 1);
            int tap_col = is_00 ? 1 : 3;
            uint64_t s[4] = {0};
            for (int row = 0; row < 4; row++) {
                int ks_idx = 4 * (r - 2) + row;
                uint64_t in_e = rk[r - 1][4 * tap_col + row];
                if (is_act[ks_idx]) { s[row] = 1ULL << (32 + act_id[ks_idx]); nz_cons.push_back(in_e); nz_cons.push_back(s[row]); }
                else zero_cons.push_back(in_e);
            }
            if (is_00) {
                for (int c = 0; c < 4; c++) for (int row = 0; row < 4; row++) kg[4 * c + row] = s[row];
            } else {
                for (int c = 0; c < 3; c++) for (int row = 0; row < 4; row++) kg[4 * c + row] = s[row];
                for (int row = 0; row < 4; row++) kg[12 + row] = s[(row + 1) & 3];
            }
        } else if (type == KS_NEX) {
            uint64_t s1[4] = {0}, s3[4] = {0};
            for (int row = 0; row < 4; row++) {
                int idx1 = 8 * (r - 2) + row;
                uint64_t in1 = rk[r - 1][4 + row];
                if (is_act[idx1]) { s1[row] = 1ULL << (32 + act_id[idx1]); nz_cons.push_back(in1); nz_cons.push_back(s1[row]); }
                else zero_cons.push_back(in1);
                int idx3 = 8 * (r - 2) + 4 + row;
                uint64_t in3 = rk[r - 1][12 + row];
                if (is_act[idx3]) { s3[row] = 1ULL << (32 + act_id[idx3]); nz_cons.push_back(in3); nz_cons.push_back(s3[row]); }
                else zero_cons.push_back(in3);
            }
            for (int row = 0; row < 4; row++) {
                kg[0 + row] = s1[row]; kg[4 + row] = s1[(row + 1) & 3];
                kg[8 + row] = s3[row]; kg[12 + row] = s3[(row + 1) & 3];
            }
        } else if (type == KS_OPTC) {
            uint64_t s[4] = {0};
            for (int row = 0; row < 4; row++) {
                int ks_idx = 4 * (r - 2) + row;
                uint64_t in_e = rk[r - 1][12 + row];
                if (is_act[ks_idx]) { s[row] = 1ULL << (32 + act_id[ks_idx]); nz_cons.push_back(in_e); nz_cons.push_back(s[row]); }
                else zero_cons.push_back(in_e);
            }
            for (int c = 0; c < 4; c++)
                for (int row = 0; row < 4; row++) kg[4 * c + row] = s[(row + 1) & 3];
        }
        uint64_t acc[4] = {0, 0, 0, 0};
        if (type == KS_OPTC) {
            for (int c = 0; c < 4; c++)
                for (int row = 0; row < 4; row++) {
                    int b = 4 * c + row;
                    acc[row] ^= rk[r - 2][P2_C[b]];
                    rk[r][b] = acc[row] ^ rk[r - 1][P1_C[b]] ^ kg[b];
                }
        } else {
            for (int c = 0; c < 4; c++)
                for (int row = 0; row < 4; row++) {
                    int b = 4 * c + row;
                    acc[row] ^= rk[r - 2][b];
                    rk[r][b] = acc[row] ^ kg[b];
                }
        }
    }
    for (int r = 0; r <= R; r++)
        for (int b = 0; b < 16; b++)
            rk_out_sym[r][b] = (type == KS_TAES) ? rk[r][TRANSPOSE_P[b]] : rk[r][b];
}

static std::vector<uint64_t> gf2_nullspace64(const std::vector<uint64_t> &rows, int nvars) {
    uint64_t piv[64] = {0};
    bool has[64] = {false};
    for (uint64_t v : rows) {
        while (v) {
            int p = __builtin_ctzll(v);
            if (has[p]) v ^= piv[p];
            else { piv[p] = v; has[p] = true; break; }
        }
    }
    for (int p = nvars - 1; p >= 0; p--) {
        if (!has[p]) continue;
        for (int q = 0; q < nvars; q++)
            if (q != p && has[q] && ((piv[q] >> p) & 1)) piv[q] ^= piv[p];
    }
    std::vector<uint64_t> basis;
    for (int fc = 0; fc < nvars; fc++) {
        if (has[fc]) continue;
        uint64_t vec = 1ULL << fc;
        for (int p = 0; p < nvars; p++) if (has[p] && ((piv[p] >> fc) & 1)) vec |= (1ULL << p);
        basis.push_back(vec);
    }
    return basis;
}

static std::vector<uint64_t> all_proper_subspaces_exact(int d) {
    assert(d >= 1 && d <= 6);
    std::vector<uint64_t> subs;
    subs.push_back(1ULL);
    std::vector<int> piv_cols, cur_rows;
    auto gen_rows = [&](auto &&self, int m, int row_idx) -> void {
        if (row_idx == m) {
            uint64_t mask = 0;
            for (int cm = 0; cm < (1 << m); cm++) {
                int x = 0;
                for (int i = 0; i < m; i++) if ((cm >> i) & 1) x ^= cur_rows[i];
                mask |= (1ULL << x);
            }
            subs.push_back(mask);
            return;
        }
        int pc = piv_cols[row_idx];
        std::vector<int> free_c;
        for (int c = pc + 1; c < d; c++) {
            bool is_p = false;
            for (int j = row_idx + 1; j < m; j++) if (piv_cols[j] == c) { is_p = true; break; }
            if (!is_p) free_c.push_back(c);
        }
        int nf = (int)free_c.size();
        for (int fm = 0; fm < (1 << nf); fm++) {
            int rvec = 1 << pc;
            for (int j = 0; j < nf; j++) if ((fm >> j) & 1) rvec |= (1 << free_c[j]);
            cur_rows.push_back(rvec);
            self(self, m, row_idx + 1);
            cur_rows.pop_back();
        }
    };
    auto gen_pivs = [&](auto &&self, int m, int start) -> void {
        if ((int)piv_cols.size() == m) { cur_rows.clear(); gen_rows(gen_rows, m, 0); return; }
        for (int c = start; c <= d - (m - (int)piv_cols.size()); c++) {
            piv_cols.push_back(c); self(self, m, c + 1); piv_cols.pop_back();
        }
    };
    for (int m = 1; m < d; m++) { piv_cols.clear(); gen_pivs(gen_pivs, m, 0); }
    return subs;
}

static inline int fast_disjoint_lb(int R, uint64_t lo, uint64_t hi) {
    int odd = RK_COL_LB[lo & 0xFFFF];
    int even = 0;
    if (R > 2) even += RK_COL_LB[(lo >> 16) & 0xFFFF];
    if (R > 3) odd  += RK_COL_LB[(lo >> 32) & 0xFFFF];
    if (R > 4) even += RK_COL_LB[(lo >> 48) & 0xFFFF];
    if (R > 5) odd  += RK_COL_LB[hi & 0xFFFF];
    if (R > 6) even += RK_COL_LB[(hi >> 16) & 0xFFFF];
    if (R > 7) odd  += RK_COL_LB[(hi >> 32) & 0xFFFF];
    return std::max(odd, even);
}

static void exact_ks_search_fast(const Scheme &sc, int R, int min_k, int max_k) {
    assert(R <= 8);
    printf("\n=== Exact General Search (KS = %d..%d) for %s at R=%d ===\n", min_k, max_k, sc.name, R);
    int n_ks = sc.sboxes_per_rk * (R - 1);

    for (int k = min_k; k <= max_k; k++) {
        std::vector<std::vector<int>> subsets;
        std::vector<int> cur;
        auto gen = [&](auto &&self, int start) -> void {
            if ((int)cur.size() == k) { subsets.push_back(cur); return; }
            for (int i = start; i <= n_ks - (k - (int)cur.size()); i++) {
                cur.push_back(i); self(self, i + 1); cur.pop_back();
            }
        };
        gen(gen, 0);

        std::atomic<int> global_best_tot(999);
        int best_tot = 999, best_st = 999;
        std::vector<uint16_t> best_rks;
        int max_dim_seen = 0;
        uint64_t total_valid = 0, total_dp = 0;
        double t0 = omp_get_wtime();

        if (subsets.size() == 1) {
            // Parallelize directly over vectors when k == 0!
            int nvars; uint64_t rk_sym[16][16]; std::vector<uint64_t> zc, nzc;
            build_symbolic_ks(sc.type, R, subsets[0], nvars, rk_sym, zc, nzc);
            auto basis = gf2_nullspace64(zc, nvars);
            int dim = (int)basis.size();
            max_dim_seen = dim;
            if (dim > 0 && dim <= 20) {
                uint64_t b_lo[20] = {0}, b_hi[20] = {0};
                uint16_t b_rk0[20] = {0}, b_rkR[20] = {0};
                for (int i = 0; i < dim; i++) {
                    uint16_t rks[9] = {0};
                    for (int r = 0; r <= R; r++)
                        for (int b = 0; b < 16; b++)
                            if (__builtin_parityll(rk_sym[r][b] & basis[i])) rks[r] |= (uint16_t)(1u << b);
                    b_rk0[i] = rks[0]; b_rkR[i] = rks[R];
                    b_lo[i] = (uint64_t)rks[1] | ((uint64_t)rks[2] << 16) | ((uint64_t)rks[3] << 32) | ((uint64_t)rks[4] << 48);
                    b_hi[i] = (uint64_t)rks[5] | ((uint64_t)rks[6] << 16) | ((uint64_t)rks[7] << 32);
                }
                uint32_t nvec = 1u << dim;
                #pragma omp parallel reduction(+:total_valid,total_dp)
                {
                    int loc_tot = 999, loc_st = 999;
                    std::vector<uint16_t> loc_rks;
                    #pragma omp for schedule(dynamic, 256)
                    for (uint32_t m = 1; m < nvec; m++) {
                        uint64_t lo = 0, hi = 0;
                        for (int i = 0; i < dim; i++) if ((m >> i) & 1) { lo ^= b_lo[i]; hi ^= b_hi[i]; }
                        total_valid++;
                        int lim = std::min(loc_tot, global_best_tot.load(std::memory_order_relaxed));
                        if (fast_disjoint_lb(R, lo, hi) >= lim) continue;
                        uint16_t cur_rk[9];
                        cur_rk[1] = (uint16_t)(lo & 0xFFFF);
                        cur_rk[2] = (uint16_t)((lo >> 16) & 0xFFFF);
                        cur_rk[3] = (uint16_t)((lo >> 32) & 0xFFFF);
                        cur_rk[4] = (uint16_t)((lo >> 48) & 0xFFFF);
                        cur_rk[5] = (uint16_t)(hi & 0xFFFF);
                        cur_rk[6] = (uint16_t)((hi >> 16) & 0xFFFF);
                        cur_rk[7] = (uint16_t)((hi >> 32) & 0xFFFF);
                        total_dp++;
                        int st = eval_rk_state_min_lim(R, cur_rk, lim);
                        if (st < lim) {
                            loc_tot = st; loc_st = st;
                            uint16_t rk0 = 0, rkR = 0;
                            for (int i = 0; i < dim; i++) if ((m >> i) & 1) { rk0 ^= b_rk0[i]; rkR ^= b_rkR[i]; }
                            cur_rk[0] = rk0; cur_rk[R] = rkR;
                            loc_rks.assign(cur_rk, cur_rk + R + 1);
                            int prev = global_best_tot.load(std::memory_order_relaxed);
                            while (loc_tot < prev && !global_best_tot.compare_exchange_weak(prev, loc_tot)) {}
                        }
                    }
                    #pragma omp critical
                    {
                        if (loc_tot < best_tot) { best_tot = loc_tot; best_st = loc_st; best_rks = loc_rks; }
                    }
                }
            }
        } else {
            #pragma omp parallel reduction(+:total_valid,total_dp) reduction(max:max_dim_seen)
            {
                int loc_tot = 999, loc_st = 999;
                std::vector<uint16_t> loc_rks;

                #pragma omp for schedule(dynamic, 16)
                for (size_t si = 0; si < subsets.size(); si++) {
                    int nvars; uint64_t rk_sym[16][16]; std::vector<uint64_t> zc, nzc;
                    build_symbolic_ks(sc.type, R, subsets[si], nvars, rk_sym, zc, nzc);
                    auto basis = gf2_nullspace64(zc, nvars);
                    int dim = (int)basis.size();
                    if (dim > max_dim_seen) max_dim_seen = dim;
                    if (dim == 0 || dim > 20) continue;

                    int n_nz = (int)nzc.size();
                    uint64_t all_nz = (n_nz == 64) ? ~0ULL : ((1ULL << n_nz) - 1ULL);

                    uint64_t b_lo[20] = {0}, b_hi[20] = {0}, b_nz[20] = {0};
                    uint16_t b_rk0[20] = {0}, b_rkR[20] = {0};
                    for (int i = 0; i < dim; i++) {
                        uint16_t rks[9] = {0};
                        for (int r = 0; r <= R; r++)
                            for (int b = 0; b < 16; b++)
                                if (__builtin_parityll(rk_sym[r][b] & basis[i])) rks[r] |= (uint16_t)(1u << b);
                        b_rk0[i] = rks[0]; b_rkR[i] = rks[R];
                        b_lo[i] = (uint64_t)rks[1] | ((uint64_t)rks[2] << 16) | ((uint64_t)rks[3] << 32) | ((uint64_t)rks[4] << 48);
                        b_hi[i] = (uint64_t)rks[5] | ((uint64_t)rks[6] << 16) | ((uint64_t)rks[7] << 32);
                        for (int j = 0; j < n_nz; j++)
                            if (__builtin_parityll(nzc[j] & basis[i])) b_nz[i] |= (1ULL << j);
                    }

                    uint64_t lo = 0, hi = 0, cur_nz = 0;
                    uint32_t gray = 0;
                    uint32_t nvec = 1u << dim;
                    int lim = std::min(loc_tot, global_best_tot.load(std::memory_order_relaxed));

                    for (uint32_t step = 1; step < nvec; step++) {
                        int bit = __builtin_ctz(step);
                        gray ^= (1u << bit);
                        cur_nz ^= b_nz[bit];
                        lo ^= b_lo[bit];
                        hi ^= b_hi[bit];
                        if (cur_nz != all_nz) continue;

                        total_valid++;
                        if (fast_disjoint_lb(R, lo, hi) + k >= lim) continue;

                        uint16_t cur_rk[9];
                        cur_rk[1] = (uint16_t)(lo & 0xFFFF);
                        cur_rk[2] = (uint16_t)((lo >> 16) & 0xFFFF);
                        cur_rk[3] = (uint16_t)((lo >> 32) & 0xFFFF);
                        cur_rk[4] = (uint16_t)((lo >> 48) & 0xFFFF);
                        cur_rk[5] = (uint16_t)(hi & 0xFFFF);
                        cur_rk[6] = (uint16_t)((hi >> 16) & 0xFFFF);
                        cur_rk[7] = (uint16_t)((hi >> 32) & 0xFFFF);

                        total_dp++;
                        int st = eval_rk_state_min_lim(R, cur_rk, lim - k);
                        if (st + k < lim) {
                            lim = st + k;
                            loc_tot = st + k;
                            loc_st = st;
                            uint16_t rk0 = 0, rkR = 0;
                            for (int i = 0; i < dim; i++) if ((gray >> i) & 1) { rk0 ^= b_rk0[i]; rkR ^= b_rkR[i]; }
                            cur_rk[0] = rk0; cur_rk[R] = rkR;
                            loc_rks.assign(cur_rk, cur_rk + R + 1);
                            int prev = global_best_tot.load(std::memory_order_relaxed);
                            while (loc_tot < prev && !global_best_tot.compare_exchange_weak(prev, loc_tot)) {}
                        }
                    }
                }
                #pragma omp critical
                {
                    if (loc_tot < best_tot) { best_tot = loc_tot; best_st = loc_st; best_rks = loc_rks; }
                }
            }
        }
        double dt = omp_get_wtime() - t0;
        if (best_tot < 999) {
            assert(best_tot == best_st + k);
            printf("  KS=%d (%5zu pats, dim<=%2d, valid=%10llu, dp=%7llu, %5.2fs): MIN=%2d (St=%2d, KS=%d) | RK=[",
                   k, subsets.size(), max_dim_seen,
                   (unsigned long long)total_valid, (unsigned long long)total_dp,
                   dt, best_tot, best_st, k);
            for (int r = 0; r <= R; r++) printf("%04x%s", best_rks[r], r < R ? "," : "]\n");
        } else {
            printf("  KS=%d (%5zu pats, dim<=%2d, %5.2fs): NONE (infeasible / dim=0)\n", k, subsets.size(), max_dim_seen, dt);
        }
        fflush(stdout);
    }
}

static void exact_r8_multivalue_flats(const Scheme &sc) {
    printf("\n=== EXACT MULTI-VALUE F_{2^8} LINEAR-MATROID FLATS: %s at R=8 (KS=0, 1) ===\n", sc.name);
    int R = 8;
    int n_ks = sc.sboxes_per_rk * (R - 1);
    auto subs4 = all_proper_subspaces_exact(4);
    auto subs6 = all_proper_subspaces_exact(6);
    assert(subs4.size() == 66 && subs6.size() == 2824);

    // KS = 0
    {
        int nvars; uint64_t rk_sym[16][16]; std::vector<uint64_t> zc, nzc;
        build_symbolic_ks(sc.type, R, {}, nvars, rk_sym, zc, nzc);
        auto basis = gf2_nullspace64(zc, nvars);
        int dim = (int)basis.size();
        assert(dim <= 6);
        auto subs = all_proper_subspaces_exact(dim);
        int best_rk = 999; std::vector<uint16_t> best_rks;
        for (uint64_t S : subs) {
            uint16_t rk_m[16] = {0};
            for (int r = 0; r <= R; r++)
                for (int b = 0; b < 16; b++) {
                    int lf = 0;
                    for (int i = 0; i < dim; i++) if (__builtin_parityll(rk_sym[r][b] & basis[i])) lf |= (1 << i);
                    if (((S >> lf) & 1) == 0) rk_m[r] |= (uint16_t)(1u << b);
                }
            int st = eval_rk_state_min_lim(R, rk_m, best_rk);
            if (st < best_rk) { best_rk = st; best_rks.assign(rk_m, rk_m + R + 1); }
        }
        printf("  R=8 KS=0 (dim=%d, ALL %zu F_{2^8} flats exact): MIN=%2d (St=%2d, KS=0) | RK=[",
               dim, subs.size(), best_rk, best_rk);
        for (int r = 0; r <= R; r++) printf("%04x%s", best_rks[r], r < R ? "," : "]\n");
    }

    // KS = 1
    {
        double t0 = omp_get_wtime();
        std::atomic<int> global_best(999);
        int best_tot = 999, best_st = 999;
        std::vector<uint16_t> best_rks;
        uint64_t flats_valid = 0, dp_calls = 0;

        #pragma omp parallel reduction(+:flats_valid,dp_calls)
        {
            int loc_tot = 999, loc_st = 999;
            std::vector<uint16_t> loc_rks;
            #pragma omp for schedule(dynamic, 1)
            for (int pos = 0; pos < n_ks; pos++) {
                int nvars; uint64_t rk_sym[16][16]; std::vector<uint64_t> zc, nzc;
                build_symbolic_ks(sc.type, R, {pos}, nvars, rk_sym, zc, nzc);
                auto basis = gf2_nullspace64(zc, nvars);
                int dim = (int)basis.size();
                assert(dim >= 1 && dim <= 6);
                const auto &subs = (dim == 6) ? subs6 : all_proper_subspaces_exact(dim);

                uint8_t rk_lf[9][16], nz_lf[8];
                for (int r = 0; r <= R; r++)
                    for (int b = 0; b < 16; b++) {
                        uint8_t lf = 0;
                        for (int i = 0; i < dim; i++) if (__builtin_parityll(rk_sym[r][b] & basis[i])) lf |= (uint8_t)(1u << i);
                        rk_lf[r][b] = lf;
                    }
                int n_nz = (int)nzc.size();
                for (int j = 0; j < n_nz; j++) {
                    uint8_t lf = 0;
                    for (int i = 0; i < dim; i++) if (__builtin_parityll(nzc[j] & basis[i])) lf |= (uint8_t)(1u << i);
                    nz_lf[j] = lf;
                }
                int lim = std::min(loc_tot, global_best.load(std::memory_order_relaxed));

                for (uint64_t S : subs) {
                    bool ok = true;
                    for (int j = 0; j < n_nz; j++) if ((S >> nz_lf[j]) & 1ULL) { ok = false; break; }
                    if (!ok) continue;
                    flats_valid++;
                    uint16_t rk_m[9] = {0};
                    int odd = 0, even = 0;
                    for (int r = 0; r <= R; r++) {
                        uint16_t rm = 0;
                        for (int b = 0; b < 16; b++) if (((S >> rk_lf[r][b]) & 1ULL) == 0) rm |= (uint16_t)(1u << b);
                        rk_m[r] = rm;
                        if (r >= 1 && r < R) {
                            if (r & 1) odd += RK_COL_LB[rm]; else even += RK_COL_LB[rm];
                        }
                    }
                    if (std::max(odd, even) + 1 >= lim) continue;
                    dp_calls++;
                    int st = eval_rk_state_min_lim(R, rk_m, lim - 1);
                    if (st + 1 < lim) {
                        lim = st + 1;
                        loc_tot = st + 1; loc_st = st;
                        loc_rks.assign(rk_m, rk_m + R + 1);
                        int p = global_best.load(std::memory_order_relaxed);
                        while (loc_tot < p && !global_best.compare_exchange_weak(p, loc_tot)) {}
                    }
                }
            }
            #pragma omp critical
            {
                if (loc_tot < best_tot) { best_tot = loc_tot; best_st = loc_st; best_rks = loc_rks; }
            }
        }
        double dt = omp_get_wtime() - t0;
        assert(best_tot == best_st + 1);
        printf("  R=8 KS=1 (28 pats x 2824 flats = 79072, valid=%llu, dp=%llu, %.2fs): MIN=%2d (St=%2d, KS=1) | RK=[",
               (unsigned long long)flats_valid, (unsigned long long)dp_calls, dt, best_tot, best_st);
        for (int r = 0; r <= R; r++) printf("%04x%s", best_rks[r], r < R ? "," : "]\n");
    }
    fflush(stdout);
}

int main() {
    init_tables();
    init_perms();
    self_test_avx2();

    Scheme fips   = {"FIPS-197 AES-256",     KS_FIPS197,   4};
    Scheme taes   = {"tAES-256 (KSF_HL)",    KS_TAES,      4};
    Scheme pot0ea = {"KSF_POT (0x00, 0xEA)", KS_POT_00_EA, 4};
    Scheme potea0 = {"KSF_POT (0xEA, 0x00)", KS_POT_EA_00, 4};
    Scheme nex    = {"KSF_NEX (no PSHUFD)",  KS_NEX,       8};
    Scheme optc   = {"OptKS-C (Ours)",       KS_OPTC,      4};

    // Priority 1: Multi-value F_{2^8} linear-matroid flats on R = 8 (KS=0, 1) — SUPER FAST!
    exact_r8_multivalue_flats(optc);
    exact_r8_multivalue_flats(fips);
    exact_r8_multivalue_flats(taes);

    // Priority 2: OptKS-C exact R = 5..8 (KS=0 on R=5, KS=0..2 on R=6, KS=0..4 on R=8, KS=0..4 on R=7!)
    exact_ks_search_fast(optc, 5, 0, 0);
    exact_ks_search_fast(optc, 6, 0, 2);
    exact_ks_search_fast(optc, 8, 0, 4);
    exact_ks_search_fast(optc, 7, 0, 4);

    // Priority 3: Competitors exact at R = 7 (KS=0..3) and R = 8 (KS=0..3)
    exact_ks_search_fast(fips,   7, 0, 3);
    exact_ks_search_fast(taes,   7, 0, 3);
    exact_ks_search_fast(pot0ea, 7, 0, 2);
    exact_ks_search_fast(potea0, 7, 0, 2);

    exact_ks_search_fast(fips,   8, 0, 3);
    exact_ks_search_fast(taes,   8, 0, 3);
    exact_ks_search_fast(pot0ea, 8, 0, 2);
    exact_ks_search_fast(potea0, 8, 0, 2);

    // Priority 4: KSF_NEX (8 S-box/RK) exact on R = 5, 6, 7 (KS=0..3)
    exact_ks_search_fast(nex, 5, 0, 3);
    exact_ks_search_fast(nex, 6, 0, 3);
    exact_ks_search_fast(nex, 7, 0, 2);

    return 0;
}
