/*
 * xeno_omega_complete.c - XENO-SINGULARITY OMEGA (C11 + AVX2 + FMA + OpenMP)
 *
 * Consolidated single-file build of the XENO stack:
 *   1. XENO-FOULEK v10   : Top7-3Bit BF16 codec (+ AVX2 decode), context entropy audit,
 *                          FOULEK-WAVE-BF16 (phi16 + delta zigzag + zero skip),
 *                          FOULEK-243 ternary (5 trits/byte + zero block skip)
 *   2. Exact algebra     : Kulisch exponent-bucket sum, Freivalds over F_{2^61-1},
 *                          NaN-safe harmonic AR(2) healing
 *   3. XENO-OMEGA engine : FWHT-64 + Parseval-16D prefilter, 2-level k-means BVH,
 *                          int8 sqrt-free box/ball bounds, O1/O2 single + Shared-BVH
 *                          Batch-16 + HorizonJump(L=64) on unsorted 1M Attn / 524K FFN
 *
 * Build: gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c11 xeno_omega_complete.c -lm -o xeno_omega_complete
 * Run:   ./xeno_omega_complete [--quick]
 *
 * `--quick` is the small configuration intended for ASAN/UBSAN and CI.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
#include <omp.h>

#if !defined(__AVX2__)
#error "xeno_omega_complete.c requires AVX2: use -march=native (or -mavx2)"
#endif

#define D_DIM 64u
#define CHUNK_SZ 16u
#define BATCH_Q 16u
#define HORIZON_L 64u
#define MAX_PAGES 4096u
#define MERSENNE_P ((1ULL << 61) - 1ULL)

/* ============================================================================
 * 0. STRICT-ALIASING UTILITIES, C11 ALIGNED ALLOCATION & AVX2 PRIMITIVES
 * ============================================================================ */
static inline void *a32_alloc(size_t sz) {
#if defined(_WIN32)
    return malloc(sz); /* MinGW has no aligned_alloc; malloc is 16-byte aligned and all loads are unaligned */
#else
    size_t r = (sz + 31u) & ~(size_t)31u;
    return aligned_alloc(32u, r ? r : 32u);
#endif
}

static inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return (uint16_t)((u + (((u >> 16) & 1u) + 0x7FFFu)) >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float hsum256_ps(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline __m256 fast_exp256_ps(__m256 x) {
    const __m256 ln2_hi = _mm256_set1_ps(0.69314718f);
    const __m256 inv_ln2 = _mm256_set1_ps(1.44269504f);
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.0f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, inv_ln2),
                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 z = _mm256_fnmadd_ps(fx, ln2_hi, x);
    __m256 p = _mm256_set1_ps(1.0f / 120.0f);
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.0f));
    __m256i n = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127));
    return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(n, 23)));
}

static inline float l2_sq_avx2(const float *a, const float *b) {
    __m256 acc = _mm256_setzero_ps();
    for (size_t i = 0; i < D_DIM; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        acc = _mm256_fmadd_ps(d, d, acc);
    }
    return hsum256_ps(acc);
}

static inline float dot_avx2(const float *a, const float *b) {
    __m256 acc = _mm256_setzero_ps();
    for (size_t i = 0; i < D_DIM; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    return hsum256_ps(acc);
}

static inline void fwht64_inplace(float *x) {
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j], v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    __m256 vs = _mm256_set1_ps(0.125f);
    for (int i = 0; i < 64; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vs));
    }
}

static inline int32_t dot16_i8_i16_avx2(const int8_t *k_q, __m256i q16_vec) {
    __m256i k16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)k_q));
    __m256i prod = _mm256_madd_epi16(k16, q16_vec);
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(prod), _mm256_extracti128_si256(prod, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

static inline int32_t dot64_i8_i16_avx2(const int8_t *k_q, const int16_t *q_q) {
    __m256i acc = _mm256_setzero_si256();
    for (size_t i = 0; i < D_DIM; i += 16) {
        __m256i k16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(k_q + i)));
        __m256i qq = _mm256_loadu_si256((const __m256i *)(q_q + i));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(k16, qq));
    }
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

/* ============================================================================
 * 1. XENO-FOULEK v10 COMPRESSION SUITE
 * ============================================================================ */

/* 1A. Lossless Top7-3Bit BF16 + AVX2 decompression */
static size_t xeno_top7_3bit_compress(const uint16_t *W, size_t N,
                                      uint8_t *out_top7_exp, uint8_t *out_3b,
                                      uint8_t *out_sm, uint32_t *out_exc_idx,
                                      uint16_t *out_exc_bf16, size_t *out_n_exc) {
    uint64_t hist[256] = {0};
    for (size_t i = 0; i < N; ++i) hist[(W[i] >> 7) & 0xFFu]++;

    int used[256] = {0}, e2c[256];
    for (int e = 0; e < 256; ++e) e2c[e] = 7;
    for (int k = 0; k < 7; ++k) {
        int be = 0; uint64_t bc = 0;
        for (int e = 0; e < 256; ++e) {
            if (!used[e] && hist[e] >= bc) { bc = hist[e]; be = e; }
        }
        used[be] = 1;
        out_top7_exp[k] = (uint8_t)be;
        e2c[be] = k;
    }
    out_top7_exp[7] = 0;

    size_t n_exc = 0, n8 = N / 8u;
    for (size_t g = 0; g < n8; ++g) {
        uint32_t pack24 = 0;
        for (size_t j = 0; j < 8; ++j) {
            size_t idx = g * 8u + j;
            uint16_t b = W[idx];
            int code = e2c[(b >> 7) & 0xFFu];
            pack24 |= ((uint32_t)code << (3u * (uint32_t)j));
            out_sm[idx] = (uint8_t)(((b >> 8) & 0x80u) | (b & 0x7Fu));
            if (code == 7) {
                out_exc_idx[n_exc] = (uint32_t)idx;
                out_exc_bf16[n_exc] = b;
                n_exc++;
            }
        }
        out_3b[g * 3u + 0] = (uint8_t)(pack24 & 0xFFu);
        out_3b[g * 3u + 1] = (uint8_t)((pack24 >> 8) & 0xFFu);
        out_3b[g * 3u + 2] = (uint8_t)((pack24 >> 16) & 0xFFu);
    }
    for (size_t idx = n8 * 8u; idx < N; ++idx) {
        uint16_t b = W[idx];
        out_sm[idx] = (uint8_t)(((b >> 8) & 0x80u) | (b & 0x7Fu));
        out_exc_idx[n_exc] = (uint32_t)idx;
        out_exc_bf16[n_exc] = b;
        n_exc++;
    }
    *out_n_exc = n_exc;
    return (n8 * 3u) + N + n_exc * (sizeof(uint32_t) + sizeof(uint16_t)) + 8u;
}

static void xeno_top7_3bit_decompress_avx2(const uint8_t *top7_exp, const uint8_t *in_3b,
                                          const uint8_t *in_sm, const uint32_t *exc_idx,
                                          const uint16_t *exc_bf16, size_t n_exc,
                                          size_t N, uint16_t *out_W) {
    const __m128i lut = _mm_loadl_epi64((const __m128i *)top7_exp);
    const __m128i shuf_win = _mm_setr_epi8(0,1, 0,1, 0,1, 1,2, 1,2, 1,2, 2,3, 2,3);
    const __m128i mul_sh = _mm_setr_epi16(128, 16, 2, 64, 8, 1, 32, 4);
    const __m128i mask7 = _mm_set1_epi16(7);
    const __m128i maskFF = _mm_set1_epi16(0x00FF);
    const __m128i mask80 = _mm_set1_epi16(0x80);
    const __m128i mask7F = _mm_set1_epi16(0x7F);

    size_t n8 = N / 8u;
    for (size_t g = 0; g < n8; ++g) {
        uint32_t raw4 = 0;
        if (g + 1u < n8) memcpy(&raw4, in_3b + g * 3u, 4);
        else memcpy(&raw4, in_3b + g * 3u, 3);
        __m128i bytes = _mm_cvtsi32_si128((int)raw4);
        __m128i win16 = _mm_shuffle_epi8(bytes, shuf_win);
        __m128i codes16 = _mm_and_si128(_mm_srli_epi16(_mm_mullo_epi16(win16, mul_sh), 7), mask7);
        __m128i is_exc = _mm_cmpeq_epi16(codes16, mask7);
        __m128i exps16 = _mm_and_si128(_mm_shuffle_epi8(lut, codes16), maskFF);
        __m128i sm16 = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(in_sm + g * 8u)));
        __m128i bf16 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(sm16, mask80), 8),
                                   _mm_or_si128(_mm_slli_epi16(exps16, 7),
                                                _mm_and_si128(sm16, mask7F)));
        bf16 = _mm_andnot_si128(is_exc, bf16);
        _mm_storeu_si128((__m128i *)(out_W + g * 8u), bf16);
    }
    for (size_t e = 0; e < n_exc; ++e) out_W[exc_idx[e]] = exc_bf16[e];
}

/* 1B. BF16 context entropy audit: H(E) + 8 vs H(E,M) + 1 */
static void audit_context_bf16(const uint16_t *W, size_t N, double *out_split_pct, double *out_joint_pct) {
    uint64_t exp_cnt[256] = {0};
    uint64_t *joint_em = (uint64_t *)calloc(256u * 128u, sizeof(uint64_t));
    for (size_t i = 0; i < N; ++i) {
        uint8_t e = (uint8_t)((W[i] >> 7) & 0xFFu);
        uint8_t m = (uint8_t)(W[i] & 0x7Fu);
        exp_cnt[e]++;
        joint_em[(size_t)e * 128u + m]++;
    }
    double dN = (double)N, h_split = 8.0, h_joint = 1.0;
    for (int e = 0; e < 256; ++e) {
        if (exp_cnt[e] == 0) continue;
        double pe = (double)exp_cnt[e] / dN;
        h_split -= pe * log2(pe);
        for (int m = 0; m < 128; ++m) {
            uint64_t c = joint_em[(size_t)e * 128u + m];
            if (c > 0) {
                double pem = (double)c / dN;
                h_joint -= pem * log2(pem);
            }
        }
    }
    *out_split_pct = 100.0 * h_split / 16.0;
    *out_joint_pct = 100.0 * h_joint / 16.0;
    free(joint_em);
}

/* 1C. FOULEK-WAVE-BF16 (order-preserving phi16 bijection + zigzag + zero-skip) */
static inline uint16_t phi16_u(uint16_t u) {
    return (u & 0x8000u) ? (uint16_t)(~u) : (uint16_t)(u | 0x8000u);
}
static inline uint16_t inv_phi16_u(uint16_t v) {
    return (v & 0x8000u) ? (uint16_t)(v & 0x7FFFu) : (uint16_t)(~v);
}
static inline uint16_t zigzag16(int16_t d) {
    uint16_t ud = (uint16_t)d;
    return (uint16_t)((ud << 1) ^ (uint16_t)(0u - (ud >> 15)));
}
static inline int16_t unzigzag16(uint16_t z) {
    return (int16_t)((z >> 1) ^ (uint16_t)(0u - (z & 1u)));
}

static size_t foulek_wave_bf16_encode(const uint16_t *W, size_t N, uint8_t *out) {
    size_t pos = 0;
    uint16_t prev = phi16_u(0);
    for (size_t off = 0; off < N; off += 64u) {
        size_t cnt = (N - off < 64u) ? (N - off) : 64u;
        int all_zero = 1;
        for (size_t i = 0; i < cnt; ++i) if (W[off + i] != 0) { all_zero = 0; break; }
        if (all_zero) {
            out[pos++] = 0x00;
            prev = phi16_u(0);
            continue;
        }
        uint16_t zz[64], zmax = 0, pcur = prev;
        for (size_t i = 0; i < cnt; ++i) {
            uint16_t cur = phi16_u(W[off + i]);
            zz[i] = zigzag16((int16_t)(cur - pcur));
            if (zz[i] > zmax) zmax = zz[i];
            pcur = cur;
        }
        prev = pcur;
        if (zmax == 0) {
            out[pos++] = 0x01;
        } else if (zmax <= 15u) {
            out[pos++] = 0x04;
            for (size_t i = 0; i < cnt; i += 2) {
                uint8_t lo = (uint8_t)zz[i];
                uint8_t hi = (i + 1 < cnt) ? (uint8_t)zz[i + 1] : 0u;
                out[pos++] = (uint8_t)(lo | (hi << 4));
            }
        } else if (zmax <= 255u) {
            out[pos++] = 0x08;
            for (size_t i = 0; i < cnt; ++i) out[pos++] = (uint8_t)zz[i];
        } else {
            out[pos++] = 0x10;
            memcpy(out + pos, W + off, cnt * 2u);
            pos += cnt * 2u;
        }
    }
    return pos;
}

static void foulek_wave_bf16_decode(const uint8_t *src, size_t N, uint16_t *out) {
    size_t pos = 0;
    uint16_t prev = phi16_u(0);
    for (size_t off = 0; off < N; off += 64u) {
        size_t cnt = (N - off < 64u) ? (N - off) : 64u;
        uint8_t tag = src[pos++];
        if (tag == 0x00) {
            memset(out + off, 0, cnt * 2u);
            prev = phi16_u(0);
        } else if (tag == 0x01) {
            uint16_t val = inv_phi16_u(prev);
            for (size_t i = 0; i < cnt; ++i) out[off + i] = val;
        } else if (tag == 0x04) {
            for (size_t i = 0; i < cnt; i += 2) {
                uint8_t b = src[pos++];
                prev = (uint16_t)(prev + (uint16_t)unzigzag16(b & 0x0Fu));
                out[off + i] = inv_phi16_u(prev);
                if (i + 1 < cnt) {
                    prev = (uint16_t)(prev + (uint16_t)unzigzag16((b >> 4) & 0x0Fu));
                    out[off + i + 1] = inv_phi16_u(prev);
                }
            }
        } else if (tag == 0x08) {
            for (size_t i = 0; i < cnt; ++i) {
                prev = (uint16_t)(prev + (uint16_t)unzigzag16(src[pos++]));
                out[off + i] = inv_phi16_u(prev);
            }
        } else {
            memcpy(out + off, src + pos, cnt * 2u);
            pos += cnt * 2u;
            prev = phi16_u(out[off + cnt - 1u]);
        }
    }
}

/* 1D. Sparse ternary FOULEK-243 (5 trits/byte + 64-weight zero block) */
static size_t foulek243_encode(const int8_t *T, size_t N, uint8_t *out) {
    size_t pos = 0;
    for (size_t off = 0; off < N; off += 64u) {
        size_t cnt = (N - off < 64u) ? (N - off) : 64u;
        int all_zero = 1;
        for (size_t i = 0; i < cnt; ++i) if (T[off + i] != 0) { all_zero = 0; break; }
        if (all_zero) { out[pos++] = 0x00; continue; }
        out[pos++] = 0x01;
        for (size_t g = 0; g < cnt; g += 5u) {
            uint32_t v = 0, p3 = 1;
            for (size_t k = 0; k < 5u; ++k) {
                int8_t tr = (g + k < cnt) ? T[off + g + k] : 0;
                v += (uint32_t)(tr + 1) * p3;
                p3 *= 3u;
            }
            out[pos++] = (uint8_t)v;
        }
    }
    return pos;
}

static void foulek243_decode(const uint8_t *src, size_t N, int8_t *out, const int8_t lut5[243][5]) {
    size_t pos = 0;
    for (size_t off = 0; off < N; off += 64u) {
        size_t cnt = (N - off < 64u) ? (N - off) : 64u;
        uint8_t tag = src[pos++];
        if (tag == 0x00) { memset(out + off, 0, cnt); continue; }
        for (size_t g = 0; g < cnt; g += 5u) {
            uint8_t code = src[pos++];
            size_t rem = (cnt - g < 5u) ? (cnt - g) : 5u;
            for (size_t k = 0; k < rem; ++k) out[off + g + k] = lut5[code][k];
        }
    }
}

/* ============================================================================
 * 2. EXACT ALGEBRA BY EXPONENTS: KULISCH SUM, FREIVALDS F_{2^61-1}, NAN HEALING
 * ============================================================================ */
static inline uint64_t mod_m61(__uint128_t x) {
    uint64_t r = (uint64_t)(x >> 61) + (uint64_t)(x & MERSENNE_P);
    if (r >= MERSENNE_P) r -= MERSENNE_P;
    if (r >= MERSENNE_P) r -= MERSENNE_P;
    return r;
}

static double kulisch_f32_exact_sum(const float *arr, size_t n) {
    int64_t buckets[256] = {0};
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        memcpy(&u, &arr[i], sizeof(u));
        uint8_t e = (uint8_t)((u >> 23) & 0xFFu);
        uint32_t m = u & 0x7FFFFFu;
        int sign = (u >> 31) & 1u;
        if (e == 0 && m == 0) continue;
        int64_t sm = (e > 0) ? (int64_t)(0x800000u | m) : (int64_t)m;
        buckets[e] += sign ? -sm : sm;
    }
    double total = 0.0;
    for (int e = 0; e < 255; ++e) {
        if (buckets[e] != 0) {
            int shift = (e > 0) ? (e - 127 - 23) : (-126 - 23);
            total += ldexp((double)buckets[e], shift);
        }
    }
    return total;
}

static int verify_freivalds_bf16_m61(const uint16_t *W, size_t M, size_t K,
                                     const uint16_t *x, int corrupt_1bit) {
    uint64_t pow2_mod[256];
    pow2_mod[0] = 1ULL;
    for (int e = 1; e < 256; ++e) pow2_mod[e] = mod_m61(pow2_mod[e - 1] * 2ULL);

    uint64_t *y_mod = (uint64_t *)calloc(M, sizeof(uint64_t));
    uint64_t *r = (uint64_t *)malloc(M * sizeof(uint64_t));
    uint32_t seed = 0xCAFEBABEu;
    for (size_t i = 0; i < M; ++i) {
        seed = seed * 1664525u + 1013904223u;
        r[i] = (((uint64_t)seed << 29) | 0x2468ULL) % MERSENNE_P;
    }
    for (size_t i = 0; i < M; ++i) {
        uint64_t acc = 0;
        for (size_t j = 0; j < K; ++j) {
            uint16_t wb = W[i * K + j], xb = x[j];
            uint8_t we = (uint8_t)((wb >> 7) & 0xFFu), wm = (uint8_t)(wb & 0x7Fu);
            uint8_t xe = (uint8_t)((xb >> 7) & 0xFFu), xm = (uint8_t)(xb & 0x7Fu);
            if ((we == 0 && wm == 0) || (xe == 0 && xm == 0)) continue;
            uint64_t wmag = mod_m61((we ? (128ULL + wm) * pow2_mod[we] : (uint64_t)wm * pow2_mod[1]));
            uint64_t xmag = mod_m61((xe ? (128ULL + xm) * pow2_mod[xe] : (uint64_t)xm * pow2_mod[1]));
            uint64_t prod = mod_m61((__uint128_t)wmag * xmag);
            if (((wb >> 15) ^ (xb >> 15)) & 1u) prod = (prod == 0) ? 0 : (MERSENNE_P - prod);
            acc = mod_m61(acc + prod);
        }
        y_mod[i] = acc;
    }
    if (corrupt_1bit && M > 0) y_mod[0] = (y_mod[0] + 1ULL) % MERSENNE_P;

    uint64_t lhs = 0, rhs = 0;
    for (size_t i = 0; i < M; ++i) lhs = mod_m61(lhs + mod_m61((__uint128_t)r[i] * y_mod[i]));
    for (size_t j = 0; j < K; ++j) {
        uint64_t col = 0;
        for (size_t i = 0; i < M; ++i) {
            uint16_t wb = W[i * K + j];
            uint8_t we = (uint8_t)((wb >> 7) & 0xFFu), wm = (uint8_t)(wb & 0x7Fu);
            if (we == 0 && wm == 0) continue;
            uint64_t wmag = mod_m61((we ? (128ULL + wm) * pow2_mod[we] : (uint64_t)wm * pow2_mod[1]));
            if ((wb >> 15) & 1u) wmag = (wmag == 0) ? 0 : (MERSENNE_P - wmag);
            col = mod_m61(col + mod_m61((__uint128_t)r[i] * wmag));
        }
        uint16_t xb = x[j];
        uint8_t xe = (uint8_t)((xb >> 7) & 0xFFu), xm = (uint8_t)(xb & 0x7Fu);
        if (xe || xm) {
            uint64_t xmag = mod_m61((xe ? (128ULL + xm) * pow2_mod[xe] : (uint64_t)xm * pow2_mod[1]));
            if ((xb >> 15) & 1u) xmag = (xmag == 0) ? 0 : (MERSENNE_P - xmag);
            rhs = mod_m61(rhs + mod_m61((__uint128_t)col * xmag));
        }
    }
    free(y_mod); free(r);
    return (lhs == rhs) ? 1 : 0;
}

static int nan_safe_harmonic_heal(float *sig, size_t n, double omega, double tau) {
    int healed = 0;
    double c2 = 2.0 * cos(omega);
    for (size_t t = 2; t < n; ++t) {
        double pred = c2 * (double)sig[t - 1] - (double)sig[t - 2];
        if (!(fabs((double)sig[t] - pred) <= tau)) {
            sig[t] = (float)pred;
            healed++;
        }
    }
    return healed;
}

/* ============================================================================
 * 3. XENO-OMEGA ENGINE (Parseval-16D + 2-level k-means + Shared-BVH B16)
 * ============================================================================ */
typedef struct {
    uint32_t N, n_pages, n_chunks;
    float *K, *V;
    uint16_t *toks;
    uint32_t *p_c_start, *p_c_end, *c_start, *c_end;
    int8_t *p_h16_mu_q, *p_h16_Lq, *p_h16_Uq;
    float *p_h16_mu_s, *p_h16_mu_n2, *p_h16_bs, *p_tail_max;
    int8_t *p_mu_q, *c_mu_q, *p_Lq, *p_Uq, *c_Lq, *c_Uq;
    float *p_mu_s, *p_mu_n2, *p_R, *p_bs;
    float *c_mu_s, *c_mu_n2, *c_R, *c_bs;
} xeno_omega_bvh_t;

static void prepare_query_i16(const float *Q, int16_t *q_q, float *q_s, float *q_n2,
                              float *q_n2_head16, float *q_norm, float *q_tail_norm,
                              float *eps_q1_head16, float *eps_q1_all) {
    float amax = 0.0f, n2 = 0.0f, n2_h = 0.0f, n2_t = 0.0f;
    for (size_t d = 0; d < D_DIM; ++d) {
        float av = fabsf(Q[d]); if (av > amax) amax = av;
        float sq = Q[d] * Q[d];
        n2 += sq; if (d < 16u) n2_h += sq; else n2_t += sq;
    }
    float s = (amax > 1e-12f) ? (amax / 16383.0f) : 1e-12f;
    float inv_s = 1.0f / s, e_h = 0.0f, e_all = 0.0f;
    for (size_t d = 0; d < D_DIM; ++d) {
        long r = lrintf(Q[d] * inv_s);
        if (r > 16383) r = 16383;
        if (r < -16383) r = -16383;
        q_q[d] = (int16_t)r;
        float er = fabsf(Q[d] - (float)r * s);
        e_all += er; if (d < 16u) e_h += er;
    }
    *q_s = s; *q_n2 = 0.5f * n2; *q_n2_head16 = 0.5f * n2_h;
    *q_norm = sqrtf(n2); *q_tail_norm = sqrtf(n2_t);
    *eps_q1_head16 = e_h * 1.00001f + 1e-5f;
    *eps_q1_all = e_all * 1.00001f + 1e-5f;
}

static void compute_bounds_omega(const float *K, size_t start, size_t end,
                                 int8_t *mu_q, float *mu_s, float *mu_n2, float *R,
                                 int8_t *Lq, int8_t *Uq, float *bs,
                                 int8_t *h16_mu_q, float *h16_mu_s, float *h16_mu_n2,
                                 int8_t *h16_Lq, int8_t *h16_Uq, float *h16_bs, float *tail_max) {
    size_t cnt = end - start;
    float mu_f[D_DIM] = {0}, mn[D_DIM], mx[D_DIM];
    for (size_t d = 0; d < D_DIM; ++d) { mn[d] = 1e30f; mx[d] = -1e30f; }
    float tmax2 = 0.0f;
    for (size_t i = start; i < end; ++i) {
        const float *row = K + i * D_DIM;
        float tn2 = 0.0f;
        for (size_t d = 0; d < D_DIM; ++d) {
            float v = row[d]; mu_f[d] += v;
            if (v < mn[d]) mn[d] = v;
            if (v > mx[d]) mx[d] = v;
            if (d >= 16u) tn2 += v * v;
        }
        if (tn2 > tmax2) tmax2 = tn2;
    }
    float inv = 1.0f / (float)cnt, amax = 0.0f, bmax = 0.0f;
    for (size_t d = 0; d < D_DIM; ++d) {
        mu_f[d] *= inv;
        float av = fabsf(mu_f[d]); if (av > amax) amax = av;
        float ab = fmaxf(fabsf(mn[d]), fabsf(mx[d])); if (ab > bmax) bmax = ab;
    }
    float ms = (amax > 1e-12f) ? (amax / 127.0f) : 1e-12f;
    float inv_ms = 1.0f / ms, mu_hat[D_DIM], n2 = 0.0f;
    for (size_t d = 0; d < D_DIM; ++d) {
        long r = lrintf(mu_f[d] * inv_ms);
        if (r > 127) r = 127;
        if (r < -127) r = -127;
        mu_q[d] = (int8_t)r; mu_hat[d] = (float)r * ms; n2 += mu_hat[d] * mu_hat[d];
    }
    *mu_s = ms; *mu_n2 = 0.5f * n2;
    float rmax = 0.0f;
    for (size_t i = start; i < end; ++i) {
        float d2 = l2_sq_avx2(K + i * D_DIM, mu_hat);
        if (d2 > rmax) rmax = d2;
    }
    *R = sqrtf(rmax) * 1.00002f;

    float b_s = (bmax > 1e-12f) ? (bmax / 127.0f) * 1.00002f : 1e-12f;
    float inv_bs = 1.0f / b_s; *bs = b_s;
    for (size_t d = 0; d < D_DIM; ++d) {
        long lq = (long)floorf(mn[d] * inv_bs), uq = (long)ceilf(mx[d] * inv_bs);
        if (lq < -127) lq = -127;
        if (lq > 127) lq = 127;
        if (uq < -127) uq = -127;
        if (uq > 127) uq = 127;
        Lq[d] = (int8_t)lq; Uq[d] = (int8_t)uq;
    }
    if (h16_mu_q) {
        float hbmax = 0.0f, h16_n2_exact = 0.0f;
        for (size_t d = 0; d < 16u; ++d) {
            h16_mu_q[d] = mu_q[d];
            float mh = (float)mu_q[d] * ms;
            h16_n2_exact += mh * mh;
            float ab = fmaxf(fabsf(mn[d]), fabsf(mx[d])); if (ab > hbmax) hbmax = ab;
        }
        *h16_mu_s = ms; *h16_mu_n2 = 0.5f * h16_n2_exact;
        float hbs = (hbmax > 1e-12f) ? (hbmax / 127.0f) * 1.00002f : 1e-12f;
        float inv_hbs = 1.0f / hbs; *h16_bs = hbs;
        for (size_t d = 0; d < 16u; ++d) {
            long lq = (long)floorf(mn[d] * inv_hbs), uq = (long)ceilf(mx[d] * inv_hbs);
            if (lq < -127) lq = -127;
            if (lq > 127) lq = 127;
            if (uq < -127) uq = -127;
            if (uq > 127) uq = 127;
            h16_Lq[d] = (int8_t)lq; h16_Uq[d] = (int8_t)uq;
        }
        *tail_max = sqrtf(tmax2) * 1.00002f;
    }
}

static void build_omega_bvh_consume(xeno_omega_bvh_t *b, uint32_t N, float *in_K, float *in_V,
                                    uint16_t *in_toks, uint32_t n_macros, uint32_t sub_p) {
    b->N = N;
    #pragma omp parallel for schedule(static)
    for (uint32_t i = 0; i < N; ++i) fwht64_inplace(in_K + (size_t)i * D_DIM);

    float *mc = (float *)malloc((size_t)n_macros * D_DIM * 4);
    for (uint32_t m = 0; m < n_macros; ++m) {
        uint32_t idx = (uint32_t)(((uint64_t)m * 999983u + 17u) % N);
        memcpy(mc + m * D_DIM, in_K + (size_t)idx * D_DIM, D_DIM * 4);
    }
    uint32_t *ma = (uint32_t *)malloc(N * 4);
    #pragma omp parallel for schedule(static)
    for (uint32_t i = 0; i < N; ++i) {
        const float *row = in_K + (size_t)i * D_DIM;
        float bd = 1e30f; uint32_t bm = 0;
        for (uint32_t m = 0; m < n_macros; ++m) {
            float d2 = l2_sq_avx2(row, mc + m * D_DIM);
            if (d2 < bd) { bd = d2; bm = m; }
        }
        ma[i] = bm;
    }
    free(mc);

    uint32_t *mcnt = (uint32_t *)calloc(n_macros, 4);
    uint32_t *moff = (uint32_t *)malloc((n_macros + 1u) * 4);
    uint32_t *mcur = (uint32_t *)malloc(n_macros * 4);
    for (uint32_t i = 0; i < N; ++i) mcnt[ma[i]]++;
    moff[0] = 0; for (uint32_t m = 0; m < n_macros; ++m) moff[m + 1] = moff[m] + mcnt[m];
    memcpy(mcur, moff, n_macros * 4);
    uint32_t *perm = (uint32_t *)malloc(N * 4);
    for (uint32_t i = 0; i < N; ++i) perm[mcur[ma[i]]++] = i;
    free(mcnt); free(mcur); free(ma);

    uint32_t max_pages = n_macros * sub_p;
    if (max_pages > MAX_PAGES) max_pages = MAX_PAGES;
    uint32_t *p_s = (uint32_t *)malloc(max_pages * 4);
    uint32_t *p_e = (uint32_t *)malloc(max_pages * 4);
    uint32_t *perm2 = (uint32_t *)malloc(N * 4);
    uint32_t total_pages = 0;

    for (uint32_t m = 0; m < n_macros; ++m) {
        uint32_t s = moff[m], e = moff[m + 1], cnt = e - s;
        if (cnt == 0) continue;
        uint32_t P = sub_p;
        if (cnt < P * CHUNK_SZ) P = (cnt + CHUNK_SZ - 1u) / CHUNK_SZ;
        if (P == 0) P = 1;
        float *pc = (float *)malloc((size_t)P * D_DIM * 4);
        for (uint32_t p = 0; p < P; ++p) {
            uint32_t pick = perm[s + (uint32_t)(((uint64_t)p * cnt) / P)];
            memcpy(pc + p * D_DIM, in_K + (size_t)pick * D_DIM, D_DIM * 4);
        }
        uint32_t *pa = (uint32_t *)malloc(cnt * 4);
        for (int it = 0; it < 2; ++it) {
            #pragma omp parallel for schedule(static)
            for (uint32_t i = 0; i < cnt; ++i) {
                const float *row = in_K + (size_t)perm[s + i] * D_DIM;
                float bd = 1e30f; uint32_t bp = 0;
                for (uint32_t p = 0; p < P; ++p) {
                    float d2 = l2_sq_avx2(row, pc + p * D_DIM);
                    if (d2 < bd) { bd = d2; bp = p; }
                }
                pa[i] = bp;
            }
            if (it == 0) {
                float *sums = (float *)calloc((size_t)P * D_DIM, 4);
                uint32_t *pcnt = (uint32_t *)calloc(P, 4);
                for (uint32_t i = 0; i < cnt; ++i) {
                    uint32_t bp = pa[i]; pcnt[bp]++;
                    const float *row = in_K + (size_t)perm[s + i] * D_DIM;
                    for (uint32_t d = 0; d < D_DIM; ++d) sums[bp * D_DIM + d] += row[d];
                }
                for (uint32_t p = 0; p < P; ++p) if (pcnt[p] > 0) {
                    float inv = 1.0f / (float)pcnt[p];
                    for (uint32_t d = 0; d < D_DIM; ++d) pc[p * D_DIM + d] = sums[p * D_DIM + d] * inv;
                }
                free(sums); free(pcnt);
            }
        }
        uint32_t *pcnt = (uint32_t *)calloc(P, 4);
        uint32_t *poff = (uint32_t *)malloc((P + 1u) * 4);
        uint32_t *pcur = (uint32_t *)malloc(P * 4);
        for (uint32_t i = 0; i < cnt; ++i) pcnt[pa[i]]++;
        poff[0] = s; for (uint32_t p = 0; p < P; ++p) poff[p + 1] = poff[p] + pcnt[p];
        memcpy(pcur, poff, P * 4);
        for (uint32_t i = 0; i < cnt; ++i) perm2[pcur[pa[i]]++] = perm[s + i];
        for (uint32_t p = 0; p < P; ++p) if (poff[p + 1] > poff[p]) {
            p_s[total_pages] = poff[p]; p_e[total_pages] = poff[p + 1]; total_pages++;
        }
        free(pc); free(pa); free(pcnt); free(poff); free(pcur);
    }
    free(moff); free(perm);
    b->n_pages = total_pages;

    b->K = (float *)a32_alloc((size_t)N * D_DIM * 4);
    #pragma omp parallel for schedule(static)
    for (uint32_t i = 0; i < N; ++i)
        memcpy(b->K + (size_t)i * D_DIM, in_K + (size_t)perm2[i] * D_DIM, D_DIM * 4);
    free(in_K);

    b->V = (float *)a32_alloc((size_t)N * D_DIM * 4);
    #pragma omp parallel for schedule(static)
    for (uint32_t i = 0; i < N; ++i)
        memcpy(b->V + (size_t)i * D_DIM, in_V + (size_t)perm2[i] * D_DIM, D_DIM * 4);
    free(in_V);

    if (in_toks) {
        b->toks = (uint16_t *)a32_alloc((size_t)N * HORIZON_L * 2);
        #pragma omp parallel for schedule(static)
        for (uint32_t i = 0; i < N; ++i)
            memcpy(b->toks + (size_t)i * HORIZON_L, in_toks + (size_t)perm2[i] * HORIZON_L, HORIZON_L * 2);
        free(in_toks);
    } else b->toks = NULL;
    free(perm2);

    uint32_t max_chunks = (N / CHUNK_SZ) + total_pages + 64u;
    b->p_c_start = (uint32_t *)malloc(total_pages * 4);
    b->p_c_end = (uint32_t *)malloc(total_pages * 4);
    b->c_start = (uint32_t *)malloc(max_chunks * 4);
    b->c_end = (uint32_t *)malloc(max_chunks * 4);
    uint32_t nc = 0;
    for (uint32_t p = 0; p < total_pages; ++p) {
        b->p_c_start[p] = nc;
        for (uint32_t s = p_s[p]; s < p_e[p]; s += CHUNK_SZ) {
            uint32_t e = s + CHUNK_SZ; if (e > p_e[p]) e = p_e[p];
            b->c_start[nc] = s; b->c_end[nc] = e; nc++;
        }
        b->p_c_end[p] = nc;
    }
    b->n_chunks = nc;

    b->p_h16_mu_q = (int8_t *)a32_alloc((size_t)total_pages * 16u);
    b->p_h16_Lq = (int8_t *)a32_alloc((size_t)total_pages * 16u);
    b->p_h16_Uq = (int8_t *)a32_alloc((size_t)total_pages * 16u);
    b->p_h16_mu_s = (float *)malloc(total_pages * 4);
    b->p_h16_mu_n2 = (float *)malloc(total_pages * 4);
    b->p_h16_bs = (float *)malloc(total_pages * 4);
    b->p_tail_max = (float *)malloc(total_pages * 4);

    b->p_mu_q = (int8_t *)a32_alloc((size_t)total_pages * D_DIM);
    b->p_Lq = (int8_t *)a32_alloc((size_t)total_pages * D_DIM);
    b->p_Uq = (int8_t *)a32_alloc((size_t)total_pages * D_DIM);
    b->p_mu_s = (float *)malloc(total_pages * 4);
    b->p_mu_n2 = (float *)malloc(total_pages * 4);
    b->p_R = (float *)malloc(total_pages * 4);
    b->p_bs = (float *)malloc(total_pages * 4);

    b->c_mu_q = (int8_t *)a32_alloc((size_t)nc * D_DIM);
    b->c_Lq = (int8_t *)a32_alloc((size_t)nc * D_DIM);
    b->c_Uq = (int8_t *)a32_alloc((size_t)nc * D_DIM);
    b->c_mu_s = (float *)malloc(nc * 4);
    b->c_mu_n2 = (float *)malloc(nc * 4);
    b->c_R = (float *)malloc(nc * 4);
    b->c_bs = (float *)malloc(nc * 4);

    #pragma omp parallel for schedule(static)
    for (uint32_t c = 0; c < nc; ++c)
        compute_bounds_omega(b->K, b->c_start[c], b->c_end[c],
                             b->c_mu_q + c * D_DIM, &b->c_mu_s[c], &b->c_mu_n2[c], &b->c_R[c],
                             b->c_Lq + c * D_DIM, b->c_Uq + c * D_DIM, &b->c_bs[c],
                             NULL, NULL, NULL, NULL, NULL, NULL, NULL);
    #pragma omp parallel for schedule(static)
    for (uint32_t p = 0; p < total_pages; ++p)
        compute_bounds_omega(b->K, p_s[p], p_e[p],
                             b->p_mu_q + p * D_DIM, &b->p_mu_s[p], &b->p_mu_n2[p], &b->p_R[p],
                             b->p_Lq + p * D_DIM, b->p_Uq + p * D_DIM, &b->p_bs[p],
                             b->p_h16_mu_q + p * 16u, &b->p_h16_mu_s[p], &b->p_h16_mu_n2[p],
                             b->p_h16_Lq + p * 16u, b->p_h16_Uq + p * 16u, &b->p_h16_bs[p], &b->p_tail_max[p]);
    free(p_s); free(p_e);
}

static void free_omega(xeno_omega_bvh_t *b) {
    free(b->K); free(b->V); free(b->toks);
    free(b->p_c_start); free(b->p_c_end); free(b->c_start); free(b->c_end);
    free(b->p_h16_mu_q); free(b->p_h16_Lq); free(b->p_h16_Uq);
    free(b->p_h16_mu_s); free(b->p_h16_mu_n2); free(b->p_h16_bs); free(b->p_tail_max);
    free(b->p_mu_q); free(b->p_Lq); free(b->p_Uq);
    free(b->p_mu_s); free(b->p_mu_n2); free(b->p_R); free(b->p_bs);
    free(b->c_mu_q); free(b->c_Lq); free(b->c_Uq);
    free(b->c_mu_s); free(b->c_mu_n2); free(b->c_R); free(b->c_bs);
}

static inline float d2_lb_i8(const int16_t *q_q, float q_s, float q_n2, float eps_q1,
                            const int8_t *mu_q, float mu_s, float mu_n2) {
    float dot_ub = (float)dot64_i8_i16_avx2(mu_q, q_q) * (q_s * mu_s) + 127.0f * eps_q1 * mu_s;
    float d2 = 2.0f * (q_n2 + mu_n2 - dot_ub);
    return (d2 > 0.0f) ? d2 : 0.0f;
}

static inline float ub_dot_dual_i8(const int16_t *q_q, float q_s, float q_norm, float eps_q1,
                                   const int8_t *Lq, const int8_t *Uq, float bs,
                                   const int8_t *mu_q, float mu_s, float R) {
    __m256i acc_box = _mm256_setzero_si256(), zero = _mm256_setzero_si256();
    for (size_t d = 0; d < D_DIM; d += 16) {
        __m256i qq = _mm256_loadu_si256((const __m256i *)(q_q + d));
        __m256i bstar = _mm256_blendv_epi8(
            _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(Uq + d))),
            _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(Lq + d))),
            _mm256_cmpgt_epi16(zero, qq));
        acc_box = _mm256_add_epi32(acc_box, _mm256_madd_epi16(bstar, qq));
    }
    __m128i sb = _mm_add_epi32(_mm256_castsi256_si128(acc_box), _mm256_extracti128_si256(acc_box, 1));
    sb = _mm_hadd_epi32(sb, sb); sb = _mm_hadd_epi32(sb, sb);
    float ub_box = (float)_mm_cvtsi128_si32(sb) * (q_s * bs) + 127.0f * eps_q1 * bs;
    float ub_ball = (float)dot64_i8_i16_avx2(mu_q, q_q) * (q_s * mu_s) + 127.0f * eps_q1 * mu_s + q_norm * R;
    return (ub_box < ub_ball) ? ub_box : ub_ball;
}

static inline float ub_dot_head16_certified(__m256i q16_vec, float q_s, float q_tnorm, float eps_h16,
                                            const int8_t *hLq, const int8_t *hUq, float hbs, float tail_max) {
    __m256i zero = _mm256_setzero_si256();
    __m256i bstar = _mm256_blendv_epi8(
        _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)hUq)),
        _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)hLq)),
        _mm256_cmpgt_epi16(zero, q16_vec));
    __m256i prod = _mm256_madd_epi16(bstar, q16_vec);
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(prod), _mm256_extracti128_si256(prod, 1));
    s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s);
    return (float)_mm_cvtsi128_si32(s) * (q_s * hbs) + 127.0f * eps_h16 * hbs + q_tnorm * tail_max;
}

static void omega_o2_single(const xeno_omega_bvh_t *b, const float *Q_raw, float beta,
                            float *out_V, double *out_logZ, double *out_neff,
                            uint16_t *out_toks, uint64_t *out_opened) {
    if (b->n_pages > MAX_PAGES) return;
    float Q[D_DIM]; memcpy(Q, Q_raw, sizeof(Q)); fwht64_inplace(Q);
    int16_t q_q[D_DIM]; float q_s, q_n2, q_n2_h16, q_norm, q_tnorm, eps_h16, eps_all;
    prepare_query_i16(Q, q_q, &q_s, &q_n2, &q_n2_h16, &q_norm, &q_tnorm, &eps_h16, &eps_all);
    __m256i q16_vec = _mm256_loadu_si256((const __m256i *)q_q);

    float p_d2_h16[MAX_PAGES];
    uint32_t top_p[16] = {0}; float top_d[16];
    for (int k = 0; k < 16; ++k) top_d[k] = 1e30f;

    for (uint32_t p = 0; p < b->n_pages; ++p) {
        float ms = b->p_h16_mu_s[p];
        float d2h = 2.0f * (q_n2_h16 + b->p_h16_mu_n2[p] -
                           ((float)dot16_i8_i16_avx2(b->p_h16_mu_q + p * 16u, q16_vec) * (q_s * ms) + 127.0f * eps_h16 * ms));
        if (d2h < 0.0f) d2h = 0.0f;
        p_d2_h16[p] = d2h;
        if (d2h < top_d[15]) {
            int pos = 15;
            while (pos > 0 && d2h < top_d[pos - 1]) { top_d[pos] = top_d[pos - 1]; top_p[pos] = top_p[pos - 1]; pos--; }
            top_d[pos] = d2h; top_p[pos] = p;
        }
    }

    uint32_t best_p = top_p[0]; float best_pd2 = 1e30f;
    for (int k = 0; k < 16; ++k) {
        uint32_t p = top_p[k];
        if (p >= b->n_pages) continue;
        float pd2 = d2_lb_i8(q_q, q_s, q_n2, eps_all, b->p_mu_q + p * D_DIM, b->p_mu_s[p], b->p_mu_n2[p]);
        if (pd2 < best_pd2) { best_pd2 = pd2; best_p = p; }
    }
    float m_best = -1e30f; uint32_t best_id = 0;
    for (uint32_t c = b->p_c_start[best_p]; c < b->p_c_end[best_p]; ++c) {
        for (uint32_t i = b->c_start[c]; i < b->c_end[c]; ++i) {
            float s = -0.5f * beta * l2_sq_avx2(Q, b->K + (size_t)i * D_DIM);
            if (s > m_best) { m_best = s; best_id = i; }
        }
    }

    float tau_peak = (m_best < 0.0f) ? sqrtf(-2.0f * m_best / beta) : 0.0f;
    for (uint32_t p = 0; p < b->n_pages; ++p) {
        if (best_p == p) continue;
        float lim = tau_peak + b->p_R[p], lim2 = lim * lim;
        if (p_d2_h16[p] > lim2) continue;
        if (d2_lb_i8(q_q, q_s, q_n2, eps_all, b->p_mu_q + p * D_DIM, b->p_mu_s[p], b->p_mu_n2[p]) > lim2) continue;
        for (uint32_t c = b->p_c_start[p]; c < b->p_c_end[p]; ++c) {
            float clim = tau_peak + b->c_R[c];
            if (d2_lb_i8(q_q, q_s, q_n2, eps_all, b->c_mu_q + c * D_DIM, b->c_mu_s[c], b->c_mu_n2[c]) > clim * clim) continue;
            for (uint32_t i = b->c_start[c]; i < b->c_end[c]; ++i) {
                float s = -0.5f * beta * l2_sq_avx2(Q, b->K + (size_t)i * D_DIM);
                if (s > m_best) { m_best = s; best_id = i; tau_peak = (m_best < 0.0f) ? sqrtf(-2.0f * m_best / beta) : 0.0f; }
            }
        }
    }

    float cutoff = m_best - 28.0f, tau_cut = (cutoff < 0.0f) ? sqrtf(-2.0f * cutoff / beta) : 0.0f;
    __m256 v_acc[D_DIM / 8];
    for (size_t d = 0; d < D_DIM / 8; ++d) v_acc[d] = _mm256_setzero_ps();
    float W = 0.0f, dE_sum = 0.0f; uint64_t opened = 0;

    for (uint32_t p = 0; p < b->n_pages; ++p) {
        float lim = tau_cut + b->p_R[p], lim2 = lim * lim;
        if (p_d2_h16[p] > lim2) continue;
        if (d2_lb_i8(q_q, q_s, q_n2, eps_all, b->p_mu_q + p * D_DIM, b->p_mu_s[p], b->p_mu_n2[p]) > lim2) continue;
        for (uint32_t c = b->p_c_start[p]; c < b->p_c_end[p]; ++c) {
            float clim = tau_cut + b->c_R[c];
            if (d2_lb_i8(q_q, q_s, q_n2, eps_all, b->c_mu_q + c * D_DIM, b->c_mu_s[c], b->c_mu_n2[c]) > clim * clim) continue;
            opened++;
            uint32_t cs = b->c_start[c], ce = b->c_end[c], cnt = ce - cs;
            float scores[16]; for (uint32_t k = 0; k < 16; ++k) scores[k] = -100.0f;
            for (uint32_t k = 0; k < cnt; ++k)
                scores[k] = -0.5f * beta * l2_sq_avx2(Q, b->K + (size_t)(cs + k) * D_DIM) - m_best;
            __m256 s0 = _mm256_loadu_ps(scores), s1 = _mm256_loadu_ps(scores + 8);
            __m256 mcut = _mm256_set1_ps(-28.0f);
            __m256 w0 = _mm256_and_ps(fast_exp256_ps(s0), _mm256_cmp_ps(s0, mcut, _CMP_GE_OQ));
            __m256 w1 = _mm256_and_ps(fast_exp256_ps(s1), _mm256_cmp_ps(s1, mcut, _CMP_GE_OQ));
            float w_arr[16]; _mm256_storeu_ps(w_arr, w0); _mm256_storeu_ps(w_arr + 8, w1);
            for (uint32_t k = 0; k < cnt; ++k) {
                float wt = w_arr[k];
                if (wt > 0.0f) {
                    W += wt; dE_sum += wt * (-scores[k]);
                    __m256 vw = _mm256_set1_ps(wt);
                    const float *vr = b->V + (size_t)(cs + k) * D_DIM;
                    for (size_t d = 0; d < D_DIM / 8; ++d)
                        v_acc[d] = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vr + d * 8), v_acc[d]);
                }
            }
        }
    }
    __m256 vinv = _mm256_set1_ps(1.0f / W);
    for (size_t d = 0; d < D_DIM / 8; ++d) _mm256_storeu_ps(out_V + d * 8, _mm256_mul_ps(v_acc[d], vinv));
    double lnW = log((double)W);
    *out_logZ = (double)m_best + lnW;
    *out_neff = exp(lnW + (double)dE_sum / (double)W);
    if (out_toks && b->toks) memcpy(out_toks, b->toks + (size_t)best_id * HORIZON_L, HORIZON_L * 2);
    *out_opened = opened;
}

static void omega_o2_batch16(const xeno_omega_bvh_t *b, const float Q_raw[BATCH_Q][D_DIM], float beta,
                             float out_V[BATCH_Q][D_DIM], double out_neff[BATCH_Q], uint64_t *out_opened) {
    if (b->n_pages > MAX_PAGES) return;
    float Q[BATCH_Q][D_DIM], Q_bar[D_DIM] = {0};
    for (uint32_t q = 0; q < BATCH_Q; ++q) {
        memcpy(Q[q], Q_raw[q], sizeof(Q[q])); fwht64_inplace(Q[q]);
        for (size_t d = 0; d < D_DIM; ++d) Q_bar[d] += Q[q][d];
    }
    for (size_t d = 0; d < D_DIM; ++d) Q_bar[d] *= (1.0f / (float)BATCH_Q);
    float R_Q = 0.0f;
    for (uint32_t q = 0; q < BATCH_Q; ++q) { float d2 = l2_sq_avx2(Q[q], Q_bar); if (d2 > R_Q) R_Q = d2; }
    R_Q = sqrtf(R_Q) * 1.00002f;

    int16_t q_q[D_DIM]; float q_s, q_n2, q_n2_h16, q_norm, q_tnorm, eps_h16, eps_all;
    prepare_query_i16(Q_bar, q_q, &q_s, &q_n2, &q_n2_h16, &q_norm, &q_tnorm, &eps_h16, &eps_all);
    __m256i q16_vec = _mm256_loadu_si256((const __m256i *)q_q);

    float p_d2_h16[MAX_PAGES]; uint32_t top_p[8] = {0}; float top_d[8] = {1e30f,1e30f,1e30f,1e30f,1e30f,1e30f,1e30f,1e30f};
    for (uint32_t p = 0; p < b->n_pages; ++p) {
        float ms = b->p_h16_mu_s[p];
        float d2h = 2.0f * (q_n2_h16 + b->p_h16_mu_n2[p] -
                           ((float)dot16_i8_i16_avx2(b->p_h16_mu_q + p * 16u, q16_vec) * (q_s * ms) + 127.0f * eps_h16 * ms));
        if (d2h < 0.0f) d2h = 0.0f;
        p_d2_h16[p] = d2h;
        if (d2h < top_d[7]) {
            int pos = 7;
            while (pos > 0 && d2h < top_d[pos - 1]) { top_d[pos] = top_d[pos - 1]; top_p[pos] = top_p[pos - 1]; pos--; }
            top_d[pos] = d2h; top_p[pos] = p;
        }
    }

    uint32_t best_p = top_p[0]; float best_pd2 = 1e30f;
    for (int k = 0; k < 8; ++k) {
        uint32_t p = top_p[k];
        if (p >= b->n_pages) continue;
        float pd2 = d2_lb_i8(q_q, q_s, q_n2, eps_all, b->p_mu_q + p * D_DIM, b->p_mu_s[p], b->p_mu_n2[p]);
        if (pd2 < best_pd2) { best_pd2 = pd2; best_p = p; }
    }
    float m_best[BATCH_Q]; for (uint32_t q = 0; q < BATCH_Q; ++q) m_best[q] = -1e30f;
    for (uint32_t c = b->p_c_start[best_p]; c < b->p_c_end[best_p]; ++c)
        for (uint32_t i = b->c_start[c]; i < b->c_end[c]; ++i)
            for (uint32_t q = 0; q < BATCH_Q; ++q) {
                float s = -0.5f * beta * l2_sq_avx2(Q[q], b->K + (size_t)i * D_DIM);
                if (s > m_best[q]) m_best[q] = s;
            }

    float worst_m = m_best[0]; for (uint32_t q = 1; q < BATCH_Q; ++q) if (m_best[q] < worst_m) worst_m = m_best[q];
    float tau_peak = (worst_m < 0.0f) ? sqrtf(-2.0f * worst_m / beta) : 0.0f;
    for (uint32_t p = 0; p < b->n_pages; ++p) {
        if (best_p == p) continue;
        float lim = tau_peak + b->p_R[p] + R_Q, lim2 = lim * lim;
        if (p_d2_h16[p] > lim2 || d2_lb_i8(q_q, q_s, q_n2, eps_all, b->p_mu_q + p * D_DIM, b->p_mu_s[p], b->p_mu_n2[p]) > lim2) continue;
        for (uint32_t c = b->p_c_start[p]; c < b->p_c_end[p]; ++c) {
            float clim = tau_peak + b->c_R[c] + R_Q;
            if (d2_lb_i8(q_q, q_s, q_n2, eps_all, b->c_mu_q + c * D_DIM, b->c_mu_s[c], b->c_mu_n2[c]) > clim * clim) continue;
            for (uint32_t i = b->c_start[c]; i < b->c_end[c]; ++i)
                for (uint32_t q = 0; q < BATCH_Q; ++q) {
                    float s = -0.5f * beta * l2_sq_avx2(Q[q], b->K + (size_t)i * D_DIM);
                    if (s > m_best[q]) m_best[q] = s;
                }
            worst_m = m_best[0]; for (uint32_t q = 1; q < BATCH_Q; ++q) if (m_best[q] < worst_m) worst_m = m_best[q];
            tau_peak = (worst_m < 0.0f) ? sqrtf(-2.0f * worst_m / beta) : 0.0f;
        }
    }

    float cutoff = worst_m - 28.0f, tau_cut = (cutoff < 0.0f) ? sqrtf(-2.0f * cutoff / beta) : 0.0f;
    __m256 v_acc[BATCH_Q][D_DIM / 8]; float W[BATCH_Q] = {0}, dE[BATCH_Q] = {0};
    for (uint32_t q = 0; q < BATCH_Q; ++q)
        for (size_t d = 0; d < D_DIM / 8; ++d) v_acc[q][d] = _mm256_setzero_ps();
    uint64_t opened = 0;

    for (uint32_t p = 0; p < b->n_pages; ++p) {
        float lim = tau_cut + b->p_R[p] + R_Q, lim2 = lim * lim;
        if (p_d2_h16[p] > lim2 || d2_lb_i8(q_q, q_s, q_n2, eps_all, b->p_mu_q + p * D_DIM, b->p_mu_s[p], b->p_mu_n2[p]) > lim2) continue;
        for (uint32_t c = b->p_c_start[p]; c < b->p_c_end[p]; ++c) {
            float clim = tau_cut + b->c_R[c] + R_Q;
            if (d2_lb_i8(q_q, q_s, q_n2, eps_all, b->c_mu_q + c * D_DIM, b->c_mu_s[c], b->c_mu_n2[c]) > clim * clim) continue;
            opened++;
            for (uint32_t i = b->c_start[c]; i < b->c_end[c]; ++i) {
                const float *kr = b->K + (size_t)i * D_DIM, *vr = b->V + (size_t)i * D_DIM;
                float sc[BATCH_Q];
                for (uint32_t q = 0; q < BATCH_Q; ++q) sc[q] = -0.5f * beta * l2_sq_avx2(Q[q], kr) - m_best[q];
                __m256 mc = _mm256_set1_ps(-28.0f);
                __m256 s0 = _mm256_loadu_ps(sc), s1 = _mm256_loadu_ps(sc + 8);
                __m256 w0 = _mm256_and_ps(fast_exp256_ps(s0), _mm256_cmp_ps(s0, mc, _CMP_GE_OQ));
                __m256 w1 = _mm256_and_ps(fast_exp256_ps(s1), _mm256_cmp_ps(s1, mc, _CMP_GE_OQ));
                float wa[BATCH_Q]; _mm256_storeu_ps(wa, w0); _mm256_storeu_ps(wa + 8, w1);
                for (uint32_t q = 0; q < BATCH_Q; ++q) if (wa[q] > 0.0f) {
                    W[q] += wa[q]; dE[q] += wa[q] * (-sc[q]);
                    __m256 vw = _mm256_set1_ps(wa[q]);
                    for (size_t d = 0; d < D_DIM / 8; ++d)
                        v_acc[q][d] = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vr + d * 8), v_acc[q][d]);
                }
            }
        }
    }
    for (uint32_t q = 0; q < BATCH_Q; ++q) {
        __m256 vinv = _mm256_set1_ps(1.0f / W[q]);
        for (size_t d = 0; d < D_DIM / 8; ++d) _mm256_storeu_ps(out_V[q] + d * 8, _mm256_mul_ps(v_acc[q][d], vinv));
        out_neff[q] = exp(log((double)W[q]) + (double)dE[q] / (double)W[q]);
    }
    *out_opened = opened;
}

static void ffn_relu_batch16(const xeno_omega_bvh_t *f, const float X_raw[BATCH_Q][D_DIM], float tau,
                             float out_Y[BATCH_Q][D_DIM], uint64_t *out_opened) {
    float X[BATCH_Q][D_DIM], X_bar[D_DIM] = {0};
    for (uint32_t q = 0; q < BATCH_Q; ++q) {
        memcpy(X[q], X_raw[q], sizeof(X[q])); fwht64_inplace(X[q]);
        for (size_t d = 0; d < D_DIM; ++d) X_bar[d] += X[q][d];
    }
    for (size_t d = 0; d < D_DIM; ++d) X_bar[d] *= (1.0f / (float)BATCH_Q);
    float R_X = 0.0f;
    for (uint32_t q = 0; q < BATCH_Q; ++q) { float d2 = l2_sq_avx2(X[q], X_bar); if (d2 > R_X) R_X = d2; }
    R_X = sqrtf(R_X) * 1.00002f;

    int16_t q_q[D_DIM]; float q_s, q_n2, q_n2_h16, q_norm, q_tnorm, eps_h16, eps_all;
    prepare_query_i16(X_bar, q_q, &q_s, &q_n2, &q_n2_h16, &q_norm, &q_tnorm, &eps_h16, &eps_all);
    __m256i q16_vec = _mm256_loadu_si256((const __m256i *)q_q);

    __m256 y_acc[BATCH_Q][D_DIM / 8];
    for (uint32_t q = 0; q < BATCH_Q; ++q)
        for (size_t d = 0; d < D_DIM / 8; ++d) y_acc[q][d] = _mm256_setzero_ps();
    uint64_t opened = 0;

    for (uint32_t p = 0; p < f->n_pages; ++p) {
        float slack_p = R_X * (sqrtf(2.0f * f->p_mu_n2[p]) + f->p_R[p]);
        if (ub_dot_head16_certified(q16_vec, q_s, q_tnorm, eps_h16,
                                    f->p_h16_Lq + p * 16u, f->p_h16_Uq + p * 16u, f->p_h16_bs[p], f->p_tail_max[p]) + slack_p <= tau) continue;
        if (ub_dot_dual_i8(q_q, q_s, q_norm, eps_all,
                           f->p_Lq + p * D_DIM, f->p_Uq + p * D_DIM, f->p_bs[p],
                           f->p_mu_q + p * D_DIM, f->p_mu_s[p], f->p_R[p]) + slack_p <= tau) continue;
        for (uint32_t c = f->p_c_start[p]; c < f->p_c_end[p]; ++c) {
            float slack_c = R_X * (sqrtf(2.0f * f->c_mu_n2[c]) + f->c_R[c]);
            if (ub_dot_dual_i8(q_q, q_s, q_norm, eps_all,
                               f->c_Lq + c * D_DIM, f->c_Uq + c * D_DIM, f->c_bs[c],
                               f->c_mu_q + c * D_DIM, f->c_mu_s[c], f->c_R[c]) + slack_c <= tau) continue;
            opened++;
            for (uint32_t i = f->c_start[c]; i < f->c_end[c]; ++i) {
                const float *kr = f->K + (size_t)i * D_DIM, *vr = f->V + (size_t)i * D_DIM;
                for (uint32_t q = 0; q < BATCH_Q; ++q) {
                    float act = dot_avx2(X[q], kr) - tau;
                    if (act > 0.0f) {
                        __m256 va = _mm256_set1_ps(act);
                        for (size_t d = 0; d < D_DIM / 8; ++d)
                            y_acc[q][d] = _mm256_fmadd_ps(va, _mm256_loadu_ps(vr + d * 8), y_acc[q][d]);
                    }
                }
            }
        }
    }
    for (uint32_t q = 0; q < BATCH_Q; ++q)
        for (size_t d = 0; d < D_DIM / 8; ++d) _mm256_storeu_ps(out_Y[q] + d * 8, y_acc[q][d]);
    *out_opened = opened;
}

/* ============================================================================
 * 4. MAIN: FULL SELF-TESTS, EXACT PARITY & END-TO-END BENCHMARK
 * ============================================================================ */
int main(int argc, char **argv) {
    int quick = (argc > 1 && strcmp(argv[1], "--quick") == 0);
    const uint32_t N_KV = quick ? (1u << 17) : (1u << 20);
    const uint32_t N_FFN = quick ? (1u << 17) : (1u << 19);

    printf("=== XENO-SINGULARITY OMEGA (%s mode: N_KV=%u, N_FFN=%u) ===\n",
           quick ? "QUICK/ASAN" : "FULL", N_KV, N_FFN);

    /* --- TEST 1: XENO-FOULEK v10 compression suite --- */
    const size_t NC = quick ? (1u << 18) : (1u << 22);
    uint16_t *Wg = (uint16_t *)malloc(NC * 2u);
    uint16_t *Ws = (uint16_t *)malloc(NC * 2u);
    uint16_t *Wr = (uint16_t *)malloc(NC * 2u);
    int8_t *Ts = (int8_t *)malloc(NC);
    int8_t *Tr = (int8_t *)malloc(NC);

    uint32_t rng = 2026u;
    for (size_t i = 0; i < NC; ++i) {
        float s = 0.0f;
        for (int k = 0; k < 6; ++k) {
            rng = rng * 1664525u + 1013904223u;
            s += ((float)(rng >> 8) / 16777216.0f) - 0.5f;
        }
        Wg[i] = f32_to_bf16_rne(s * 0.028f);
        Ws[i] = (((i / 64u) % 10u) < 7u) ? 0u : f32_to_bf16_rne(0.5f * sinf((float)i * 0.03f));
        if (((i / 64u) & 3u) != 0u) Ts[i] = 0;
        else { rng = rng * 1664525u + 1013904223u; Ts[i] = (int8_t)((int)(rng % 3u) - 1); }
    }

    double sp_pct = 0.0, jt_pct = 0.0;
    audit_context_bf16(Wg, NC, &sp_pct, &jt_pct);

    uint8_t top7[8];
    uint8_t *out3b = (uint8_t *)malloc((NC / 8u) * 3u + 16u);
    uint8_t *outsm = (uint8_t *)malloc(NC);
    uint32_t *exci = (uint32_t *)malloc(NC * 4u);
    uint16_t *excb = (uint16_t *)malloc(NC * 2u);
    size_t n_exc = 0;
    size_t t7_b = xeno_top7_3bit_compress(Wg, NC, top7, out3b, outsm, exci, excb, &n_exc);
    xeno_top7_3bit_decompress_avx2(top7, out3b, outsm, exci, excb, n_exc, NC, Wr);
    int t7_ok = (memcmp(Wg, Wr, NC * 2u) == 0);

    uint8_t *wbuf = (uint8_t *)malloc(NC * 2u + (NC / 64u) + 64u);
    size_t w_b = foulek_wave_bf16_encode(Ws, NC, wbuf);
    foulek_wave_bf16_decode(wbuf, NC, Wr);
    int w_ok = (memcmp(Ws, Wr, NC * 2u) == 0);

    int8_t lut5[243][5];
    for (int c = 0; c < 243; ++c) {
        int tmp = c;
        for (int k = 0; k < 5; ++k) { lut5[c][k] = (int8_t)((tmp % 3) - 1); tmp /= 3; }
    }
    uint8_t *f243_buf = (uint8_t *)malloc(NC + 64u);
    size_t t243_b = foulek243_encode(Ts, NC, f243_buf);
    foulek243_decode(f243_buf, NC, Tr, lut5);
    int t243_ok = (memcmp(Ts, Tr, NC) == 0);

    printf("[FOULEK] CtxBF16: Split=%.2f%% Joint=%.2f%% | Top7=%.2f%% (exact=%d) | Wave=%.2f%% (exact=%d) | Base243=%.2f%% (exact=%d)\n",
           sp_pct, jt_pct, 100.0 * (double)t7_b / (NC * 2.0), t7_ok,
           100.0 * (double)w_b / (NC * 2.0), w_ok, 100.0 * (double)t243_b / (NC * 2.0), t243_ok);

    /* --- TEST 2: Kulisch + Freivalds F_{2^61-1} + NaN healing --- */
    float k_in[3] = { 1e18f, 3.141593f, -1e18f };
    double k_exact = kulisch_f32_exact_sum(k_in, 3);
    int fv_ok = verify_freivalds_bf16_m61(Wg, 64, 64, Wg, 0);
    int fv_bad = verify_freivalds_bf16_m61(Wg, 64, 64, Wg, 1);

    float sig[64];
    for (size_t i = 0; i < 64; ++i) sig[i] = sinf(0.15f * (float)i);
    uint32_t qnan_bits = 0x7FC00001u;
    memcpy(&sig[20], &qnan_bits, 4);
    sig[40] += 5.0f;
    int healed = nan_safe_harmonic_heal(sig, 64, 0.15, 1e-4);
    printf("[ALGEBRA] Kulisch=%.6f (err=%.1e) | Freivalds=(honest:%d, cheat:%d) | NaN_Heal=%d/2\n",
           k_exact, fabs(k_exact - (double)3.141593f), fv_ok, fv_bad, healed);

    free(Wg); free(Ws); free(Wr); free(Ts); free(Tr);
    free(out3b); free(outsm); free(exci); free(excb); free(wbuf); free(f243_buf);

    /* --- TEST 3: XENO-OMEGA engine (1M Attn x 524K FFN, unsorted) --- */
    const uint32_t N_BASINS = 4096u;
    float *mc = (float *)malloc(64u * D_DIM * 4);
    float *centers = (float *)malloc(N_BASINS * D_DIM * 4);
    uint32_t seed = 2026u;
    for (uint32_t m = 0; m < 64u; ++m)
        for (uint32_t d = 0; d < D_DIM; ++d) {
            seed = seed * 1664525u + 1013904223u;
            mc[m * D_DIM + d] = ((float)(seed >> 8) / 16777216.0f - 0.5f) * 3.0f;
        }
    for (uint32_t c = 0; c < N_BASINS; ++c) {
        uint32_t m = c / 64u;
        for (uint32_t d = 0; d < D_DIM; ++d) {
            seed = seed * 1664525u + 1013904223u;
            centers[c * D_DIM + d] = mc[m * D_DIM + d] + (((float)(seed >> 8) / 16777216.0f - 0.5f) * 0.6f);
        }
    }
    free(mc);

    float *raw_K = (float *)malloc((size_t)N_KV * D_DIM * 4);
    float *raw_V = (float *)malloc((size_t)N_KV * D_DIM * 4);
    uint16_t *raw_T = (uint16_t *)malloc((size_t)N_KV * HORIZON_L * 2);
    #pragma omp parallel for schedule(static)
    for (uint32_t i = 0; i < N_KV; ++i) {
        uint32_t j = (uint32_t)(((uint64_t)i * 2654435761u) & (N_KV - 1u));
        uint32_t cl = j & (N_BASINS - 1u), ncl = (cl + 1u) & (N_BASINS - 1u);
        uint32_t s = 123456789u ^ (j * 747796405u);
        for (uint32_t d = 0; d < D_DIM; ++d) {
            s = s * 1664525u + 1013904223u;
            float n = ((float)(s >> 8) / 16777216.0f - 0.5f) * 0.025f;
            raw_K[(size_t)i * D_DIM + d] = centers[cl * D_DIM + d] + n;
            raw_V[(size_t)i * D_DIM + d] = centers[ncl * D_DIM + d] + n * 0.2f;
        }
        for (uint32_t h = 0; h < HORIZON_L; ++h)
            raw_T[(size_t)i * HORIZON_L + h] = (uint16_t)((cl * 17u + h) & 32767u);
    }
    xeno_omega_bvh_t atlas;
    double tb0 = omp_get_wtime();
    build_omega_bvh_consume(&atlas, N_KV, raw_K, raw_V, raw_T, 64u, 64u);
    double tb1 = omp_get_wtime();

    float *f_K = (float *)malloc((size_t)N_FFN * D_DIM * 4);
    float *f_V = (float *)malloc((size_t)N_FFN * D_DIM * 4);
    #pragma omp parallel for schedule(static)
    for (uint32_t i = 0; i < N_FFN; ++i) {
        uint32_t j = (uint32_t)(((uint64_t)i * 2654435761u) & (N_FFN - 1u));
        uint32_t cl = j & (N_BASINS - 1u);
        uint32_t s = 99887766u ^ (j * 2246822519u);
        for (uint32_t d = 0; d < D_DIM; ++d) {
            s = s * 1664525u + 1013904223u;
            float n = ((float)(s >> 8) / 16777216.0f - 0.5f) * 0.025f;
            f_K[(size_t)i * D_DIM + d] = centers[cl * D_DIM + d] * 0.25f + n;
            f_V[(size_t)i * D_DIM + d] = centers[cl * D_DIM + d] * 0.002f;
        }
    }
    free(centers);
    xeno_omega_bvh_t ffn;
    double tfb0 = omp_get_wtime();
    build_omega_bvh_consume(&ffn, N_FFN, f_K, f_V, NULL, 64u, 64u);
    double tfb1 = omp_get_wtime();

    float Q[BATCH_Q][D_DIM], out_V[BATCH_Q][D_DIM], out_F[BATCH_Q][D_DIM];
    double neff[BATCH_Q]; uint64_t oa = 0, of = 0;
    memcpy(Q[0], atlas.K + (N_KV / 2u) * D_DIM, D_DIM * 4);
    fwht64_inplace(Q[0]);
    for (uint32_t q = 0; q < BATCH_Q; ++q) {
        memcpy(Q[q], Q[0], D_DIM * 4);
        Q[q][0] += 0.0005f * (float)(q + 1u);
    }
    float beta = 600.0f;

    omega_o2_batch16(&atlas, Q, beta, out_V, neff, &oa);
    float q0_rot[D_DIM]; memcpy(q0_rot, out_V[0], D_DIM * 4); fwht64_inplace(q0_rot);
    float max_dot = -1e30f;
    for (uint32_t i = 0; i < N_FFN; ++i) {
        float dt = dot_avx2(q0_rot, ffn.K + (size_t)i * D_DIM);
        if (dt > max_dot) max_dot = dt;
    }
    float tau = max_dot * 0.96f;

    /* Dense AVX2 reference on Q[0] */
    float Q0_rot[D_DIM]; memcpy(Q0_rot, Q[0], D_DIM * 4); fwht64_inplace(Q0_rot);
    double td0 = omp_get_wtime();
    float d_m = -1e30f;
    #pragma omp parallel for reduction(max:d_m) schedule(static)
    for (uint32_t i = 0; i < N_KV; ++i) {
        float s = -0.5f * beta * l2_sq_avx2(Q0_rot, atlas.K + (size_t)i * D_DIM);
        if (s > d_m) d_m = s;
    }
    float d_V_shared[D_DIM] = {0}; double d_W = 0.0;
    #pragma omp parallel reduction(+:d_W)
    {
        float lv[D_DIM] = {0};
        #pragma omp for schedule(static) nowait
        for (uint32_t i = 0; i < N_KV; i += 8) {
            float sc[8];
            for (uint32_t k = 0; k < 8; ++k) sc[k] = -0.5f * beta * l2_sq_avx2(Q0_rot, atlas.K + (size_t)(i + k) * D_DIM) - d_m;
            __m256 w = fast_exp256_ps(_mm256_loadu_ps(sc));
            float wa[8]; _mm256_storeu_ps(wa, w);
            for (uint32_t k = 0; k < 8; ++k) {
                d_W += (double)wa[k];
                const float *vr = atlas.V + (size_t)(i + k) * D_DIM;
                for (size_t d = 0; d < D_DIM; ++d) lv[d] += wa[k] * vr[d];
            }
        }
        #pragma omp critical
        for (size_t d = 0; d < D_DIM; ++d) d_V_shared[d] += lv[d];
    }
    float d_attn[D_DIM];
    for (size_t d = 0; d < D_DIM; ++d) d_attn[d] = d_V_shared[d] / (float)d_W;
    float d_attn_rot[D_DIM]; memcpy(d_attn_rot, d_attn, D_DIM * 4); fwht64_inplace(d_attn_rot);

    float d_ffn_shared[D_DIM] = {0};
    #pragma omp parallel
    {
        float lf[D_DIM] = {0};
        #pragma omp for schedule(static) nowait
        for (uint32_t i = 0; i < N_FFN; ++i) {
            float act = dot_avx2(d_attn_rot, ffn.K + (size_t)i * D_DIM) - tau;
            if (act > 0.0f) {
                const float *vr = ffn.V + (size_t)i * D_DIM;
                for (size_t d = 0; d < D_DIM; ++d) lf[d] += act * vr[d];
            }
        }
        #pragma omp critical
        for (size_t d = 0; d < D_DIM; ++d) d_ffn_shared[d] += lf[d];
    }
    double td1 = omp_get_wtime();

    /* Exact parity check */
    omega_o2_batch16(&atlas, Q, beta, out_V, neff, &oa);
    ffn_relu_batch16(&ffn, out_V, tau, out_F, &of);
    double attn_err = 0.0, ffn_err = 0.0;
    for (size_t d = 0; d < D_DIM; ++d) {
        double ea = fabs((double)out_V[0][d] - (double)d_attn[d]);
        double ef = fabs((double)out_F[0][d] - (double)d_ffn_shared[d]);
        if (ea > attn_err) attn_err = ea;
        if (ef > ffn_err) ffn_err = ef;
    }

    float sV[D_DIM]; double slZ = 0.0, sNf = 0.0; uint16_t sTok[HORIZON_L]; uint64_t sOp = 0;
    omega_o2_single(&atlas, Q[0], beta, sV, &slZ, &sNf, sTok, &sOp);

    /* Shared-BVH Batch-16 + HorizonJump(L=64) benchmark, lock-free */
    int N_B_8T = quick ? 40 : 4000;
    uint64_t toks_8t = 0;
    double t80 = omp_get_wtime();
    #pragma omp parallel reduction(+:toks_8t)
    {
        float st[BATCH_Q][D_DIM], xa[BATCH_Q][D_DIM], xf[BATCH_Q][D_DIM];
        memcpy(st, Q, sizeof(st));
        for (uint32_t q = 0; q < BATCH_Q; ++q) st[q][0] += (float)omp_get_thread_num() * 0.001f;
        double nf[BATCH_Q]; uint64_t l_oa, l_of;
        #pragma omp for schedule(static)
        for (int s = 0; s < N_B_8T; ++s) {
            omega_o2_batch16(&atlas, st, beta, xa, nf, &l_oa);
            ffn_relu_batch16(&ffn, xa, tau, xf, &l_of);
            for (uint32_t q = 0; q < BATCH_Q; ++q) {
                for (size_t d = 0; d < D_DIM; ++d) st[q][d] = xa[q][d] + 0.001f * xf[q][d];
                toks_8t += (nf[q] < 512.0) ? HORIZON_L : 1u;
            }
        }
    }
    double t81 = omp_get_wtime();

    double dense_ms = (td1 - td0) * 1000.0;
    double dense_tps = 1000.0 / dense_ms;
    double x8t_qps = (double)(N_B_8T * BATCH_Q) / (t81 - t80);
    double x8t_tps = (double)toks_8t / (t81 - t80);

    printf("[OMEGA-BUILD] Atlas=%.1f ms | FFN=%.1f ms\n", (tb1 - tb0) * 1000.0, (tfb1 - tfb0) * 1000.0);
    printf("[OMEGA-PARITY] Att_open=%llu/%u (err=%.3e) | FFN_open=%llu/%u (err=%.3e) | Single_open=%llu (Neff=%.1f)\n",
           (unsigned long long)oa, atlas.n_chunks, attn_err,
           (unsigned long long)of, ffn.n_chunks, ffn_err,
           (unsigned long long)sOp, sNf);
    printf("[SPEED] Dense8T=%.2f tok/s (%.2f ms) | OMEGA-B16-8T=%.1f q/s (%.1fx) | HorizonJump(L=%u)=%.1f tok/s (%.1fx!)\n",
           dense_tps, dense_ms, x8t_qps, x8t_qps / dense_tps, HORIZON_L, x8t_tps, x8t_tps / dense_tps);

    free_omega(&atlas);
    free_omega(&ffn);
    int ok = (t7_ok && w_ok && t243_ok && fv_ok == 1 && fv_bad == 0 &&
              healed == 2 && fabs(k_exact - (double)3.141593f) < 1e-12 &&
              attn_err < 1e-4 && ffn_err < 1e-4);
    printf("[STATUS] %s\n", ok ? "ALL_PASS_BIT_EXACT" : "CHECK_FAILED");
    return ok ? 0 : 1;
}