/*
 * xeno_spectral_lmhead.c — Certified Exact Spectral-SVD Subspace + 3-Tier BVH LM-Head
 *
 * Algebraic Identity (100% Exact, 0-Miss Certified vs Dense INT8 AVX2 Oracle):
 *   Given quantized weights W_q [V x D] (u8 = i8 + 128) with row scales s_w[r],
 *   and an orthonormal rank-r basis V_sub [R_SUB x D] (R_SUB = 32):
 *     u_r = V_sub * w_r,   R_r = w_r - V_sub^T * u_r,   t = V_sub * x,   x_perp = x - V_sub^T * t
 *     <w_r, x> = <u_r, t> + <R_r, x_perp> + <V_sub * R_r, t>
 *   Certified Outward Upper Bound (in 32 bytes = ONE YMM load per node/row!):
 *     <w_r, x> <= <u_r, t> + ||R_r||_2 * ||x_perp||_2 + ||V_sub * R_r||_2 * ||t||_2
 *
 * Compares head-to-head against:
 *   1) Dense 8-row blocked AVX2 INT8 (vpmaddubsw + vpmaddwd)
 *   2) Spatial 2-tier 896D Vocabulary Horizon baseline (Super-Page 256 + Block 16)
 *   3) NEW XENO-SPECTRAL-SVD-PRUNE (32D Macro->Page->Block + 32D Row Pre-Screen)
 *   4) NEW XENO-BATCH-SPEC-HORIZON (B=16 batch-shared weight verification)
 *
 * Compile:
 *   gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 \
 *       xeno_spectral_lmhead.c -lm -o xeno_spectral_lmhead.exe
 *
 * Real weights (raw little-endian f32, row-major [V x D]):
 *   ./xeno_spectral_lmhead --weights lm_head.f32 151936 896
 */

#include <float.h>
#include <immintrin.h>
#include <malloc.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#else
/* Serial fallback: build without -fopenmp (GCC still warns on omp pragmas under -Wall) */
static int omp_get_max_threads(void) { return 1; }
static int omp_get_thread_num(void) { return 0; }
static double omp_get_wtime(void) { return (double)clock() / (double)CLOCKS_PER_SEC; }
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if !defined(__AVX2__) || !defined(__FMA__)
#error "xeno_spectral_lmhead.c requires AVX2+FMA: use -march=native (or -mavx2 -mfma)"
#endif

#define VH_BLOCK 16u
#define VH_PAGE 256u
#define VH_BPG (VH_PAGE / VH_BLOCK)
#define VH_MACRO_PGS 16u
#ifndef R_SUB
#define R_SUB 32u
#endif
#ifndef VH_ETA
#define VH_ETA 1.0002
#endif
#ifndef VH_EPS
#define VH_EPS 1e-4
#endif
#define VH_NEG_INF (-3.402823466e+38f)

static double now_ms(void) {
    return omp_get_wtime() * 1000.0;
}

/* Heap block; all AVX2 accesses in this file are unaligned (loadu/storeu),
 * so plain malloc is enough and free() stays valid. */
static void *x_aligned_alloc(size_t sz) {
    return malloc(sz ? sz : 1u);
}
static void x_aligned_free(void *ptr) {
    free(ptr);
}

typedef struct { uint64_t s; } FastRng;
static inline uint64_t rng_next(FastRng *r) {
    r->s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = r->s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline float rng_f32(FastRng *r) {
    return (float)((rng_next(r) >> 40) * (1.0 / 16777216.0));
}
static inline float rng_gauss(FastRng *r) {
    float u1 = rng_f32(r);
    float u2 = rng_f32(r);
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}
static inline int clamp_i32(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* ============================================================================
 * AVX2 INT8 Dot Primitives (u8 x s8 via vpmaddubsw + vpmaddwd)
 * ============================================================================ */
static inline int32_t hsum256_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

#define DOT_U8S8(acc, w, x, ones) \
    ((acc) = _mm256_add_epi32((acc), _mm256_madd_epi16(_mm256_maddubs_epi16((w), (x)), (ones))))

static inline int32_t dot_u8s8_full(const uint8_t *w, const int8_t *x, uint32_t d_pad) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    uint32_t c = 0;
    for (; c + 64u <= d_pad; c += 64u) {
        DOT_U8S8(a0, _mm256_loadu_si256((const __m256i *)(w + c)),
                     _mm256_loadu_si256((const __m256i *)(x + c)), ones);
        DOT_U8S8(a1, _mm256_loadu_si256((const __m256i *)(w + c + 32u)),
                     _mm256_loadu_si256((const __m256i *)(x + c + 32u)), ones);
    }
    for (; c < d_pad; c += 32u) {
        DOT_U8S8(a0, _mm256_loadu_si256((const __m256i *)(w + c)),
                     _mm256_loadu_si256((const __m256i *)(x + c)), ones);
    }
    return hsum256_i32(_mm256_add_epi32(a0, a1));
}

/* 1 single YMM register (32 bytes!) dot product! */
static inline int32_t dot_u8s8_32(const uint8_t *w32, const int8_t *x32) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i p = _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)w32),
                                     _mm256_loadu_si256((const __m256i *)x32));
    return hsum256_i32(_mm256_madd_epi16(p, ones));
}

static inline int32_t dot_aabb32_ub(const uint8_t *lo32, const uint8_t *hi32,
                                    const int8_t *xp32, const int8_t *xn32) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i ap = _mm256_madd_epi16(_mm256_maddubs_epi16(
        _mm256_loadu_si256((const __m256i *)hi32), _mm256_loadu_si256((const __m256i *)xp32)), ones);
    __m256i an = _mm256_madd_epi16(_mm256_maddubs_epi16(
        _mm256_loadu_si256((const __m256i *)lo32), _mm256_loadu_si256((const __m256i *)xn32)), ones);
    return hsum256_i32(_mm256_add_epi32(ap, an));
}

static inline int32_t dot_aabb_full(const uint8_t *lo, const uint8_t *hi,
                                    const int8_t *xp, const int8_t *xn, uint32_t d_pad) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i ap = _mm256_setzero_si256(), an = _mm256_setzero_si256();
    for (uint32_t c = 0; c < d_pad; c += 32u) {
        DOT_U8S8(ap, _mm256_loadu_si256((const __m256i *)(hi + c)),
                     _mm256_loadu_si256((const __m256i *)(xp + c)), ones);
        DOT_U8S8(an, _mm256_loadu_si256((const __m256i *)(lo + c)),
                     _mm256_loadu_si256((const __m256i *)(xn + c)), ones);
    }
    return hsum256_i32(_mm256_add_epi32(ap, an));
}

static inline void dot8_u8s8_full(const uint8_t *w_base, uint32_t d_pad, const int8_t *x, int32_t out[8]) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
    __m256i a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    for (uint32_t c = 0; c < d_pad; c += 32u) {
        __m256i xv = _mm256_loadu_si256((const __m256i *)(x + c));
        DOT_U8S8(a0, _mm256_loadu_si256((const __m256i *)(w_base + 0u * d_pad + c)), xv, ones);
        DOT_U8S8(a1, _mm256_loadu_si256((const __m256i *)(w_base + 1u * d_pad + c)), xv, ones);
        DOT_U8S8(a2, _mm256_loadu_si256((const __m256i *)(w_base + 2u * d_pad + c)), xv, ones);
        DOT_U8S8(a3, _mm256_loadu_si256((const __m256i *)(w_base + 3u * d_pad + c)), xv, ones);
        DOT_U8S8(a4, _mm256_loadu_si256((const __m256i *)(w_base + 4u * d_pad + c)), xv, ones);
        DOT_U8S8(a5, _mm256_loadu_si256((const __m256i *)(w_base + 5u * d_pad + c)), xv, ones);
        DOT_U8S8(a6, _mm256_loadu_si256((const __m256i *)(w_base + 6u * d_pad + c)), xv, ones);
        DOT_U8S8(a7, _mm256_loadu_si256((const __m256i *)(w_base + 7u * d_pad + c)), xv, ones);
    }
    out[0] = hsum256_i32(a0); out[1] = hsum256_i32(a1);
    out[2] = hsum256_i32(a2); out[3] = hsum256_i32(a3);
    out[4] = hsum256_i32(a4); out[5] = hsum256_i32(a5);
    out[6] = hsum256_i32(a6); out[7] = hsum256_i32(a7);
}

/* 8-row x 4-token register-tiled INT8 GEMM (reads each W row ONCE for 4 tokens!) */
static inline void dot8x4_u8s8_full(const uint8_t *w_base, uint32_t d_pad,
                                    const int8_t *x0, const int8_t *x1,
                                    const int8_t *x2, const int8_t *x3,
                                    int32_t out[4][8]) {
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = 0; r < 8; r += 4) {
        __m256i a00=_mm256_setzero_si256(), a01=a00, a02=a00, a03=a00;
        __m256i a10=a00, a11=a00, a12=a00, a13=a00;
        __m256i a20=a00, a21=a00, a22=a00, a23=a00;
        __m256i a30=a00, a31=a00, a32=a00, a33=a00;
        const uint8_t *wr0 = w_base + (size_t)(r + 0) * d_pad;
        const uint8_t *wr1 = w_base + (size_t)(r + 1) * d_pad;
        const uint8_t *wr2 = w_base + (size_t)(r + 2) * d_pad;
        const uint8_t *wr3 = w_base + (size_t)(r + 3) * d_pad;
        for (uint32_t c = 0; c < d_pad; c += 32u) {
            __m256i w0 = _mm256_loadu_si256((const __m256i *)(wr0 + c));
            __m256i w1 = _mm256_loadu_si256((const __m256i *)(wr1 + c));
            __m256i w2 = _mm256_loadu_si256((const __m256i *)(wr2 + c));
            __m256i w3 = _mm256_loadu_si256((const __m256i *)(wr3 + c));
            __m256i vx0 = _mm256_loadu_si256((const __m256i *)(x0 + c));
            __m256i vx1 = _mm256_loadu_si256((const __m256i *)(x1 + c));
            __m256i vx2 = _mm256_loadu_si256((const __m256i *)(x2 + c));
            __m256i vx3 = _mm256_loadu_si256((const __m256i *)(x3 + c));
            DOT_U8S8(a00, w0, vx0, ones); DOT_U8S8(a01, w1, vx0, ones);
            DOT_U8S8(a02, w2, vx0, ones); DOT_U8S8(a03, w3, vx0, ones);
            DOT_U8S8(a10, w0, vx1, ones); DOT_U8S8(a11, w1, vx1, ones);
            DOT_U8S8(a12, w2, vx1, ones); DOT_U8S8(a13, w3, vx1, ones);
            DOT_U8S8(a20, w0, vx2, ones); DOT_U8S8(a21, w1, vx2, ones);
            DOT_U8S8(a22, w2, vx2, ones); DOT_U8S8(a23, w3, vx2, ones);
            DOT_U8S8(a30, w0, vx3, ones); DOT_U8S8(a31, w1, vx3, ones);
            DOT_U8S8(a32, w2, vx3, ones); DOT_U8S8(a33, w3, vx3, ones);
        }
        out[0][r+0]=hsum256_i32(a00); out[0][r+1]=hsum256_i32(a01);
        out[0][r+2]=hsum256_i32(a02); out[0][r+3]=hsum256_i32(a03);
        out[1][r+0]=hsum256_i32(a10); out[1][r+1]=hsum256_i32(a11);
        out[1][r+2]=hsum256_i32(a12); out[1][r+3]=hsum256_i32(a13);
        out[2][r+0]=hsum256_i32(a20); out[2][r+1]=hsum256_i32(a21);
        out[2][r+2]=hsum256_i32(a22); out[2][r+3]=hsum256_i32(a23);
        out[3][r+0]=hsum256_i32(a30); out[3][r+1]=hsum256_i32(a31);
        out[3][r+2]=hsum256_i32(a32); out[3][r+3]=hsum256_i32(a33);
    }
}

/* ============================================================================
 * Data Structures: Spatial Baseline + Spectral-SVD 3-Tier Engine
 * ============================================================================ */
typedef struct {
    float s_mu, s_box, radius, b_max;
    uint32_t start, len;
} SpatialMeta;

typedef struct {
    float s_mu, s_box, radius_u, res_norm_max, eps_orth_max, b_max;
    uint32_t start, len;
} SpecNodeMeta;

typedef struct {
    uint32_t V, D, D_pad;
    uint32_t n_blocks, n_pages, n_macros;
    /* Original quantized weights (reordered by spectral clustering for cache locality) */
    uint8_t *w_u8;
    float   *w_scales;
    float   *bias;
    uint32_t *orig_id; /* maps internal row -> original vocab id */

    /* Spatial 2-tier 896D bounds (faithful baseline to xeno_vocab_horizon.h) */
    SpatialMeta *sp_blk_meta, *sp_pg_meta;
    uint8_t *sp_blk_mu, *sp_blk_lo, *sp_blk_hi;
    uint8_t *sp_pg_mu,  *sp_pg_lo,  *sp_pg_hi;

    /* NEW: Rank-32 Spectral Subspace + Residual Norms + 3-Tier 32-byte Bounds */
    float *V_sub;        /* R_SUB * D_pad (orthonormalized via MGS) */
    uint8_t *u_row_u8;   /* V * R_SUB (32 bytes/row!) */
    float *u_row_s;      /* V */
    float *r_row_norm;   /* V: ||R_r||_2 */
    float *r_orth_eps;   /* V: ||V_sub * R_r||_2 */

    SpecNodeMeta *mac_meta, *pg_meta, *blk_meta;
    uint8_t *mac_mu, *mac_lo, *mac_hi; /* n_macros * R_SUB */
    uint8_t *pg_mu,  *pg_lo,  *pg_hi;  /* n_pages  * R_SUB */
    uint8_t *blk_mu, *blk_lo, *blk_hi; /* n_blocks * R_SUB */
} SpecLMHead;

typedef struct {
    int8_t *xq, *xp, *xn; /* full D_pad */
    float xsc;
    int32_t xsum;
    /* 32D Spectral query t = V_sub * x_hat */
    int8_t tq[R_SUB], tp[R_SUB], tn[R_SUB];
    float tsc, t_norm, x_perp_norm, q_u_err_sum;
    int32_t tsum, tsum_p, tsum_n;
} SpecQuery;

static void prepare_query(const SpecLMHead *idx, const float *h, SpecQuery *q) {
    memset(q, 0, sizeof(*q));
    q->xq = (int8_t *)x_aligned_alloc(idx->D_pad);
    q->xp = (int8_t *)x_aligned_alloc(idx->D_pad);
    q->xn = (int8_t *)x_aligned_alloc(idx->D_pad);
    memset(q->xq, 0, idx->D_pad);
    memset(q->xp, 0, idx->D_pad);
    memset(q->xn, 0, idx->D_pad);

    float mx = 0.0f;
    for (uint32_t d = 0; d < idx->D; d++) {
        float a = fabsf(h[d]);
        if (a > mx) mx = a;
    }
    float sc = (mx > 0.0f) ? (mx / 64.0f) : 1.0f;
    q->xsc = sc;
    int32_t sm = 0;
    float *x_flt = (float *)x_aligned_alloc(idx->D_pad * sizeof(float));
    memset(x_flt, 0, idx->D_pad * sizeof(float));

    for (uint32_t d = 0; d < idx->D; d++) {
        float scaled = h[d] / sc;
        int qi = (int)(scaled + (scaled < 0.0f ? -0.5f : 0.5f));
        /* |qi| <= 64 keeps vpmaddubsw (u8 x s8 -> i16) saturation-free:
         * worst pair 255*64 + 255*64 = 32640 < 32767. Do not widen this clamp. */
        qi = clamp_i32(qi, -64, 63);
        q->xq[d] = (int8_t)qi;
        sm += qi;
        if (qi >= 0) { q->xp[d] = (int8_t)qi; q->xn[d] = 0; }
        else         { q->xp[d] = 0;          q->xn[d] = (int8_t)qi; }
        x_flt[d] = (float)qi * sc;
    }
    q->xsum = sm;

    /* Project x_flt onto V_sub[32 x D] and compute x_perp */
    float t_flt[R_SUB];
    for (uint32_t k = 0; k < R_SUB; k++) {
        const float *vk = idx->V_sub + (size_t)k * idx->D_pad;
        __m256 acc = _mm256_setzero_ps();
        for (uint32_t d = 0; d < idx->D_pad; d += 8u) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(vk + d), _mm256_loadu_ps(x_flt + d), acc);
        }
        __m128 hi = _mm256_extractf128_ps(acc, 1), lo = _mm256_castps256_ps128(acc);
        __m128 s = _mm_add_ps(lo, hi); s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
        t_flt[k] = _mm_cvtss_f32(s);
    }

    float tmax = 0.0f;
    double tn2 = 0.0;
    for (uint32_t k = 0; k < R_SUB; k++) {
        float av = fabsf(t_flt[k]); if (av > tmax) tmax = av;
        tn2 += (double)t_flt[k] * (double)t_flt[k];
    }
    float tsc = (tmax > 1e-12f) ? (tmax / 64.0f) : 1e-12f;
    q->tsc = tsc;
    float qerr = 0.0f;
    int32_t ts = 0, tsp = 0, tsn = 0;
    for (uint32_t k = 0; k < R_SUB; k++) {
        float scv = t_flt[k] / tsc;
        int qi = (int)(scv + (scv < 0.0f ? -0.5f : 0.5f));
        qi = clamp_i32(qi, -64, 63);
        q->tq[k] = (int8_t)qi;
        ts += qi;
        if (qi >= 0) { q->tp[k] = (int8_t)qi; q->tn[k] = 0; tsp += qi; }
        else         { q->tp[k] = 0;          q->tn[k] = (int8_t)qi; tsn += qi; }
        qerr += fabsf(t_flt[k] - (float)qi * tsc);
    }
    q->tsum = ts; q->tsum_p = tsp; q->tsum_n = tsn;
    q->t_norm = (float)sqrt(tn2);
    q->q_u_err_sum = qerr * 1.0001f + 1e-6f;

    /* Compute x_perp = x_flt - V_sub^T * t_flt */
    double xp2 = 0.0;
    for (uint32_t d = 0; d < idx->D; d++) {
        float proj = 0.0f;
        for (uint32_t k = 0; k < R_SUB; k++) {
            proj += idx->V_sub[(size_t)k * idx->D_pad + d] * t_flt[k];
        }
        float diff = x_flt[d] - proj;
        xp2 += (double)diff * (double)diff;
    }
    q->x_perp_norm = (float)sqrt(xp2);
    x_aligned_free(x_flt);
}

static void free_query(SpecQuery *q) {
    x_aligned_free(q->xq); x_aligned_free(q->xp); x_aligned_free(q->xn);
}

/* ============================================================================
 * Build Subspace Basis + Spectral Clustering + Both Indices
 * ============================================================================ */
static void mgs_orthonormalize(float *V_sub, uint32_t r, uint32_t d_pad, uint32_t d_real) {
    for (uint32_t i = 0; i < r; i++) {
        float *vi = V_sub + (size_t)i * d_pad;
        for (uint32_t j = 0; j < i; j++) {
            const float *vj = V_sub + (size_t)j * d_pad;
            double dot = 0.0;
            for (uint32_t d = 0; d < d_real; d++) dot += (double)vi[d] * (double)vj[d];
            for (uint32_t d = 0; d < d_real; d++) vi[d] -= (float)dot * vj[d];
        }
        double n2 = 0.0;
        for (uint32_t d = 0; d < d_real; d++) n2 += (double)vi[d] * (double)vi[d];
        float inv = (n2 > 1e-24) ? (float)(1.0 / sqrt(n2)) : 0.0f;
        for (uint32_t d = 0; d < d_real; d++) vi[d] *= inv;
        for (uint32_t d = d_real; d < d_pad; d++) vi[d] = 0.0f;
    }
}

static void compute_spatial_meta(const uint8_t *w_u8, const float *w_scales, const float *bias,
                                 uint32_t start, uint32_t len, uint32_t d_real, uint32_t d_pad,
                                 SpatialMeta *m, uint8_t *mu_u8, uint8_t *lo_u8, uint8_t *hi_u8) {
    double *mu_f = (double *)calloc(d_pad, sizeof(double));
    double *mn = (double *)malloc(d_pad * sizeof(double));
    double *mx = (double *)malloc(d_pad * sizeof(double));
    for (uint32_t d = 0; d < d_pad; d++) { mn[d] = 1e30; mx[d] = -1e30; }
    float bmax = bias ? bias[start] : 0.0f;

    for (uint32_t r = 0; r < len; r++) {
        uint32_t rr = start + r;
        double sw = (double)w_scales[rr];
        const uint8_t *wr = w_u8 + (size_t)rr * d_pad;
        if (bias && bias[rr] > bmax) bmax = bias[rr];
        for (uint32_t d = 0; d < d_real; d++) {
            double v = (double)((int)wr[d] - 128) * sw;
            mu_f[d] += v;
            if (v < mn[d]) mn[d] = v;
            if (v > mx[d]) mx[d] = v;
        }
    }
    double inv_len = 1.0 / (double)len;
    double amax = 0.0, bmax_v = 0.0;
    for (uint32_t d = 0; d < d_real; d++) {
        mu_f[d] *= inv_len;
        if (fabs(mu_f[d]) > amax) amax = fabs(mu_f[d]);
        if (fabs(mn[d]) > bmax_v) bmax_v = fabs(mn[d]);
        if (fabs(mx[d]) > bmax_v) bmax_v = fabs(mx[d]);
    }
    float smu = (amax > 0.0) ? (float)(amax / 127.0) : 1.0f;
    float sbx = (bmax_v > 0.0) ? (float)(bmax_v / 127.0) : 1.0f;
    double *mu_hat = (double *)calloc(d_pad, sizeof(double));
    for (uint32_t d = 0; d < d_real; d++) {
        int qm = clamp_i32((int)llround(mu_f[d] / smu), -127, 127);
        mu_u8[d] = (uint8_t)(qm + 128);
        mu_hat[d] = (double)qm * (double)smu;
        int ql = clamp_i32((int)floor(mn[d] / sbx), -127, 127);
        int qh = clamp_i32((int)ceil(mx[d] / sbx), -127, 127);
        lo_u8[d] = (uint8_t)(ql + 128);
        hi_u8[d] = (uint8_t)(qh + 128);
    }
    for (uint32_t d = d_real; d < d_pad; d++) {
        mu_u8[d] = 128u; lo_u8[d] = 128u; hi_u8[d] = 128u;
    }
    double rmax = 0.0;
    for (uint32_t r = 0; r < len; r++) {
        uint32_t rr = start + r;
        double sw = (double)w_scales[rr];
        const uint8_t *wr = w_u8 + (size_t)rr * d_pad;
        double s2 = 0.0;
        for (uint32_t d = 0; d < d_real; d++) {
            double diff = (double)((int)wr[d] - 128) * sw - mu_hat[d];
            s2 += diff * diff;
        }
        if (s2 > rmax) rmax = s2;
    }
    m->s_mu = smu; m->s_box = sbx;
    m->radius = (float)(sqrt(rmax) * VH_ETA);
    m->b_max = bmax; m->start = start; m->len = len;
    free(mu_f); free(mn); free(mx); free(mu_hat);
}

static void compute_spec_meta(const float *u_flt, const float *r_norm, const float *r_eps,
                              const float *bias, uint32_t start, uint32_t len,
                              SpecNodeMeta *m, uint8_t *mu32, uint8_t *lo32, uint8_t *hi32) {
    double mu_f[R_SUB] = {0}, mn[R_SUB], mx[R_SUB];
    for (uint32_t k = 0; k < R_SUB; k++) { mn[k] = 1e30; mx[k] = -1e30; }
    float bmax = bias ? bias[start] : 0.0f;
    float rmax_res = 0.0f, emax = 0.0f;

    for (uint32_t r = 0; r < len; r++) {
        uint32_t rr = start + r;
        const float *ur = u_flt + (size_t)rr * R_SUB;
        if (bias && bias[rr] > bmax) bmax = bias[rr];
        if (r_norm[rr] > rmax_res) rmax_res = r_norm[rr];
        if (r_eps[rr] > emax) emax = r_eps[rr];
        for (uint32_t k = 0; k < R_SUB; k++) {
            double v = (double)ur[k];
            mu_f[k] += v;
            if (v < mn[k]) mn[k] = v;
            if (v > mx[k]) mx[k] = v;
        }
    }
    double inv_len = 1.0 / (double)len, amax = 0.0, bmax_v = 0.0;
    for (uint32_t k = 0; k < R_SUB; k++) {
        mu_f[k] *= inv_len;
        if (fabs(mu_f[k]) > amax) amax = fabs(mu_f[k]);
        if (fabs(mn[k]) > bmax_v) bmax_v = fabs(mn[k]);
        if (fabs(mx[k]) > bmax_v) bmax_v = fabs(mx[k]);
    }
    float smu = (amax > 0.0) ? (float)(amax / 127.0) : 1.0f;
    float sbx = (bmax_v > 0.0) ? (float)(bmax_v / 127.0) : 1.0f;
    double mu_hat[R_SUB];
    for (uint32_t k = 0; k < R_SUB; k++) {
        int qm = clamp_i32((int)llround(mu_f[k] / smu), -127, 127);
        mu32[k] = (uint8_t)(qm + 128);
        mu_hat[k] = (double)qm * (double)smu;
        lo32[k] = (uint8_t)(clamp_i32((int)floor(mn[k] / sbx), -127, 127) + 128);
        hi32[k] = (uint8_t)(clamp_i32((int)ceil(mx[k] / sbx), -127, 127) + 128);
    }
    double rad2 = 0.0;
    for (uint32_t r = 0; r < len; r++) {
        const float *ur = u_flt + (size_t)(start + r) * R_SUB;
        double s2 = 0.0;
        for (uint32_t k = 0; k < R_SUB; k++) {
            double d = (double)ur[k] - mu_hat[k];
            s2 += d * d;
        }
        if (s2 > rad2) rad2 = s2;
    }
    m->s_mu = smu; m->s_box = sbx;
    m->radius_u = (float)(sqrt(rad2) * VH_ETA);
    m->res_norm_max = rmax_res * (float)VH_ETA;
    m->eps_orth_max = emax * (float)VH_ETA;
    m->b_max = bmax; m->start = start; m->len = len;
}

static int build_lm_head(const float *W_in, const float *bias_in, uint32_t V, uint32_t D,
                         int sort_by_spectral, SpecLMHead *out) {
    memset(out, 0, sizeof(*out));
    uint32_t d_pad = (D + 31u) & ~31u;
    out->V = V; out->D = D; out->D_pad = d_pad;
    out->n_blocks = (V + VH_BLOCK - 1u) / VH_BLOCK;
    out->n_pages  = (V + VH_PAGE - 1u) / VH_PAGE;
    out->n_macros = (out->n_pages + VH_MACRO_PGS - 1u) / VH_MACRO_PGS;
    /* spectral_vh_argmax uses fixed mac_ub[256]/mac_ord[256] on the stack */
    if (out->n_macros > 256u) {
        fprintf(stderr, "V=%u needs %u macros > 256 (fixed arrays)\n", V, out->n_macros);
        return -1;
    }

    /* 1. Quantize W_in row-wise to u8 (128+i8) first so Dense INT8 baseline is canonical */
    uint8_t *tmp_w_u8 = (uint8_t *)x_aligned_alloc((size_t)V * d_pad);
    float   *tmp_w_sc = (float *)x_aligned_alloc((size_t)V * sizeof(float));
    #pragma omp parallel for schedule(static)
    for (int64_t ri = 0; ri < (int64_t)V; ri++) {
        uint32_t r = (uint32_t)ri;
        const float *wr = W_in + (size_t)r * D;
        float mx = 0.0f;
        for (uint32_t d = 0; d < D; d++) { float a = fabsf(wr[d]); if (a > mx) mx = a; }
        float sc = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
        tmp_w_sc[r] = sc;
        uint8_t *dst = tmp_w_u8 + (size_t)r * d_pad;
        for (uint32_t d = 0; d < D; d++) {
            float v = wr[d] / sc;
            int qi = clamp_i32((int)(v + (v < 0.0f ? -0.5f : 0.5f)), -127, 127);
            dst[d] = (uint8_t)(qi + 128);
        }
        for (uint32_t d = D; d < d_pad; d++) dst[d] = 128u;
    }

    /* 2. Subspace iteration (3 passes over strided sample of W) -> Rank-32 V_sub */
    out->V_sub = (float *)x_aligned_alloc((size_t)R_SUB * d_pad * sizeof(float));
    FastRng rng = { 0xCAFEBABE12345678ULL };
    for (uint32_t k = 0; k < R_SUB; k++) {
        for (uint32_t d = 0; d < D; d++) out->V_sub[(size_t)k * d_pad + d] = rng_gauss(&rng);
        for (uint32_t d = D; d < d_pad; d++) out->V_sub[(size_t)k * d_pad + d] = 0.0f;
    }
    mgs_orthonormalize(out->V_sub, R_SUB, d_pad, D);

    uint32_t samp_step = (V > 8192u) ? (V / 4096u) : 1u;
    float *V_next = (float *)x_aligned_alloc((size_t)R_SUB * d_pad * sizeof(float));
    for (int iter = 0; iter < 3; iter++) {
        memset(V_next, 0, (size_t)R_SUB * d_pad * sizeof(float));
        #pragma omp parallel
        {
            float *V_loc = (float *)calloc((size_t)R_SUB * d_pad, sizeof(float));
            float *wf = (float *)malloc(D * sizeof(float));
            #pragma omp for schedule(static)
            for (int64_t ri = 0; ri < (int64_t)V; ri += (int64_t)samp_step) {
                uint32_t r = (uint32_t)ri;
                float sw = tmp_w_sc[r];
                const uint8_t *wr = tmp_w_u8 + (size_t)r * d_pad;
                for (uint32_t d = 0; d < D; d++) wf[d] = (float)((int)wr[d] - 128) * sw;
                float coeff[R_SUB];
                for (uint32_t k = 0; k < R_SUB; k++) {
                    const float *vk = out->V_sub + (size_t)k * d_pad;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < D; d++) dot += wf[d] * vk[d];
                    coeff[k] = dot;
                }
                for (uint32_t k = 0; k < R_SUB; k++) {
                    float c = coeff[k];
                    float *dst = V_loc + (size_t)k * d_pad;
                    for (uint32_t d = 0; d < D; d++) dst[d] += c * wf[d];
                }
            }
            #pragma omp critical
            {
                for (size_t i = 0; i < (size_t)R_SUB * d_pad; i++) V_next[i] += V_loc[i];
            }
            free(V_loc); free(wf);
        }
        memcpy(out->V_sub, V_next, (size_t)R_SUB * d_pad * sizeof(float));
        mgs_orthonormalize(out->V_sub, R_SUB, d_pad, D);
    }
    x_aligned_free(V_next);

    /* 3. Project all rows onto V_sub -> u_flt [V x 32] */
    float *u_flt_raw = (float *)malloc((size_t)V * R_SUB * sizeof(float));
    #pragma omp parallel for schedule(static)
    for (int64_t ri = 0; ri < (int64_t)V; ri++) {
        uint32_t r = (uint32_t)ri;
        float sw = tmp_w_sc[r];
        const uint8_t *wr = tmp_w_u8 + (size_t)r * d_pad;
        float wf[d_pad];
        for (uint32_t d = 0; d < D; d++) wf[d] = (float)((int)wr[d] - 128) * sw;
        for (uint32_t d = D; d < d_pad; d++) wf[d] = 0.0f;
        float *ur = u_flt_raw + (size_t)r * R_SUB;
        for (uint32_t k = 0; k < R_SUB; k++) {
            const float *vk = out->V_sub + (size_t)k * d_pad;
            __m256 acc = _mm256_setzero_ps();
            for (uint32_t d = 0; d < d_pad; d += 8u) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(wf + d), _mm256_loadu_ps(vk + d), acc);
            }
            __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
            s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
            ur[k] = _mm_cvtss_f32(s);
        }
    }

    /* 4. Optional fast 2-level spectral clustering permutation (64 buckets in 32D) */
    uint32_t *perm = (uint32_t *)malloc(V * sizeof(uint32_t));
    if (!sort_by_spectral) {
        for (uint32_t i = 0; i < V; i++) perm[i] = i;
    } else {
        uint32_t K_CL = out->n_macros;
        if (K_CL < 8u) K_CL = 8u;
        float *cen = (float *)malloc((size_t)K_CL * R_SUB * sizeof(float));
        for (uint32_t c = 0; c < K_CL; c++) {
            uint32_t idx = (uint32_t)(((uint64_t)c * V) / K_CL);
            memcpy(cen + (size_t)c * R_SUB, u_flt_raw + (size_t)idx * R_SUB, R_SUB * sizeof(float));
        }
        uint32_t *assign = (uint32_t *)malloc(V * sizeof(uint32_t));
        for (int it = 0; it < 2; it++) {
            float *sums = (float *)calloc((size_t)K_CL * R_SUB, sizeof(float));
            uint32_t *cnts = (uint32_t *)calloc(K_CL, sizeof(uint32_t));
            #pragma omp parallel
            {
                float *ls = (float *)calloc((size_t)K_CL * R_SUB, sizeof(float));
                uint32_t *lc = (uint32_t *)calloc(K_CL, sizeof(uint32_t));
                #pragma omp for schedule(static)
                for (int64_t ri = 0; ri < (int64_t)V; ri++) {
                    uint32_t r = (uint32_t)ri;
                    const float *ur = u_flt_raw + (size_t)r * R_SUB;
                    float best = 1e30f; uint32_t bc = 0;
                    for (uint32_t c = 0; c < K_CL; c++) {
                        const float *cr = cen + (size_t)c * R_SUB;
                        float d2 = 0.0f;
                        for (uint32_t k = 0; k < R_SUB; k++) { float df = ur[k] - cr[k]; d2 += df * df; }
                        if (d2 < best) { best = d2; bc = c; }
                    }
                    assign[r] = bc; lc[bc]++;
                    for (uint32_t k = 0; k < R_SUB; k++) ls[(size_t)bc * R_SUB + k] += ur[k];
                }
                #pragma omp critical
                {
                    for (uint32_t c = 0; c < K_CL; c++) {
                        cnts[c] += lc[c];
                        for (uint32_t k = 0; k < R_SUB; k++) sums[(size_t)c * R_SUB + k] += ls[(size_t)c * R_SUB + k];
                    }
                }
                free(ls); free(lc);
            }
            for (uint32_t c = 0; c < K_CL; c++) {
                if (cnts[c] > 0) {
                    float inv = 1.0f / (float)cnts[c];
                    for (uint32_t k = 0; k < R_SUB; k++) cen[(size_t)c * R_SUB + k] = sums[(size_t)c * R_SUB + k] * inv;
                }
            }
            free(sums); free(cnts);
        }
        uint32_t *cnts = (uint32_t *)calloc(K_CL, sizeof(uint32_t));
        for (uint32_t i = 0; i < V; i++) cnts[assign[i]]++;
        uint32_t *off = (uint32_t *)malloc((K_CL + 1u) * sizeof(uint32_t));
        off[0] = 0;
        for (uint32_t c = 0; c < K_CL; c++) off[c + 1] = off[c] + cnts[c];
        for (uint32_t i = 0; i < V; i++) perm[off[assign[i]]++] = i;
        free(cen); free(assign); free(cnts); free(off);
    }

    /* 5. Reorder weights & compute exact residual R_r = w_r - V_sub^T * u_r */
    out->w_u8 = (uint8_t *)x_aligned_alloc((size_t)V * d_pad);
    out->w_scales = (float *)x_aligned_alloc((size_t)V * sizeof(float));
    out->bias = bias_in ? (float *)x_aligned_alloc((size_t)V * sizeof(float)) : NULL;
    out->orig_id = (uint32_t *)malloc((size_t)V * sizeof(uint32_t));
    out->u_row_u8 = (uint8_t *)x_aligned_alloc((size_t)V * R_SUB);
    out->u_row_s = (float *)x_aligned_alloc((size_t)V * sizeof(float));
    out->r_row_norm = (float *)x_aligned_alloc((size_t)V * sizeof(float));
    out->r_orth_eps = (float *)x_aligned_alloc((size_t)V * sizeof(float));

    float *u_flt = (float *)malloc((size_t)V * R_SUB * sizeof(float));
    #pragma omp parallel for schedule(static)
    for (int64_t ri = 0; ri < (int64_t)V; ri++) {
        uint32_t r = (uint32_t)ri;
        uint32_t src = perm[r];
        out->orig_id[r] = src;
        memcpy(out->w_u8 + (size_t)r * d_pad, tmp_w_u8 + (size_t)src * d_pad, d_pad);
        out->w_scales[r] = tmp_w_sc[src];
        if (out->bias) out->bias[r] = bias_in[src];
        memcpy(u_flt + (size_t)r * R_SUB, u_flt_raw + (size_t)src * R_SUB, R_SUB * sizeof(float));

        const float *ur = u_flt + (size_t)r * R_SUB;
        float umx = 0.0f;
        for (uint32_t k = 0; k < R_SUB; k++) { float av = fabsf(ur[k]); if (av > umx) umx = av; }
        float us = (umx > 1e-12f) ? (umx / 127.0f) : 1e-12f;
        out->u_row_s[r] = us;
        uint8_t *udst = out->u_row_u8 + (size_t)r * R_SUB;
        for (uint32_t k = 0; k < R_SUB; k++) {
            int qv = clamp_i32((int)llround((double)ur[k] / (double)us), -127, 127);
            udst[k] = (uint8_t)(qv + 128);
        }

        /* Exact residual R_r and orthogonality residual V_sub * R_r */
        float wf[d_pad], rf[d_pad];
        const uint8_t *wr = out->w_u8 + (size_t)r * d_pad;
        float sw = out->w_scales[r];
        for (uint32_t d = 0; d < D; d++) wf[d] = (float)((int)wr[d] - 128) * sw;
        for (uint32_t d = D; d < d_pad; d++) { wf[d] = 0.0f; rf[d] = 0.0f; }
        double rn2 = 0.0;
        for (uint32_t d = 0; d < D; d++) {
            float p = 0.0f;
            for (uint32_t k = 0; k < R_SUB; k++) p += out->V_sub[(size_t)k * d_pad + d] * ur[k];
            rf[d] = wf[d] - p;
            rn2 += (double)rf[d] * (double)rf[d];
        }
        out->r_row_norm[r] = (float)sqrt(rn2);
        double ep2 = 0.0;
        for (uint32_t k = 0; k < R_SUB; k++) {
            const float *vk = out->V_sub + (size_t)k * d_pad;
            double dp = 0.0;
            for (uint32_t d = 0; d < D; d++) dp += (double)vk[d] * (double)rf[d];
            ep2 += dp * dp;
        }
        out->r_orth_eps[r] = (float)sqrt(ep2);
    }
    x_aligned_free(tmp_w_u8); x_aligned_free(tmp_w_sc); free(u_flt_raw); free(perm);

    /* 6. Build Spatial 896D 2-tier bounds + Spectral 32D 3-tier bounds */
    out->sp_blk_meta = (SpatialMeta *)calloc(out->n_blocks, sizeof(SpatialMeta));
    out->sp_pg_meta  = (SpatialMeta *)calloc(out->n_pages, sizeof(SpatialMeta));
    out->sp_blk_mu   = (uint8_t *)x_aligned_alloc((size_t)out->n_blocks * d_pad);
    out->sp_blk_lo   = (uint8_t *)x_aligned_alloc((size_t)out->n_blocks * d_pad);
    out->sp_blk_hi   = (uint8_t *)x_aligned_alloc((size_t)out->n_blocks * d_pad);
    out->sp_pg_mu    = (uint8_t *)x_aligned_alloc((size_t)out->n_pages * d_pad);
    out->sp_pg_lo    = (uint8_t *)x_aligned_alloc((size_t)out->n_pages * d_pad);
    out->sp_pg_hi    = (uint8_t *)x_aligned_alloc((size_t)out->n_pages * d_pad);

    out->blk_meta = (SpecNodeMeta *)calloc(out->n_blocks, sizeof(SpecNodeMeta));
    out->pg_meta  = (SpecNodeMeta *)calloc(out->n_pages, sizeof(SpecNodeMeta));
    out->mac_meta = (SpecNodeMeta *)calloc(out->n_macros, sizeof(SpecNodeMeta));
    out->blk_mu = (uint8_t *)x_aligned_alloc((size_t)out->n_blocks * R_SUB);
    out->blk_lo = (uint8_t *)x_aligned_alloc((size_t)out->n_blocks * R_SUB);
    out->blk_hi = (uint8_t *)x_aligned_alloc((size_t)out->n_blocks * R_SUB);
    out->pg_mu  = (uint8_t *)x_aligned_alloc((size_t)out->n_pages * R_SUB);
    out->pg_lo  = (uint8_t *)x_aligned_alloc((size_t)out->n_pages * R_SUB);
    out->pg_hi  = (uint8_t *)x_aligned_alloc((size_t)out->n_pages * R_SUB);
    out->mac_mu = (uint8_t *)x_aligned_alloc((size_t)out->n_macros * R_SUB);
    out->mac_lo = (uint8_t *)x_aligned_alloc((size_t)out->n_macros * R_SUB);
    out->mac_hi = (uint8_t *)x_aligned_alloc((size_t)out->n_macros * R_SUB);

    #pragma omp parallel for schedule(dynamic, 32)
    for (int64_t bi = 0; bi < (int64_t)out->n_blocks; bi++) {
        uint32_t b = (uint32_t)bi;
        uint32_t s = b * VH_BLOCK, len = (V - s < VH_BLOCK) ? (V - s) : VH_BLOCK;
        compute_spatial_meta(out->w_u8, out->w_scales, out->bias, s, len, D, d_pad,
                             &out->sp_blk_meta[b], out->sp_blk_mu + (size_t)b * d_pad,
                             out->sp_blk_lo + (size_t)b * d_pad, out->sp_blk_hi + (size_t)b * d_pad);
        compute_spec_meta(u_flt, out->r_row_norm, out->r_orth_eps, out->bias, s, len,
                          &out->blk_meta[b], out->blk_mu + (size_t)b * R_SUB,
                          out->blk_lo + (size_t)b * R_SUB, out->blk_hi + (size_t)b * R_SUB);
    }
    #pragma omp parallel for schedule(dynamic, 4)
    for (int64_t pi = 0; pi < (int64_t)out->n_pages; pi++) {
        uint32_t p = (uint32_t)pi;
        uint32_t s = p * VH_PAGE, len = (V - s < VH_PAGE) ? (V - s) : VH_PAGE;
        compute_spatial_meta(out->w_u8, out->w_scales, out->bias, s, len, D, d_pad,
                             &out->sp_pg_meta[p], out->sp_pg_mu + (size_t)p * d_pad,
                             out->sp_pg_lo + (size_t)p * d_pad, out->sp_pg_hi + (size_t)p * d_pad);
        compute_spec_meta(u_flt, out->r_row_norm, out->r_orth_eps, out->bias, s, len,
                          &out->pg_meta[p], out->pg_mu + (size_t)p * R_SUB,
                          out->pg_lo + (size_t)p * R_SUB, out->pg_hi + (size_t)p * R_SUB);
    }
    #pragma omp parallel for schedule(static)
    for (int64_t mi = 0; mi < (int64_t)out->n_macros; mi++) {
        uint32_t m = (uint32_t)mi;
        uint32_t s = m * VH_MACRO_PGS * VH_PAGE;
        uint32_t span = VH_MACRO_PGS * VH_PAGE;
        uint32_t len = (V - s < span) ? (V - s) : span;
        compute_spec_meta(u_flt, out->r_row_norm, out->r_orth_eps, out->bias, s, len,
                          &out->mac_meta[m], out->mac_mu + (size_t)m * R_SUB,
                          out->mac_lo + (size_t)m * R_SUB, out->mac_hi + (size_t)m * R_SUB);
    }
    free(u_flt);
    return 0;
}

static void free_lm_head(SpecLMHead *idx) {
    x_aligned_free(idx->w_u8); x_aligned_free(idx->w_scales); x_aligned_free(idx->bias);
    free(idx->orig_id);
    free(idx->sp_blk_meta); free(idx->sp_pg_meta);
    x_aligned_free(idx->sp_blk_mu); x_aligned_free(idx->sp_blk_lo); x_aligned_free(idx->sp_blk_hi);
    x_aligned_free(idx->sp_pg_mu);  x_aligned_free(idx->sp_pg_lo);  x_aligned_free(idx->sp_pg_hi);
    x_aligned_free(idx->V_sub); x_aligned_free(idx->u_row_u8); x_aligned_free(idx->u_row_s);
    x_aligned_free(idx->r_row_norm); x_aligned_free(idx->r_orth_eps);
    free(idx->mac_meta); free(idx->pg_meta); free(idx->blk_meta);
    x_aligned_free(idx->mac_mu); x_aligned_free(idx->mac_lo); x_aligned_free(idx->mac_hi);
    x_aligned_free(idx->pg_mu);  x_aligned_free(idx->pg_lo);  x_aligned_free(idx->pg_hi);
    x_aligned_free(idx->blk_mu); x_aligned_free(idx->blk_lo); x_aligned_free(idx->blk_hi);
}

/* ============================================================================
 * Dense Reference + Spatial Baseline + NEW Spectral-32D + Batch-16 Speculative
 * ============================================================================ */
static float row_logit(const SpecLMHead *idx, const SpecQuery *q, uint32_t r) {
    int32_t raw = dot_u8s8_full(idx->w_u8 + (size_t)r * idx->D_pad, q->xq, idx->D_pad) - 128 * q->xsum;
    return (idx->bias ? idx->bias[r] : 0.0f) + (float)raw * idx->w_scales[r] * q->xsc;
}

static uint32_t dense_argmax(const SpecLMHead *idx, const float *h, float *logits_buf, float *out_sc) {
    SpecQuery q; prepare_query(idx, h, &q);
    uint32_t V8 = (idx->V / 8u) * 8u;
    #pragma omp parallel for schedule(static)
    for (int64_t ri = 0; ri < (int64_t)(V8 / 8u); ri++) {
        uint32_t r = (uint32_t)ri * 8u;
        int32_t ds[8];
        dot8_u8s8_full(idx->w_u8 + (size_t)r * idx->D_pad, idx->D_pad, q.xq, ds);
        int32_t off = 128 * q.xsum;
        for (uint32_t k = 0; k < 8u; k++) {
            float b = idx->bias ? idx->bias[r + k] : 0.0f;
            logits_buf[r + k] = b + (float)(ds[k] - off) * idx->w_scales[r + k] * q.xsc;
        }
    }
    for (uint32_t r = V8; r < idx->V; r++) logits_buf[r] = row_logit(idx, &q, r);
    float best = VH_NEG_INF; uint32_t bid = 0;
    for (uint32_t r = 0; r < idx->V; r++) {
        if (logits_buf[r] > best) { best = logits_buf[r]; bid = r; }
    }
    free_query(&q);
    *out_sc = best;
    return idx->orig_id[bid];
}

/* Spatial 2-Tier 896D Vocabulary Horizon Baseline */
static uint32_t spatial_vh_argmax(const SpecLMHead *idx, const float *h, float *out_sc, uint64_t *out_eval) {
    SpecQuery q; prepare_query(idx, h, &q);
    double xnorm = (double)q.t_norm * (double)q.t_norm + (double)q.x_perp_norm * (double)q.x_perp_norm;
    xnorm = sqrt(xnorm);
    double *pg_ub = (double *)malloc(idx->n_pages * sizeof(double));
    uint32_t *order = (uint32_t *)malloc(idx->n_pages * sizeof(uint32_t));
    #pragma omp parallel for schedule(static)
    for (int64_t pi = 0; pi < (int64_t)idx->n_pages; pi++) {
        uint32_t p = (uint32_t)pi;
        const SpatialMeta *m = &idx->sp_pg_meta[p];
        int32_t rb = dot_u8s8_full(idx->sp_pg_mu + (size_t)p * idx->D_pad, q.xq, idx->D_pad) - 128 * q.xsum;
        double ub_ball = (double)rb * (double)m->s_mu * (double)q.xsc + (double)m->radius * xnorm + (double)m->b_max + VH_EPS;
        int32_t rx = dot_aabb_full(idx->sp_pg_lo + (size_t)p * idx->D_pad,
                                   idx->sp_pg_hi + (size_t)p * idx->D_pad, q.xp, q.xn, idx->D_pad) - 128 * q.xsum;
        double ux = (double)rx * (double)m->s_box * (double)q.xsc;
        double ub_box = ux + fabs(ux) * (VH_ETA - 1.0) + (double)m->b_max + VH_EPS;
        pg_ub[p] = (ub_ball < ub_box) ? ub_ball : ub_box;
        order[p] = p;
    }
    /* Partial sort: bring top-4 pages forward to seed strong threshold */
    for (uint32_t k = 0; k < 4u && k < idx->n_pages; k++) {
        uint32_t bp = k;
        for (uint32_t j = k + 1u; j < idx->n_pages; j++) if (pg_ub[order[j]] > pg_ub[order[bp]]) bp = j;
        uint32_t t = order[k]; order[k] = order[bp]; order[bp] = t;
    }
    double best = VH_NEG_INF; uint32_t bid = 0; uint64_t ev = 0;
    for (uint32_t oi = 0; oi < idx->n_pages; oi++) {
        uint32_t p = order[oi];
        if (pg_ub[p] < best) continue;
        uint32_t b0 = p * VH_BPG, b1 = b0 + VH_BPG;
        if (b1 > idx->n_blocks) b1 = idx->n_blocks;
        for (uint32_t b = b0; b < b1; b++) {
            const SpatialMeta *bm = &idx->sp_blk_meta[b];
            int32_t rb = dot_u8s8_full(idx->sp_blk_mu + (size_t)b * idx->D_pad, q.xq, idx->D_pad) - 128 * q.xsum;
            double ub = (double)rb * (double)bm->s_mu * (double)q.xsc + (double)bm->radius * xnorm + (double)bm->b_max + VH_EPS;
            if (ub < best) continue;
            for (uint32_t r = bm->start; r < bm->start + bm->len; r++) {
                float s = row_logit(idx, &q, r);
                ev++;
                if ((double)s > best) { best = (double)s; bid = r; }
            }
        }
    }
    free(pg_ub); free(order); free_query(&q);
    *out_sc = (float)best; *out_eval = ev;
    return idx->orig_id[bid];
}

/* Certified 32D Spectral Node Upper Bound (1 YMM load = 32 bytes!) */
static inline double spec_node_ub(const SpecNodeMeta *m, const uint8_t *mu32,
                                  const uint8_t *lo32, const uint8_t *hi32, const SpecQuery *q) {
    int32_t r_ball = dot_u8s8_32(mu32, q->tq) - 128 * q->tsum;
    double center = (double)r_ball * (double)m->s_mu * (double)q->tsc;
    double ub_b = center + (double)m->radius_u * (double)q->t_norm;
    int32_t r_box = dot_aabb32_ub(lo32, hi32, q->tp, q->tn) - 128 * (q->tsum_p + q->tsum_n);
    double u_x = (double)r_box * (double)m->s_box * (double)q->tsc;
    double ub_x = u_x + fabs(u_x) * (VH_ETA - 1.0);
    double u_ub = (ub_b < ub_x) ? ub_b : ub_x;
    /* Add certified query-quantization + residual + orthogonality upper bound */
    return u_ub
         + (double)m->res_norm_max * (double)q->x_perp_norm
         + (double)m->eps_orth_max * (double)q->t_norm
         + (double)(m->radius_u + 1.0f) * (double)q->q_u_err_sum
         + (double)m->b_max + VH_EPS;
}

/* NEW: 3-Tier Spectral-SVD-Prune Exact Argmax */
static uint32_t spectral_vh_argmax(const SpecLMHead *idx, const float *h, float *out_sc, uint64_t *out_eval) {
    SpecQuery q; prepare_query(idx, h, &q);

    /* 1. Macro tier (in L1d!) */
    double mac_ub[256];
    int mac_ord[256];
    memset(mac_ord, 0, sizeof(mac_ord));
    #pragma omp parallel for schedule(static)
    for (int64_t mi = 0; mi < (int64_t)idx->n_macros; mi++) {
        uint32_t m = (uint32_t)mi;
        mac_ub[m] = spec_node_ub(&idx->mac_meta[m], idx->mac_mu + (size_t)m * R_SUB,
                                 idx->mac_lo + (size_t)m * R_SUB, idx->mac_hi + (size_t)m * R_SUB, &q);
        mac_ord[m] = (int)m;
    }
    for (uint32_t i = 1; i < idx->n_macros; i++) {
        int key = mac_ord[i]; double kv = mac_ub[key]; int j = (int)i - 1;
        while (j >= 0 && mac_ub[mac_ord[j]] < kv) { mac_ord[j + 1] = mac_ord[j]; j--; }
        mac_ord[j + 1] = key;
    }

    /* Seed initial threshold from top-1 macro's first page sample (16 rows) */
    double best = VH_NEG_INF; uint32_t bid = 0; uint64_t ev = 0;
    uint32_t m0 = (uint32_t)mac_ord[0];
    uint32_t s0 = idx->mac_meta[m0].start;
    for (uint32_t r = s0; r < s0 + VH_BLOCK && r < idx->V; r++) {
        float sc = row_logit(idx, &q, r); ev++;
        if ((double)sc > best) { best = (double)sc; bid = r; }
    }

    /* Compute page upper bounds ONLY inside unpruned macros! */
    for (uint32_t mi = 0; mi < idx->n_macros; mi++) {
        uint32_t m = (uint32_t)mac_ord[mi];
        if (mac_ub[m] < best) break; /* sorted descending -> early exit! */
        uint32_t p0 = m * VH_MACRO_PGS, p1 = p0 + VH_MACRO_PGS;
        if (p1 > idx->n_pages) p1 = idx->n_pages;

        double pg_ub[VH_MACRO_PGS];
        int pg_ord[VH_MACRO_PGS];
        uint32_t np = p1 - p0;
        for (uint32_t pi = 0; pi < np; pi++) {
            uint32_t p = p0 + pi;
            pg_ub[pi] = spec_node_ub(&idx->pg_meta[p], idx->pg_mu + (size_t)p * R_SUB,
                                     idx->pg_lo + (size_t)p * R_SUB, idx->pg_hi + (size_t)p * R_SUB, &q);
            pg_ord[pi] = (int)pi;
        }
        for (uint32_t i = 1; i < np; i++) {
            int key = pg_ord[i]; double kv = pg_ub[key]; int j = (int)i - 1;
            while (j >= 0 && pg_ub[pg_ord[j]] < kv) { pg_ord[j + 1] = pg_ord[j]; j--; }
            pg_ord[j + 1] = key;
        }
        for (uint32_t pi = 0; pi < np; pi++) {
            uint32_t p_local = (uint32_t)pg_ord[pi];
            if (pg_ub[p_local] < best) break;
            uint32_t p = p0 + p_local;
            uint32_t b0 = p * VH_BPG, b1 = b0 + VH_BPG;
            if (b1 > idx->n_blocks) b1 = idx->n_blocks;
            for (uint32_t b = b0; b < b1; b++) {
                double bub = spec_node_ub(&idx->blk_meta[b], idx->blk_mu + (size_t)b * R_SUB,
                                          idx->blk_lo + (size_t)b * R_SUB, idx->blk_hi + (size_t)b * R_SUB, &q);
                if (bub < best) continue;
                const SpecNodeMeta *bm = &idx->blk_meta[b];
                /* Row-level 32-byte spectral pre-screen BEFORE reading 896-byte full weights! */
                for (uint32_t r = bm->start; r < bm->start + bm->len; r++) {
                    int32_t ru = dot_u8s8_32(idx->u_row_u8 + (size_t)r * R_SUB, q.tq) - 128 * q.tsum;
                    double row_u = (double)ru * (double)idx->u_row_s[r] * (double)q.tsc;
                    /* Account for u_row_u8 quantization error: 0.5 * u_row_s * ||t_q||_1 * tsc + t quantization */
                    double row_ub = row_u
                                  + 0.5 * (double)idx->u_row_s[r] * (double)(abs(q.tsum_p) + abs(q.tsum_n)) * (double)q.tsc
                                  + (double)idx->u_row_s[r] * 127.0 * (double)q.q_u_err_sum
                                  + (double)idx->r_row_norm[r] * (double)q.x_perp_norm
                                  + (double)idx->r_orth_eps[r] * (double)q.t_norm
                                  + (idx->bias ? (double)idx->bias[r] : 0.0) + VH_EPS;
                    if (row_ub < best) continue;
                    float sc = row_logit(idx, &q, r);
                    ev++;
                    if ((double)sc > best) { best = (double)sc; bid = r; }
                }
            }
        }
    }

    free_query(&q);
    *out_sc = (float)best; *out_eval = ev;
    return idx->orig_id[bid];
}

/* Dense B=16 Register-Tiled Batch GEMM Argmax (for comparison & Batch amortization) */
static void dense_batch16_argmax(const SpecLMHead *idx, const float *H16,
                                 uint32_t out_ids[16], float out_sc[16]) {
    SpecQuery qs[16];
    for (int b = 0; b < 16; b++) prepare_query(idx, H16 + (size_t)b * idx->D, &qs[b]);
    uint32_t V8 = (idx->V / 8u) * 8u;
    float best[16]; uint32_t bid[16];
    for (int b = 0; b < 16; b++) { best[b] = VH_NEG_INF; bid[b] = 0; }

    #pragma omp parallel
    {
        float lbest[16]; uint32_t lbid[16];
        for (int b = 0; b < 16; b++) { lbest[b] = VH_NEG_INF; lbid[b] = 0; }
        #pragma omp for schedule(static)
        for (int64_t ri = 0; ri < (int64_t)(V8 / 8u); ri++) {
            uint32_t r = (uint32_t)ri * 8u;
            const uint8_t *wb = idx->w_u8 + (size_t)r * idx->D_pad;
            for (int grp = 0; grp < 16; grp += 4) {
                int32_t ds[4][8];
                dot8x4_u8s8_full(wb, idx->D_pad,
                                 qs[grp+0].xq, qs[grp+1].xq, qs[grp+2].xq, qs[grp+3].xq, ds);
                for (int t = 0; t < 4; t++) {
                    int b = grp + t;
                    int32_t off = 128 * qs[b].xsum;
                    float xsc = qs[b].xsc;
                    for (uint32_t k = 0; k < 8u; k++) {
                        float bs = idx->bias ? idx->bias[r + k] : 0.0f;
                        float s = bs + (float)(ds[t][k] - off) * idx->w_scales[r + k] * xsc;
                        if (s > lbest[b]) { lbest[b] = s; lbid[b] = r + k; }
                    }
                }
            }
        }
        #pragma omp critical
        {
            for (int b = 0; b < 16; b++) {
                if (lbest[b] > best[b]) { best[b] = lbest[b]; bid[b] = lbid[b]; }
            }
        }
    }
    for (uint32_t r = V8; r < idx->V; r++) {
        for (int b = 0; b < 16; b++) {
            float s = row_logit(idx, &qs[b], r);
            if (s > best[b]) { best[b] = s; bid[b] = r; }
        }
    }
    for (int b = 0; b < 16; b++) {
        out_ids[b] = idx->orig_id[bid[b]]; out_sc[b] = best[b];
        free_query(&qs[b]);
    }
}

/* ============================================================================
 * Synthetic Generators: Clustered + Spectral-Decay Unclustered + Flat Control
 * ============================================================================ */
static void gen_lm_weights(float *W, float *bias, uint32_t V, uint32_t D, int mode, uint64_t seed) {
    FastRng rng = { seed };
    float inv_sqD = 1.0f / sqrtf((float)D);
    if (mode == 1) {
        /* Clustered semantic LM-head (unordered rows -> spectral clustering finds them!) */
        uint32_t n_cl = 256u;
        float *cen = (float *)malloc((size_t)n_cl * D * sizeof(float));
        for (uint32_t c = 0; c < n_cl; c++)
            for (uint32_t d = 0; d < D; d++) cen[(size_t)c * D + d] = rng_gauss(&rng) * inv_sqD * 2.5f;
        #pragma omp parallel for schedule(static)
        for (int64_t ri = 0; ri < (int64_t)V; ri++) {
            uint32_t r = (uint32_t)ri;
            FastRng lr = { seed ^ ((uint64_t)(r + 1u) * 0x9E3779B97F4A7C15ULL) };
            /* Hash row into random cluster (simulates unsorted token IDs!) */
            uint32_t c = (uint32_t)(((uint64_t)r * 2654435761u) & (n_cl - 1u));
            const float *mu = cen + (size_t)c * D;
            float *wr = W + (size_t)r * D;
            for (uint32_t d = 0; d < D; d++) wr[d] = mu[d] + rng_gauss(&lr) * 0.20f * inv_sqD;
            if (bias) bias[r] = rng_gauss(&lr) * 0.2f;
        }
        free(cen);
    } else if (mode == 2) {
        /* Unclustered Spectral-Decay LM-head (rank-16 power-law + noise; realistic trained weights) */
        uint32_t R = 16u;
        float *B = (float *)malloc((size_t)R * D * sizeof(float));
        for (uint32_t k = 0; k < R; k++)
            for (uint32_t d = 0; d < D; d++) B[(size_t)k * D + d] = rng_gauss(&rng) * inv_sqD;
        mgs_orthonormalize(B, R, D, D);
        #pragma omp parallel for schedule(static)
        for (int64_t ri = 0; ri < (int64_t)V; ri++) {
            uint32_t r = (uint32_t)ri;
            FastRng lr = { seed ^ ((uint64_t)(r + 1u) * 0xBF58476D1CE4E5B9ULL) };
            float *wr = W + (size_t)r * D;
            for (uint32_t d = 0; d < D; d++) wr[d] = rng_gauss(&lr) * 0.12f * inv_sqD;
            for (uint32_t k = 0; k < R; k++) {
                float c = rng_gauss(&lr) * (3.0f / (1.0f + 0.35f * (float)k));
                for (uint32_t d = 0; d < D; d++) wr[d] += c * B[(size_t)k * D + d];
            }
            if (bias) bias[r] = rng_gauss(&lr) * 0.2f;
        }
        free(B);
    } else {
        /* Isotropic flat negative control */
        #pragma omp parallel for schedule(static)
        for (int64_t ri = 0; ri < (int64_t)V; ri++) {
            uint32_t r = (uint32_t)ri;
            FastRng lr = { seed ^ ((uint64_t)(r + 1u) * 0x94D049BB133111EBULL) };
            for (uint32_t d = 0; d < D; d++) W[(size_t)r * D + d] = rng_gauss(&lr) * inv_sqD;
            if (bias) bias[r] = rng_gauss(&lr) * 0.2f;
        }
    }
}

static int run_case(const char *name, uint32_t V, uint32_t D, int mode, int nq) {
    printf("=== %s (V=%u, D=%u, queries=%d) ===\n", name, V, D, nq);
    float *W = (float *)malloc((size_t)V * D * sizeof(float));
    float *bias = (float *)malloc((size_t)V * sizeof(float));
    gen_lm_weights(W, bias, V, D, mode, 0x20261212ULL + (uint64_t)mode);

    SpecLMHead idx;
    double tb0 = now_ms();
    if (build_lm_head(W, bias, V, D, (mode != 0), &idx) != 0) { free(W); free(bias); return 1; }
    double tb1 = now_ms();
    printf("  Build (SVD32 + Cluster + DualBounds): %.1f ms (SpecIdx=%.2f MiB vs Dense=%.2f MiB)\n",
           tb1 - tb0,
           (double)((size_t)V * R_SUB + (size_t)idx.n_pages * R_SUB * 3u + (size_t)idx.n_blocks * R_SUB * 3u) / 1048576.0,
           (double)((size_t)V * idx.D_pad) / 1048576.0);

    float *Q = (float *)malloc((size_t)nq * D * sizeof(float));
    FastRng qr = { 0x9988776655443322ULL };
    for (int qi = 0; qi < nq; qi++) {
        uint32_t pick = (uint32_t)(rng_next(&qr) % V);
        for (uint32_t d = 0; d < D; d++) {
            Q[(size_t)qi * D + d] = W[(size_t)pick * D + d] * 6.0f + rng_gauss(&qr) * 0.04f;
        }
    }

    float *logits = (float *)malloc((size_t)V * sizeof(float));
    uint32_t *ref_id = (uint32_t *)malloc((size_t)nq * sizeof(uint32_t));
    float *ref_sc = (float *)malloc((size_t)nq * sizeof(float));

    double td0 = now_ms();
    for (int qi = 0; qi < nq; qi++) ref_id[qi] = dense_argmax(&idx, Q + (size_t)qi * D, logits, &ref_sc[qi]);
    double td1 = now_ms();
    double ms_dense = (td1 - td0) / nq;

    /* Spatial baseline (only 6 queries to keep runtime fast on 152K) */
    int nq_sp = (nq < 8) ? nq : 8;
    uint64_t sp_ev = 0; uint32_t sp_miss = 0;
    double tsp0 = now_ms();
    for (int qi = 0; qi < nq_sp; qi++) {
        float sc; uint64_t ev;
        uint32_t got = spatial_vh_argmax(&idx, Q + (size_t)qi * D, &sc, &ev);
        sp_ev += ev;
        if (got != ref_id[qi] && fabsf(sc - ref_sc[qi]) > 1e-4f) sp_miss++;
    }
    double tsp1 = now_ms();
    double ms_spatial = (tsp1 - tsp0) / nq_sp;

    /* NEW: Spectral-32D 3-Tier Argmax */
    uint64_t sx_ev = 0; uint32_t sx_miss = 0;
    double tsx0 = now_ms();
    for (int qi = 0; qi < nq; qi++) {
        float sc; uint64_t ev;
        uint32_t got = spectral_vh_argmax(&idx, Q + (size_t)qi * D, &sc, &ev);
        sx_ev += ev;
        if (got != ref_id[qi] && fabsf(sc - ref_sc[qi]) > 1e-4f) sx_miss++;
    }
    double tsx1 = now_ms();
    double ms_spec = (tsx1 - tsx0) / nq;

    /* Dense Batch-16 Speculative Verification */
    uint32_t b16_ids[16]; float b16_sc[16]; uint32_t b16_miss = 0;
    double tb16_0 = now_ms();
    if (nq >= 16) {
        dense_batch16_argmax(&idx, Q, b16_ids, b16_sc);
        for (int b = 0; b < 16; b++) {
            if (b16_ids[b] != ref_id[b] && fabsf(b16_sc[b] - ref_sc[b]) > 1e-4f) b16_miss++;
        }
    }
    double tb16_1 = now_ms();

    printf("  Dense INT8 B=1       : %6.3f ms/tok (%7.1f tok/s) [baseline 1.00x]\n", ms_dense, 1000.0 / ms_dense);
    printf("  Spatial-896D Horizon : %6.3f ms/tok (%7.1f tok/s) | %5.2fx | eval=%.2f%% | misses=%u/%d\n",
           ms_spatial, 1000.0 / ms_spatial, ms_dense / ms_spatial, 100.0 * sp_ev / ((double)nq_sp * V), sp_miss, nq_sp);
    printf("  NEW Spectral-32D BVH : %6.3f ms/tok (%7.1f tok/s) | %5.2fx | eval=%.3f%% | misses=%u/%d\n",
           ms_spec, 1000.0 / ms_spec, ms_dense / ms_spec, 100.0 * sx_ev / ((double)nq * V), sx_miss, nq);
    if (nq >= 16) {
        double ms_b16 = (tb16_1 - tb16_0) / 16.0;
        printf("  Dense Batch-16 GEMM  : %6.3f ms/tok (%7.1f tok/s) | %5.2fx | misses=%u/16\n",
               ms_b16, 1000.0 / ms_b16, ms_dense / ms_b16, b16_miss);
    }
    printf("\n");

    free(W); free(bias); free(Q); free(logits); free(ref_id); free(ref_sc);
    free_lm_head(&idx);
    return (sp_miss != 0 || sx_miss != 0) ? 1 : 0;
}

/* Real LM-head weights from a raw f32 dump: ./xeno_spectral_lmhead --weights file.bin V D */
static int run_real_weights(const char *path, uint32_t V, uint32_t D) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 2; }
    float *W = (float *)malloc((size_t)V * D * sizeof(float));
    if (!W) { fclose(f); return 2; }
    size_t got = fread(W, sizeof(float), (size_t)V * D, f);
    fclose(f);
    if (got != (size_t)V * D) {
        fprintf(stderr, "short read: %zu / %zu floats\n", got, (size_t)V * D);
        free(W);
        return 2;
    }
    printf("=== Real LM-head: %s (V=%u, D=%u) ===\n", path, V, D);

    SpecLMHead idx;
    double tb0 = now_ms();
    if (build_lm_head(W, NULL, V, D, 1, &idx) != 0) { free(W); return 1; }
    double tb1 = now_ms();
    printf("  Build (SVD32 + Cluster + DualBounds): %.1f ms (SpecIdx=%.2f MiB vs Dense=%.2f MiB)\n",
           tb1 - tb0,
           (double)((size_t)V * R_SUB + (size_t)idx.n_pages * R_SUB * 3u + (size_t)idx.n_blocks * R_SUB * 3u) / 1048576.0,
           (double)((size_t)V * idx.D_pad) / 1048576.0);

    const int nq = 16;
    float *Q = (float *)malloc((size_t)nq * D * sizeof(float));
    FastRng qr = { 0xDEADBEEFCAFE0123ULL };
    for (int qi = 0; qi < nq; qi++) {
        uint32_t pick = (uint32_t)(rng_next(&qr) % V);
        for (uint32_t d = 0; d < D; d++)
            Q[(size_t)qi * D + d] = W[(size_t)pick * D + d] * 6.0f + rng_gauss(&qr) * 0.04f;
    }
    float *logits = (float *)malloc((size_t)V * sizeof(float));
    uint32_t *ref_id = (uint32_t *)malloc((size_t)nq * sizeof(uint32_t));
    float *ref_sc = (float *)malloc((size_t)nq * sizeof(float));

    double td0 = now_ms();
    for (int qi = 0; qi < nq; qi++) ref_id[qi] = dense_argmax(&idx, Q + (size_t)qi * D, logits, &ref_sc[qi]);
    double td1 = now_ms();
    uint64_t ev = 0; uint32_t miss = 0;
    double ts0 = now_ms();
    for (int qi = 0; qi < nq; qi++) {
        float sc; uint64_t e;
        uint32_t got = spectral_vh_argmax(&idx, Q + (size_t)qi * D, &sc, &e);
        ev += e;
        if (got != ref_id[qi] && fabsf(sc - ref_sc[qi]) > 1e-4f) miss++;
    }
    double ts1 = now_ms();
    double ms_dense = (td1 - td0) / nq, ms_spec = (ts1 - ts0) / nq;
    printf("  Dense INT8 B=1       : %6.3f ms/tok (%7.1f tok/s) [baseline 1.00x]\n", ms_dense, 1000.0 / ms_dense);
    printf("  NEW Spectral-32D BVH : %6.3f ms/tok (%7.1f tok/s) | %5.2fx | eval=%.3f%% | misses=%u/%d\n",
           ms_spec, 1000.0 / ms_spec, ms_dense / ms_spec, 100.0 * ev / ((double)nq * V), miss, nq);
#ifdef XENO_EXPERIMENT_QPAR
    /* Same calls, 16 independent queries spread across threads; each result is exact. */
    uint32_t qp_miss = 0;
    double tq0 = now_ms();
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:qp_miss)
    for (int qi = 0; qi < nq; qi++) {
        float sc; uint64_t e;
        uint32_t got = spectral_vh_argmax(&idx, Q + (size_t)qi * D, &sc, &e);
        if (got != ref_id[qi] && fabsf(sc - ref_sc[qi]) > 1e-4f) qp_miss++;
    }
    double ms_qpar = (now_ms() - tq0) / nq;
    printf("  Spectral-32D query-par : %6.3f ms/tok (%7.1f tok/s) | %5.2fx | argmax mismatches=%u/%d\n",
           ms_qpar, 1000.0 / ms_qpar, ms_dense / ms_qpar, qp_miss, nq);
    if (nq >= 16) {
        uint32_t b16_ids[16]; float b16_sc[16];
        double tb0 = now_ms();
        dense_batch16_argmax(&idx, Q, b16_ids, b16_sc);
        double ms_b16 = (now_ms() - tb0) / 16.0;
        printf("  Dense Batch-16 GEMM    : %6.3f ms/tok (%7.1f tok/s) | qpar spectral vs B16: %5.2fx\n",
               ms_b16, 1000.0 / ms_b16, ms_b16 / ms_qpar);
    }
#endif
#ifdef XENO_EXPERIMENT_UNION
    /* Optimistic batch-pruning probe: with the EXACT dense maxima as thresholds, how many
     * rows can be pruned for ALL 16 queries at once? (oracle threshold = upper limit) */
    {
        SpecQuery qs[16];
        for (int b = 0; b < 16; b++) prepare_query(&idx, Q + (size_t)b * D, &qs[b]);
        uint64_t rows_all = 0;
        double tu0 = now_ms();
        for (uint32_t r = 0; r < V; r++) {
            int all = 1;
            for (int b = 0; b < 16; b++) {
                const SpecQuery *q = &qs[b];
                int32_t ru = dot_u8s8_32(idx.u_row_u8 + (size_t)r * R_SUB, q->tq) - 128 * q->tsum;
                double rub = (double)ru * (double)idx.u_row_s[r] * (double)q->tsc
                    + 0.5 * (double)idx.u_row_s[r] * (double)(abs(q->tsum_p) + abs(q->tsum_n)) * (double)q->tsc
                    + (double)idx.u_row_s[r] * 127.0 * (double)q->q_u_err_sum
                    + (double)idx.r_row_norm[r] * (double)q->x_perp_norm
                    + (double)idx.r_orth_eps[r] * (double)q->t_norm
                    + (idx.bias ? (double)idx.bias[r] : 0.0) + VH_EPS;
                if (rub >= (double)ref_sc[b]) { all = 0; break; }
            }
            if (all) rows_all++;
        }
        double ms_union = now_ms() - tu0;
        printf("  Oracle union probe     : %.3f ms | rows prunable for ALL 16 queries: %llu/%u (%.2f%%)\n",
               ms_union, (unsigned long long)rows_all, V, 100.0 * (double)rows_all / (double)V);
        for (int b = 0; b < 16; b++) free_query(&qs[b]);
    }
#endif

    free(W); free(Q); free(logits); free(ref_id); free(ref_sc);
    free_lm_head(&idx);
    return miss != 0;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc == 5 && strcmp(argv[1], "--weights") == 0) {
        return run_real_weights(argv[2], (uint32_t)strtoul(argv[3], NULL, 10), (uint32_t)strtoul(argv[4], NULL, 10));
    }
    printf("XENO-SPECTRAL-SVD-PRUNE LM-Head Benchmark (OpenMP threads=%d)\n\n",
           omp_get_max_threads());
    int rc = 0;
    rc |= run_case("Clustered-Unordered-32K (Llama-class)", 32768u, 896u, 1, 20);
    rc |= run_case("Spectral-Decay-32K (Unclustered Rank-16)", 32768u, 896u, 2, 20);
    rc |= run_case("Clustered-Unordered-152K (Qwen2.5-0.5B)", 151936u, 896u, 1, 16);
    rc |= run_case("Spectral-Decay-152K (Unclustered Rank-16)", 151936u, 896u, 2, 16);
    rc |= run_case("Flat-Isotropic-32K (Negative Control)", 32768u, 896u, 0, 16);
    /* Edge cases: partial last block/page/macro (V not a multiple of 256), single row */
    rc |= run_case("Edge-V257-D64 (partial page/macro)", 257u, 64u, 1, 8);
    rc |= run_case("Edge-V1-D32 (single row)", 1u, 32u, 2, 4);
    printf("OVERALL_PARITY: %s\n", rc == 0 ? "PASS (0 MISSES)" : "FAIL");
    return rc;
}
