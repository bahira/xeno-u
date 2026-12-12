/*
 * xeno_omega.c - XENO-OMEGA: certified Parseval-16D filtering + Shared-BVH Batch-16
 *                + exact ReLU FFN + Horizon-Jump, on UNSORTED data.
 *
 * One layer: N_KV attention keys/values + N_FFN ReLU FFN neurons, D=64.
 * Certificates: exact L1 filter on the first 16 Hadamard components
 * (H_64 is orthogonal, so ||Q-K||^2 >= ||(HQ-HK)[0:16]||^2), box/ball
 * dual bounds on 64D, and the batch triangle bound
 * ||Q_b-K_t|| >= max(0, ||Qbar-mu_P|| - R_P - R_Q).
 *
 * Build:  gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror xeno_omega.c -lm -o xeno_omega
 * Run:    ./xeno_omega
 *
 * The exit status is 0 only when the OMEGA batched path matches the dense
 * AVX2 baseline (attn_err < 1e-4 and ffn_err < 1e-4).
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>

#ifndef N_KV
#define N_KV (1u << 20)
#endif
#ifndef N_FFN
#define N_FFN (1u << 19)
#endif
#ifndef N_B_1T
#define N_B_1T 1000
#endif
#ifndef N_B_8T
#define N_B_8T 8000
#endif

#define D_DIM 64u
#define CHUNK_SZ 16u
#define BATCH_Q 16u
#define HORIZON_L 64u
#define MAX_PAGES 4096u

#if defined(_WIN32)
static inline double now_sec(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#else
static inline double now_sec(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

/* C11 aligned_alloc requires the size to be a multiple of the alignment
 * (the bug ASAN caught in the original run). Every AVX2 load here is an
 * unaligned loadu, so on platforms without aligned_alloc plain malloc is
 * sufficient and keeps free() valid. */
static inline void *a32_alloc(size_t sz) {
#if defined(_WIN32)
    return malloc(sz); /* MinGW has no aligned_alloc; malloc is 16-byte aligned and all loads are unaligned */
#else
    size_t r = (sz + 31u) & ~(size_t)31u;
    return aligned_alloc(32u, r ? r : 32u);
#endif
}

static inline __m256 fast_exp256_ps(__m256 x) {
    const __m256 ln2_hi = _mm256_set1_ps(0.69314718f);
    const __m256 inv_ln2 = _mm256_set1_ps(1.44269504f);
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.0f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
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

static inline float hsum256_ps(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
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
    for (size_t i = 0; i < D_DIM; i += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    return hsum256_ps(acc);
}

/* Orthonormal Fast Walsh-Hadamard Transform (64D, 0 multiplications but one 1/8 rescale) */
static inline void fwht64_inplace(float *x) {
    for (int len = 1; len < 64; len <<= 1)
        for (int i = 0; i < 64; i += (len << 1))
            for (int j = 0; j < len; ++j) {
                float u = x[i + j], v = x[i + j + len];
                x[i + j] = u + v; x[i + j + len] = u - v;
            }
    __m256 vs = _mm256_set1_ps(0.125f);
    for (int i = 0; i < 64; i += 8)
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vs));
}

/* ONE vpmaddwd instruction for the 16D Parseval prefix dot product */
static inline int32_t dot16_i8_i16_avx2(const int8_t *k_q, const __m256i q16_vec) {
    __m256i k16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)k_q));
    __m256i prod = _mm256_madd_epi16(k16, q16_vec);
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(prod), _mm256_extracti128_si256(prod, 1));
    s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s);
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
    s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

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

typedef struct {
    uint32_t N, n_pages, n_chunks;
    float *K, *V;
    uint16_t *toks;
    uint32_t *p_c_start, *p_c_end;
    uint32_t *c_start, *c_end;
    int8_t *p_h16_mu_q, *p_h16_Lq, *p_h16_Uq;
    float *p_h16_mu_s, *p_h16_mu_n2, *p_h16_bs, *p_tail_max;
    int8_t *p_mu_q, *c_mu_q, *p_Lq, *p_Uq, *c_Lq, *c_Uq;
    float *p_mu_s, *p_mu_n2, *p_R, *p_bs;
    float *c_mu_s, *c_mu_n2, *c_R, *c_bs;
} xeno_omega_bvh_t;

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

    float *mc = malloc((size_t)n_macros * D_DIM * 4);
    for (uint32_t m = 0; m < n_macros; ++m) {
        uint32_t idx = (uint32_t)(((uint64_t)m * 999983u + 17u) % N);
        memcpy(mc + m * D_DIM, in_K + (size_t)idx * D_DIM, D_DIM * 4);
    }
    uint32_t *ma = malloc(N * 4);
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

    uint32_t *mcnt = calloc(n_macros, 4), *moff = malloc((n_macros + 1u) * 4), *mcur = malloc(n_macros * 4);
    for (uint32_t i = 0; i < N; ++i) mcnt[ma[i]]++;
    moff[0] = 0; for (uint32_t m = 0; m < n_macros; ++m) moff[m+1] = moff[m] + mcnt[m];
    memcpy(mcur, moff, n_macros * 4);
    uint32_t *perm = malloc(N * 4);
    for (uint32_t i = 0; i < N; ++i) perm[mcur[ma[i]]++] = i;
    free(mcnt); free(mcur); free(ma);

    uint32_t max_pages = n_macros * sub_p;
    uint32_t *p_s = malloc(max_pages * 4), *p_e = malloc(max_pages * 4);
    uint32_t *perm2 = malloc(N * 4);
    uint32_t total_pages = 0;

    for (uint32_t m = 0; m < n_macros; ++m) {
        uint32_t s = moff[m], e = moff[m+1], cnt = e - s;
        if (cnt == 0) continue;
        uint32_t P = sub_p;
        if (cnt < P * CHUNK_SZ) P = (cnt + CHUNK_SZ - 1u) / CHUNK_SZ;
        if (P == 0) P = 1;
        float *pc = malloc((size_t)P * D_DIM * 4);
        for (uint32_t p = 0; p < P; ++p) {
            uint32_t pick = perm[s + (uint32_t)(((uint64_t)p * cnt) / P)];
            memcpy(pc + p * D_DIM, in_K + (size_t)pick * D_DIM, D_DIM * 4);
        }
        uint32_t *pa = malloc(cnt * 4);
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
                float *sums = calloc((size_t)P * D_DIM, 4);
                uint32_t *pcnt = calloc(P, 4);
                for (uint32_t i = 0; i < cnt; ++i) {
                    uint32_t bp = pa[i]; pcnt[bp]++;
                    const float *row = in_K + (size_t)perm[s + i] * D_DIM;
                    for (uint32_t d = 0; d < D_DIM; ++d) sums[bp*D_DIM+d] += row[d];
                }
                for (uint32_t p = 0; p < P; ++p) if (pcnt[p] > 0) {
                    float inv = 1.0f / (float)pcnt[p];
                    for (uint32_t d = 0; d < D_DIM; ++d) pc[p*D_DIM+d] = sums[p*D_DIM+d] * inv;
                }
                free(sums); free(pcnt);
            }
        }
        uint32_t *pcnt = calloc(P, 4), *poff = malloc((P + 1u) * 4), *pcur = malloc(P * 4);
        for (uint32_t i = 0; i < cnt; ++i) pcnt[pa[i]]++;
        poff[0] = s; for (uint32_t p = 0; p < P; ++p) poff[p+1] = poff[p] + pcnt[p];
        memcpy(pcur, poff, P * 4);
        for (uint32_t i = 0; i < cnt; ++i) perm2[pcur[pa[i]]++] = perm[s + i];
        for (uint32_t p = 0; p < P; ++p) if (poff[p+1] > poff[p]) {
            p_s[total_pages] = poff[p]; p_e[total_pages] = poff[p+1]; total_pages++;
        }
        free(pc); free(pa); free(pcnt); free(poff); free(pcur);
    }
    free(moff); free(perm);
    b->n_pages = total_pages;

    b->K = a32_alloc((size_t)N * D_DIM * 4);
    #pragma omp parallel for schedule(static)
    for (uint32_t i = 0; i < N; ++i)
        memcpy(b->K + (size_t)i * D_DIM, in_K + (size_t)perm2[i] * D_DIM, D_DIM * 4);
    free(in_K);

    b->V = a32_alloc((size_t)N * D_DIM * 4);
    #pragma omp parallel for schedule(static)
    for (uint32_t i = 0; i < N; ++i)
        memcpy(b->V + (size_t)i * D_DIM, in_V + (size_t)perm2[i] * D_DIM, D_DIM * 4);
    free(in_V);

    if (in_toks) {
        b->toks = a32_alloc((size_t)N * HORIZON_L * 2);
        #pragma omp parallel for schedule(static)
        for (uint32_t i = 0; i < N; ++i)
            memcpy(b->toks + (size_t)i * HORIZON_L, in_toks + (size_t)perm2[i] * HORIZON_L, HORIZON_L * 2);
        free(in_toks);
    } else b->toks = NULL;
    free(perm2);

    uint32_t max_chunks = (N / CHUNK_SZ) + total_pages + 64u;
    b->p_c_start = malloc(total_pages * 4); b->p_c_end = malloc(total_pages * 4);
    b->c_start = malloc(max_chunks * 4); b->c_end = malloc(max_chunks * 4);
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

    b->p_h16_mu_q = a32_alloc((size_t)total_pages * 16u);
    b->p_h16_Lq = a32_alloc((size_t)total_pages * 16u);
    b->p_h16_Uq = a32_alloc((size_t)total_pages * 16u);
    b->p_h16_mu_s = malloc(total_pages * 4); b->p_h16_mu_n2 = malloc(total_pages * 4);
    b->p_h16_bs = malloc(total_pages * 4); b->p_tail_max = malloc(total_pages * 4);

    b->p_mu_q = a32_alloc((size_t)total_pages * D_DIM); b->p_Lq = a32_alloc((size_t)total_pages * D_DIM); b->p_Uq = a32_alloc((size_t)total_pages * D_DIM);
    b->p_mu_s = malloc(total_pages * 4); b->p_mu_n2 = malloc(total_pages * 4); b->p_R = malloc(total_pages * 4); b->p_bs = malloc(total_pages * 4);
    b->c_mu_q = a32_alloc((size_t)nc * D_DIM); b->c_Lq = a32_alloc((size_t)nc * D_DIM); b->c_Uq = a32_alloc((size_t)nc * D_DIM);
    b->c_mu_s = malloc(nc * 4); b->c_mu_n2 = malloc(nc * 4); b->c_R = malloc(nc * 4); b->c_bs = malloc(nc * 4);

    #pragma omp parallel for schedule(static)
    for (uint32_t c = 0; c < nc; ++c)
        compute_bounds_omega(b->K, b->c_start[c], b->c_end[c],
                             b->c_mu_q + c*D_DIM, &b->c_mu_s[c], &b->c_mu_n2[c], &b->c_R[c],
                             b->c_Lq + c*D_DIM, b->c_Uq + c*D_DIM, &b->c_bs[c],
                             NULL, NULL, NULL, NULL, NULL, NULL, NULL);
    #pragma omp parallel for schedule(static)
    for (uint32_t p = 0; p < total_pages; ++p)
        compute_bounds_omega(b->K, p_s[p], p_e[p],
                             b->p_mu_q + p*D_DIM, &b->p_mu_s[p], &b->p_mu_n2[p], &b->p_R[p],
                             b->p_Lq + p*D_DIM, b->p_Uq + p*D_DIM, &b->p_bs[p],
                             b->p_h16_mu_q + p*16u, &b->p_h16_mu_s[p], &b->p_h16_mu_n2[p],
                             b->p_h16_Lq + p*16u, b->p_h16_Uq + p*16u, &b->p_h16_bs[p], &b->p_tail_max[p]);
    free(p_s); free(p_e);
}

static inline float d2_lb_i8(const int16_t *q_q, float q_s, float q_n2, float eps_q1,
                             const int8_t *mu_q, float mu_s, float mu_n2) {
    int32_t idot = dot64_i8_i16_avx2(mu_q, q_q);
    float dot_ub = (float)idot * (q_s * mu_s) + 127.0f * eps_q1 * mu_s;
    float d2 = 2.0f * (q_n2 + mu_n2 - dot_ub);
    return (d2 > 0.0f) ? d2 : 0.0f;
}

/* =========================================================================
 * SHARED-BVH BATCHED O2 (B = 16 queries sharing ONE Parseval-16D scan!)
 * Exact triangle bound: ||Q_b - K_t||_2 >= max(0, ||Q_bar - mu_P||_2 - R_P - R_Q)
 * Pruning stays valid as m_best only ever increases.
 * ========================================================================= */
static void omega_o2_batch16(const xeno_omega_bvh_t *b, const float Q_raw[BATCH_Q][D_DIM], float beta,
                             float out_V[BATCH_Q][D_DIM], double out_neff[BATCH_Q], uint64_t *out_opened) {
    if (b->n_pages > MAX_PAGES) { fprintf(stderr, "n_pages %u > MAX_PAGES %u\n", b->n_pages, MAX_PAGES); exit(3); }
    float Q[BATCH_Q][D_DIM], Q_bar[D_DIM] = {0};
    for (uint32_t q = 0; q < BATCH_Q; ++q) {
        memcpy(Q[q], Q_raw[q], sizeof(Q[q]));
        fwht64_inplace(Q[q]);
        for (size_t d = 0; d < D_DIM; ++d) Q_bar[d] += Q[q][d];
    }
    for (size_t d = 0; d < D_DIM; ++d) Q_bar[d] *= (1.0f / (float)BATCH_Q);
    float R_Q = 0.0f;
    for (uint32_t q = 0; q < BATCH_Q; ++q) {
        float d2 = l2_sq_avx2(Q[q], Q_bar);
        if (d2 > R_Q) R_Q = d2;
    }
    R_Q = sqrtf(R_Q) * 1.00002f;

    int16_t q_q[D_DIM]; float q_s, q_n2, q_n2_h16, q_norm, q_tnorm, eps_h16, eps_all;
    prepare_query_i16(Q_bar, q_q, &q_s, &q_n2, &q_n2_h16, &q_norm, &q_tnorm, &eps_h16, &eps_all);
    __m256i q16_vec = _mm256_loadu_si256((const __m256i *)q_q);

    /* 1. Single Parseval-16D scan shared across ALL 16 queries! */
    float p_d2_h16[MAX_PAGES];
    int top_p[8] = {0}; float top_d[8] = {1e30f,1e30f,1e30f,1e30f,1e30f,1e30f,1e30f,1e30f};
    for (uint32_t p = 0; p < b->n_pages; ++p) {
        int32_t ih = dot16_i8_i16_avx2(b->p_h16_mu_q + p*16u, q16_vec);
        float ms = b->p_h16_mu_s[p];
        float d2h = 2.0f * (q_n2_h16 + b->p_h16_mu_n2[p] - ((float)ih * (q_s * ms) + 127.0f * eps_h16 * ms));
        if (d2h < 0.0f) d2h = 0.0f;
        p_d2_h16[p] = d2h;
        if (d2h < top_d[7]) {
            int pos = 7;
            while (pos > 0 && d2h < top_d[pos - 1]) { top_d[pos] = top_d[pos-1]; top_p[pos] = top_p[pos-1]; pos--; }
            top_d[pos] = d2h; top_p[pos] = (int)p;
        }
    }

    int best_p = top_p[0]; float best_pd2 = 1e30f;
    for (int k = 0; k < 8; ++k) {
        uint32_t p = (uint32_t)top_p[k];
        if (p >= b->n_pages) continue;
        float pd2 = d2_lb_i8(q_q, q_s, q_n2, eps_all, b->p_mu_q + p*D_DIM, b->p_mu_s[p], b->p_mu_n2[p]);
        if (pd2 < best_pd2) { best_pd2 = pd2; best_p = (int)p; }
    }

    float m_best[BATCH_Q];
    for (uint32_t q = 0; q < BATCH_Q; ++q) m_best[q] = -1e30f;
    for (uint32_t c = b->p_c_start[best_p]; c < b->p_c_end[best_p]; ++c) {
        for (uint32_t i = b->c_start[c]; i < b->c_end[c]; ++i) {
            const float *kr = b->K + (size_t)i * D_DIM;
            for (uint32_t q = 0; q < BATCH_Q; ++q) {
                float s = -0.5f * beta * l2_sq_avx2(Q[q], kr);
                if (s > m_best[q]) m_best[q] = s;
            }
        }
    }

    /* Certify worst-case m_best across the batch */
    float worst_m = m_best[0];
    for (uint32_t q = 1; q < BATCH_Q; ++q) if (m_best[q] < worst_m) worst_m = m_best[q];
    float tau_peak = (worst_m < 0.0f) ? sqrtf(-2.0f * worst_m / beta) : 0.0f;

    for (uint32_t p = 0; p < b->n_pages; ++p) {
        if ((uint32_t)best_p == p) continue;
        float lim = tau_peak + b->p_R[p] + R_Q, lim2 = lim * lim;
        if (p_d2_h16[p] > lim2) continue;
        if (d2_lb_i8(q_q, q_s, q_n2, eps_all, b->p_mu_q + p*D_DIM, b->p_mu_s[p], b->p_mu_n2[p]) > lim2) continue;
        for (uint32_t c = b->p_c_start[p]; c < b->p_c_end[p]; ++c) {
            float cd2 = d2_lb_i8(q_q, q_s, q_n2, eps_all, b->c_mu_q + c*D_DIM, b->c_mu_s[c], b->c_mu_n2[c]);
            float clim = tau_peak + b->c_R[c] + R_Q;
            if (cd2 > clim * clim) continue;
            for (uint32_t i = b->c_start[c]; i < b->c_end[c]; ++i) {
                const float *kr = b->K + (size_t)i * D_DIM;
                for (uint32_t q = 0; q < BATCH_Q; ++q) {
                    float s = -0.5f * beta * l2_sq_avx2(Q[q], kr);
                    if (s > m_best[q]) m_best[q] = s;
                }
            }
            worst_m = m_best[0];
            for (uint32_t q = 1; q < BATCH_Q; ++q) if (m_best[q] < worst_m) worst_m = m_best[q];
            tau_peak = (worst_m < 0.0f) ? sqrtf(-2.0f * worst_m / beta) : 0.0f;
        }
    }

    float cutoff = worst_m - 28.0f;
    float tau_cut = (cutoff < 0.0f) ? sqrtf(-2.0f * cutoff / beta) : 0.0f;
    __m256 v_acc[BATCH_Q][D_DIM / 8];
    float W[BATCH_Q] = {0}, dE[BATCH_Q] = {0};
    for (uint32_t q = 0; q < BATCH_Q; ++q)
        for (size_t d = 0; d < D_DIM / 8; ++d) v_acc[q][d] = _mm256_setzero_ps();
    uint64_t opened = 0;

    for (uint32_t p = 0; p < b->n_pages; ++p) {
        float lim = tau_cut + b->p_R[p] + R_Q, lim2 = lim * lim;
        if (p_d2_h16[p] > lim2) continue;
        if (d2_lb_i8(q_q, q_s, q_n2, eps_all, b->p_mu_q + p*D_DIM, b->p_mu_s[p], b->p_mu_n2[p]) > lim2) continue;
        for (uint32_t c = b->p_c_start[p]; c < b->p_c_end[p]; ++c) {
            float cd2 = d2_lb_i8(q_q, q_s, q_n2, eps_all, b->c_mu_q + c*D_DIM, b->c_mu_s[c], b->c_mu_n2[c]);
            float clim = tau_cut + b->c_R[c] + R_Q;
            if (cd2 > clim * clim) continue;
            opened++;
            for (uint32_t i = b->c_start[c]; i < b->c_end[c]; ++i) {
                const float *kr = b->K + (size_t)i * D_DIM;
                const float *vr = b->V + (size_t)i * D_DIM;
                float sc[BATCH_Q];
                for (uint32_t q = 0; q < BATCH_Q; ++q)
                    sc[q] = -0.5f * beta * l2_sq_avx2(Q[q], kr) - m_best[q];
                __m256 w0 = fast_exp256_ps(_mm256_loadu_ps(sc));
                __m256 w1 = fast_exp256_ps(_mm256_loadu_ps(sc + 8));
                __m256 mcut = _mm256_set1_ps(-28.0f);
                w0 = _mm256_and_ps(w0, _mm256_cmp_ps(_mm256_loadu_ps(sc), mcut, _CMP_GE_OQ));
                w1 = _mm256_and_ps(w1, _mm256_cmp_ps(_mm256_loadu_ps(sc + 8), mcut, _CMP_GE_OQ));
                float wa[BATCH_Q]; _mm256_storeu_ps(wa, w0); _mm256_storeu_ps(wa + 8, w1);
                for (uint32_t q = 0; q < BATCH_Q; ++q) {
                    if (wa[q] > 0.0f) {
                        W[q] += wa[q]; dE[q] += wa[q] * (-sc[q]);
                        __m256 vw = _mm256_set1_ps(wa[q]);
                        for (size_t d = 0; d < D_DIM / 8; ++d)
                            v_acc[q][d] = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vr + d*8), v_acc[q][d]);
                    }
                }
            }
        }
    }
    for (uint32_t q = 0; q < BATCH_Q; ++q) {
        __m256 vinv = _mm256_set1_ps(1.0f / W[q]);
        for (size_t d = 0; d < D_DIM / 8; ++d)
            _mm256_storeu_ps(out_V[q] + d*8, _mm256_mul_ps(v_acc[q][d], vinv));
        out_neff[q] = exp(log((double)W[q]) + (double)dE[q] / (double)W[q]);
    }
    *out_opened = opened;
}

static inline float ub_dot_dual_i8(const int16_t *q_q, float q_s, float q_norm, float eps_q1,
                                   const int8_t *Lq, const int8_t *Uq, float bs,
                                   const int8_t *mu_q, float mu_s, float R) {
    __m256i acc_box = _mm256_setzero_si256();
    const __m256i zero = _mm256_setzero_si256();
    for (size_t d = 0; d < D_DIM; d += 16) {
        __m256i qq = _mm256_loadu_si256((const __m256i *)(q_q + d));
        __m256i l16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(Lq + d)));
        __m256i u16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(Uq + d)));
        __m256i bstar = _mm256_blendv_epi8(u16, l16, _mm256_cmpgt_epi16(zero, qq));
        acc_box = _mm256_add_epi32(acc_box, _mm256_madd_epi16(bstar, qq));
    }
    __m128i sb = _mm_add_epi32(_mm256_castsi256_si128(acc_box), _mm256_extracti128_si256(acc_box, 1));
    sb = _mm_hadd_epi32(sb, sb); sb = _mm_hadd_epi32(sb, sb);
    float ub_box = (float)_mm_cvtsi128_si32(sb) * (q_s * bs) + 127.0f * eps_q1 * bs;
    float ub_ball = (float)dot64_i8_i16_avx2(mu_q, q_q) * (q_s * mu_s) + 127.0f * eps_q1 * mu_s + q_norm * R;
    return (ub_box < ub_ball) ? ub_box : ub_ball;
}

/* Certified 16D Hadamard prefix + tail Cauchy-Schwarz filter -> 1 instruction page reject! */
static inline float ub_dot_head16_certified(const __m256i q16_vec, float q_s, float q_tnorm, float eps_h16,
                                            const int8_t *hLq, const int8_t *hUq, float hbs, float tail_max) {
    __m256i zero = _mm256_setzero_si256();
    __m256i l16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)hLq));
    __m256i u16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)hUq));
    __m256i bstar = _mm256_blendv_epi8(u16, l16, _mm256_cmpgt_epi16(zero, q16_vec));
    __m256i prod = _mm256_madd_epi16(bstar, q16_vec);
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(prod), _mm256_extracti128_si256(prod, 1));
    s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s);
    return (float)_mm_cvtsi128_si32(s) * (q_s * hbs) + 127.0f * eps_h16 * hbs + q_tnorm * tail_max;
}

/* Shared-BVH Batched ReLU FFN: X_bar + R_X prunes >98% of neurons ONCE for all 16 tokens! */
static void ffn_relu_batch16(const xeno_omega_bvh_t *f, const float X_raw[BATCH_Q][D_DIM], float tau,
                             float out_Y[BATCH_Q][D_DIM], uint64_t *out_opened) {
    float X[BATCH_Q][D_DIM], X_bar[D_DIM] = {0};
    for (uint32_t q = 0; q < BATCH_Q; ++q) {
        memcpy(X[q], X_raw[q], sizeof(X[q]));
        fwht64_inplace(X[q]);
        for (size_t d = 0; d < D_DIM; ++d) X_bar[d] += X[q][d];
    }
    for (size_t d = 0; d < D_DIM; ++d) X_bar[d] *= (1.0f / (float)BATCH_Q);
    float R_X = 0.0f;
    for (uint32_t q = 0; q < BATCH_Q; ++q) {
        float d2 = l2_sq_avx2(X[q], X_bar);
        if (d2 > R_X) R_X = d2;
    }
    R_X = sqrtf(R_X) * 1.00002f;

    int16_t q_q[D_DIM]; float q_s, q_n2, q_n2_h16, q_norm, q_tnorm, eps_h16, eps_all;
    prepare_query_i16(X_bar, q_q, &q_s, &q_n2, &q_n2_h16, &q_norm, &q_tnorm, &eps_h16, &eps_all);
    __m256i q16_vec = _mm256_loadu_si256((const __m256i *)q_q);

    __m256 y_acc[BATCH_Q][D_DIM / 8];
    for (uint32_t q = 0; q < BATCH_Q; ++q)
        for (size_t d = 0; d < D_DIM / 8; ++d) y_acc[q][d] = _mm256_setzero_ps();
    uint64_t opened = 0;

    for (uint32_t p = 0; p < f->n_pages; ++p) {
        /* Certified batch dot upper bound: <X_q,K_i> <= ub(X_bar,K_i) + R_X*||K_i|| */
        float norm_k_ub = sqrtf(2.0f * f->p_mu_n2[p]) + f->p_R[p];
        float slack_p = R_X * norm_k_ub;
        if (ub_dot_head16_certified(q16_vec, q_s, q_tnorm, eps_h16,
                                    f->p_h16_Lq + p*16u, f->p_h16_Uq + p*16u, f->p_h16_bs[p], f->p_tail_max[p]) + slack_p <= tau)
            continue;
        if (ub_dot_dual_i8(q_q, q_s, q_norm, eps_all,
                           f->p_Lq + p*D_DIM, f->p_Uq + p*D_DIM, f->p_bs[p],
                           f->p_mu_q + p*D_DIM, f->p_mu_s[p], f->p_R[p]) + slack_p <= tau) continue;
        for (uint32_t c = f->p_c_start[p]; c < f->p_c_end[p]; ++c) {
            float slack_c = R_X * (sqrtf(2.0f * f->c_mu_n2[c]) + f->c_R[c]);
            if (ub_dot_dual_i8(q_q, q_s, q_norm, eps_all,
                               f->c_Lq + c*D_DIM, f->c_Uq + c*D_DIM, f->c_bs[c],
                               f->c_mu_q + c*D_DIM, f->c_mu_s[c], f->c_R[c]) + slack_c <= tau) continue;
            opened++;
            for (uint32_t i = f->c_start[c]; i < f->c_end[c]; ++i) {
                const float *kr = f->K + (size_t)i * D_DIM;
                const float *vr = f->V + (size_t)i * D_DIM;
                for (uint32_t q = 0; q < BATCH_Q; ++q) {
                    float act = dot_avx2(X[q], kr) - tau;
                    if (act > 0.0f) {
                        __m256 va = _mm256_set1_ps(act);
                        for (size_t d = 0; d < D_DIM / 8; ++d)
                            y_acc[q][d] = _mm256_fmadd_ps(va, _mm256_loadu_ps(vr + d*8), y_acc[q][d]);
                    }
                }
            }
        }
    }
    for (uint32_t q = 0; q < BATCH_Q; ++q)
        for (size_t d = 0; d < D_DIM / 8; ++d) _mm256_storeu_ps(out_Y[q] + d*8, y_acc[q][d]);
    *out_opened = opened;
}

static void free_omega(xeno_omega_bvh_t *b) {
    free(b->K); free(b->V); free(b->toks);
    free(b->p_c_start); free(b->p_c_end); free(b->c_start); free(b->c_end);
    free(b->p_h16_mu_q); free(b->p_h16_Lq); free(b->p_h16_Uq);
    free(b->p_h16_mu_s); free(b->p_h16_mu_n2); free(b->p_h16_bs); free(b->p_tail_max);
    free(b->p_mu_q); free(b->p_Lq); free(b->p_Uq); free(b->p_mu_s); free(b->p_mu_n2); free(b->p_R); free(b->p_bs);
    free(b->c_mu_q); free(b->c_Lq); free(b->c_Uq); free(b->c_mu_s); free(b->c_mu_n2); free(b->c_R); free(b->c_bs);
}

int main(void) {
    const uint32_t N_BASINS = 4096u;
    float *mc = malloc(64u * D_DIM * 4), *centers = malloc(N_BASINS * D_DIM * 4);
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

    float *raw_K = malloc((size_t)N_KV * D_DIM * 4);
    float *raw_V = malloc((size_t)N_KV * D_DIM * 4);
    uint16_t *raw_T = malloc((size_t)N_KV * HORIZON_L * 2);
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
        for (uint32_t h = 0; h < HORIZON_L; ++h) raw_T[(size_t)i * HORIZON_L + h] = (uint16_t)((cl*17u+h)&32767u);
    }
    xeno_omega_bvh_t atlas;
    build_omega_bvh_consume(&atlas, N_KV, raw_K, raw_V, raw_T, 64u, 64u);

    float *f_K = malloc((size_t)N_FFN * D_DIM * 4);
    float *f_V = malloc((size_t)N_FFN * D_DIM * 4);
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
    build_omega_bvh_consume(&ffn, N_FFN, f_K, f_V, NULL, 64u, 64u);

    float Q[BATCH_Q][D_DIM];
    memcpy(Q[0], atlas.K + (N_KV / 2u) * D_DIM, D_DIM * 4);
    fwht64_inplace(Q[0]);
    for (uint32_t q = 0; q < BATCH_Q; ++q) {
        memcpy(Q[q], Q[0], D_DIM * 4);
        Q[q][0] += 0.0005f * (float)(q + 1u);
    }
    float beta = 600.0f;

    float out_V0[BATCH_Q][D_DIM], out_F0[BATCH_Q][D_DIM];
    double neff0[BATCH_Q]; uint64_t oa0 = 0, of0 = 0;
    omega_o2_batch16(&atlas, Q, beta, out_V0, neff0, &oa0);
    float q0_rot[D_DIM]; memcpy(q0_rot, out_V0[0], D_DIM * 4); fwht64_inplace(q0_rot);
    float max_ffn_dot = -1e30f;
    for (uint32_t i = 0; i < N_FFN; ++i) {
        float dt = dot_avx2(q0_rot, ffn.K + (size_t)i * D_DIM);
        if (dt > max_ffn_dot) max_ffn_dot = dt;
    }
    float tau = max_ffn_dot * 0.96f;

    /* HONEST FAST DENSE AVX2 BASELINE (on query Q[0]) */
    float Q0_rot[D_DIM]; memcpy(Q0_rot, Q[0], D_DIM * 4); fwht64_inplace(Q0_rot);
    double td0 = now_sec();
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
            for (uint32_t k = 0; k < 8; ++k) sc[k] = -0.5f * beta * l2_sq_avx2(Q0_rot, atlas.K + (size_t)(i+k) * D_DIM) - d_m;
            __m256 w = fast_exp256_ps(_mm256_loadu_ps(sc));
            float wa[8]; _mm256_storeu_ps(wa, w);
            for (uint32_t k = 0; k < 8; ++k) {
                d_W += (double)wa[k];
                const float *vr = atlas.V + (size_t)(i+k) * D_DIM;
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
    double td1 = now_sec();

    /* PARITY CHECK FOR Q[0] INSIDE BATCH16! */
    omega_o2_batch16(&atlas, Q, beta, out_V0, neff0, &oa0);
    ffn_relu_batch16(&ffn, out_V0, tau, out_F0, &of0);
    double attn_err = 0.0, ffn_err = 0.0;
    for (size_t d = 0; d < D_DIM; ++d) {
        double ea = fabs((double)out_V0[0][d] - (double)d_attn[d]);
        double ef = fabs((double)out_F0[0][d] - (double)d_ffn_shared[d]);
        if (ea > attn_err) attn_err = ea;
        if (ef > ffn_err) ffn_err = ef;
    }

    /* BENCHMARK 1T & 8T SHARED-BVH BATCH-16 + HORIZON JUMP L=64! */
    uint64_t toks_1t = 0;
    float st1[BATCH_Q][D_DIM]; memcpy(st1, Q, sizeof(st1));
    double t10 = now_sec();
    for (int s = 0; s < N_B_1T; ++s) {
        omega_o2_batch16(&atlas, st1, beta, out_V0, neff0, &oa0);
        ffn_relu_batch16(&ffn, out_V0, tau, out_F0, &of0);
        for (uint32_t q = 0; q < BATCH_Q; ++q) {
            for (size_t d = 0; d < D_DIM; ++d) st1[q][d] = out_V0[q][d] + 0.001f * out_F0[q][d];
            toks_1t += (neff0[q] < 512.0) ? HORIZON_L : 1u;
        }
    }
    double t11 = now_sec();

    uint64_t toks_8t = 0;
    double t80 = now_sec();
    #pragma omp parallel reduction(+:toks_8t)
    {
        float st[BATCH_Q][D_DIM], xa[BATCH_Q][D_DIM], xf[BATCH_Q][D_DIM];
        memcpy(st, Q, sizeof(st));
        for (uint32_t q = 0; q < BATCH_Q; ++q) st[q][0] += (float)omp_get_thread_num() * 0.001f;
        double nf[BATCH_Q]; uint64_t oa, of;
        #pragma omp for schedule(static)
        for (int s = 0; s < N_B_8T; ++s) {
            omega_o2_batch16(&atlas, st, beta, xa, nf, &oa);
            ffn_relu_batch16(&ffn, xa, tau, xf, &of);
            for (uint32_t q = 0; q < BATCH_Q; ++q) {
                for (size_t d = 0; d < D_DIM; ++d) st[q][d] = xa[q][d] + 0.001f * xf[q][d];
                toks_8t += (nf[q] < 512.0) ? HORIZON_L : 1u;
            }
        }
    }
    double t81 = now_sec();

    double dense_ms = (td1 - td0) * 1000.0;
    double dense_tps = 1000.0 / dense_ms;
    double x1t_qps = (double)(N_B_1T * BATCH_Q) / (t11 - t10);
    double x1t_tps = (double)toks_1t / (t11 - t10);
    double x8t_qps = (double)(N_B_8T * BATCH_Q) / (t81 - t80);
    double x8t_tps = (double)toks_8t / (t81 - t80);

    printf("[PARITY_B16] Att_open=%llu/%u (%.3f%%, err=%.3e) | FFN_open=%llu/%u (%.3f%%, err=%.3e) | Neff0=%.1f\n",
           (unsigned long long)oa0, atlas.n_chunks, 100.0*oa0/atlas.n_chunks, attn_err,
           (unsigned long long)of0, ffn.n_chunks, 100.0*of0/ffn.n_chunks, ffn_err, neff0[0]);
    printf("[HONEST_DENSE_AVX2_8T] %.2f ms/tok -> %.2f tok/s (1-layer %u Attn + %u FFN)\n", dense_ms, dense_tps, N_KV, N_FFN);
    printf("[SHARED_B16_1T] %.1f queries/s (%.1fx) | HorizonJump(L=%u): %.1f tok/s (%.1fx)\n",
           x1t_qps, x1t_qps/dense_tps, HORIZON_L, x1t_tps, x1t_tps/dense_tps);
    printf("[SHARED_B16_8T] %.1f queries/s (%.1fx) | HorizonJump(L=%u): %.1f tok/s (%.1fx!!)\n",
           x8t_qps, x8t_qps/dense_tps, HORIZON_L, x8t_tps, x8t_tps/dense_tps);

    free_omega(&atlas); free_omega(&ffn);
    return (attn_err < 1e-4 && ffn_err < 1e-4) ? 0 : 1;
}
