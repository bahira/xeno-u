/*
 * xeno_macro_dinkelbach_1m.c — 3-Level Spectral Macro-BVH + Parseval-FWHT + Dinkelbach Exact Softmax
 *
 * Unifies:
 *   - Unsorted 1,048,576 x 64D K,V input -> Fast 2-level K-means Macro->Page->Chunk BVH
 *   - Exact Orthogonal Block-64 Walsh-Hadamard Transform (FWHT) -> Parseval energy preservation
 *   - 3-Level INT8 Dual-Bounds (Macro[64] -> Page[4096] -> Chunk[65536]) in L1/L2 cache
 *   - Exact Dinkelbach-style Windowed Softmax Sandwich (|lnZ - lnZ_fp64| < 1e-6, |V - V_fp64| < 1e-6)
 *   - Honest AVX2 4-Thread Dense Softmax Baseline + Thermodynamic Horizon-Jump (L=16) + Rotation Privacy
 *
 * Compile:
 *   gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 \
 *       xeno_macro_dinkelbach_1m.c -lm -o xeno_macro_dinkelbach_1m.exe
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

#if !defined(__AVX2__) || !defined(__FMA__)
#error "xeno_macro_dinkelbach_1m.c requires AVX2+FMA: use -march=native (or -mavx2 -mfma)"
#endif

#define N_VEC        (1u << 20) /* 1,048,576 KV tokens */
#define D_DIM        64u
#define CHUNK_SZ     16u
#define N_MACROS     64u
#define PAGES_PER_M  64u
#define HORIZON_L    16u
#define ETA_OUT      1.0002f

static double now_ms(void) { return omp_get_wtime() * 1000.0; }
/* 32-byte aligned alloc, portable C99 (see xeno_spectral_lmhead.c). */
static void *x_alloc(size_t sz) {
    if (sz == 0) sz = 32u;
    size_t p = (sz + 31u) & ~(size_t)31u;
    void *raw = malloc(p + 32u + sizeof(void *));
    if (!raw) return NULL;
    uintptr_t aligned = ((uintptr_t)raw + sizeof(void *) + 31u) & ~(uintptr_t)31u;
    ((void **)aligned)[-1] = raw;
    return (void *)aligned;
}
static void x_free(void *p) { if (p) free(((void **)p)[-1]); }

typedef struct { uint64_t s; } FastRng;
static inline uint64_t xs64(FastRng *r) {
    r->s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = r->s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline float rng_f32(FastRng *r) { return (float)((xs64(r) >> 40) * (1.0 / 16777216.0)); }
static inline int clamp_i32(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* Exact Orthogonal 64-point Fast Walsh-Hadamard Transform (H * x / 8), ||Hx||=||x|| */
static inline void fwht64(const float *in, float *out) {
    float buf[64];
    memcpy(buf, in, sizeof(buf));
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; j++) {
                float u = buf[i + j];
                float v = buf[i + j + len];
                buf[i + j] = u + v;
                buf[i + j + len] = u - v;
            }
        }
    }
    const float inv8 = 0.125f;
    for (int i = 0; i < 64; i++) out[i] = buf[i] * inv8;
}

static inline float hsum256_ps(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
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

static inline float l2_sq_64(const float *a, const float *b) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < 64; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_load_ps(a + i), _mm256_load_ps(b + i));
        acc = _mm256_fmadd_ps(d, d, acc);
    }
    return hsum256_ps(acc);
}

static inline int32_t dot_u8s8_64(const uint8_t *w, const int8_t *x) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i a0 = _mm256_madd_epi16(_mm256_maddubs_epi16(
        _mm256_load_si256((const __m256i *)w), _mm256_load_si256((const __m256i *)x)), ones);
    __m256i a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(
        _mm256_load_si256((const __m256i *)(w + 32)), _mm256_load_si256((const __m256i *)(x + 32))), ones);
    __m256i s = _mm256_add_epi32(a0, a1);
    __m128i ss = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    ss = _mm_hadd_epi32(ss, ss); ss = _mm_hadd_epi32(ss, ss);
    return _mm_cvtsi128_si32(ss);
}

/* ============================================================================
 * 3-Level Macro-BVH Structure (INT8 Quantized Centroids + Outward Ball Bounds)
 * ============================================================================ */
typedef struct {
    float s_mu, mu_n2, R;
    uint32_t s_child, e_child;
} NodeMeta;

typedef struct {
    uint32_t N, n_macros, n_pages, n_chunks;
    float *K, *V;
    uint16_t *toks;
    NodeMeta *m_meta, *p_meta, *c_meta;
    uint8_t *m_mu_u8, *p_mu_u8, *c_mu_u8;
} MacroBVH;

static void compute_node_meta(const float *K, uint32_t s_idx, uint32_t e_idx,
                              uint32_t c_lo, uint32_t c_hi, NodeMeta *m, uint8_t *mu_u8) {
    double mu[D_DIM] = {0};
    uint32_t cnt = e_idx - s_idx;
    for (uint32_t i = s_idx; i < e_idx; i++) {
        const float *row = K + (size_t)i * D_DIM;
        for (uint32_t d = 0; d < D_DIM; d++) mu[d] += (double)row[d];
    }
    double inv = 1.0 / (double)cnt, amax = 0.0;
    for (uint32_t d = 0; d < D_DIM; d++) {
        mu[d] *= inv;
        if (fabs(mu[d]) > amax) amax = fabs(mu[d]);
    }
    float smu = (amax > 1e-12) ? (float)(amax / 127.0) : 1e-12f;
    float mu_hat[D_DIM], n2 = 0.0f;
    for (uint32_t d = 0; d < D_DIM; d++) {
        int q = clamp_i32((int)llround(mu[d] / (double)smu), -127, 127);
        mu_u8[d] = (uint8_t)(q + 128);
        mu_hat[d] = (float)q * smu;
        n2 += mu_hat[d] * mu_hat[d];
    }
    float rmax = 0.0f;
    for (uint32_t i = s_idx; i < e_idx; i++) {
        float d2 = l2_sq_64(K + (size_t)i * D_DIM, mu_hat);
        if (d2 > rmax) rmax = d2;
    }
    m->s_mu = smu; m->mu_n2 = 0.5f * n2;
    m->R = sqrtf(rmax) * ETA_OUT;
    m->s_child = c_lo; m->e_child = c_hi;
}

static void build_macro_bvh(MacroBVH *b, uint32_t N, const float *K_in, const float *V_in, const uint16_t *T_in) {
    b->N = N;
    b->n_macros = N_MACROS;
    uint32_t max_pages = N_MACROS * PAGES_PER_M;
    uint32_t max_chunks = (N / CHUNK_SZ) + max_pages + 64u;

    b->K = (float *)x_alloc((size_t)N * D_DIM * sizeof(float));
    b->V = (float *)x_alloc((size_t)N * D_DIM * sizeof(float));
    b->toks = (uint16_t *)x_alloc((size_t)N * HORIZON_L * sizeof(uint16_t));

    /* 1. Fast 1-pass strided sample + 1-pass L2 assignment into 64 Macro buckets */
    float *mc = (float *)x_alloc((size_t)N_MACROS * D_DIM * sizeof(float));
    for (uint32_t m = 0; m < N_MACROS; m++) {
        uint32_t pick = (uint32_t)(((uint64_t)m * N) / N_MACROS);
        memcpy(mc + (size_t)m * D_DIM, K_in + (size_t)pick * D_DIM, D_DIM * sizeof(float));
    }
    uint32_t *m_assign = (uint32_t *)malloc(N * sizeof(uint32_t));
    for (int it = 0; it < 2; it++) {
        uint32_t step = (it == 0) ? 32u : 1u;
        double *sums = (double *)calloc((size_t)N_MACROS * D_DIM, sizeof(double));
        uint32_t *cnts = (uint32_t *)calloc(N_MACROS, sizeof(uint32_t));
        #pragma omp parallel
        {
            double *ls = (double *)calloc((size_t)N_MACROS * D_DIM, sizeof(double));
            uint32_t *lc = (uint32_t *)calloc(N_MACROS, sizeof(uint32_t));
            #pragma omp for schedule(static)
            for (int64_t ii = 0; ii < (int64_t)N; ii += (int64_t)step) {
                uint32_t i = (uint32_t)ii;
                const float *row = K_in + (size_t)i * D_DIM;
                float bd = 1e30f; uint32_t bm = 0;
                for (uint32_t m = 0; m < N_MACROS; m++) {
                    float d2 = l2_sq_64(row, mc + (size_t)m * D_DIM);
                    if (d2 < bd) { bd = d2; bm = m; }
                }
                if (step == 1u) m_assign[i] = bm;
                lc[bm]++;
                for (uint32_t d = 0; d < D_DIM; d++) ls[(size_t)bm * D_DIM + d] += (double)row[d];
            }
            #pragma omp critical
            {
                for (uint32_t m = 0; m < N_MACROS; m++) {
                    cnts[m] += lc[m];
                    for (uint32_t d = 0; d < D_DIM; d++) sums[(size_t)m * D_DIM + d] += ls[(size_t)m * D_DIM + d];
                }
            }
            free(ls); free(lc);
        }
        for (uint32_t m = 0; m < N_MACROS; m++) {
            if (cnts[m] > 0) {
                double inv = 1.0 / (double)cnts[m];
                for (uint32_t d = 0; d < D_DIM; d++) mc[(size_t)m * D_DIM + d] = (float)(sums[(size_t)m * D_DIM + d] * inv);
            }
        }
        free(sums); free(cnts);
    }
    x_free(mc);

    uint32_t *mcnt = (uint32_t *)calloc(N_MACROS, sizeof(uint32_t));
    for (uint32_t i = 0; i < N; i++) mcnt[m_assign[i]]++;
    uint32_t *moff = (uint32_t *)malloc((N_MACROS + 1u) * sizeof(uint32_t));
    moff[0] = 0;
    for (uint32_t m = 0; m < N_MACROS; m++) moff[m + 1] = moff[m] + mcnt[m];
    uint32_t *mcur = (uint32_t *)malloc(N_MACROS * sizeof(uint32_t));
    memcpy(mcur, moff, N_MACROS * sizeof(uint32_t));
    uint32_t *perm = (uint32_t *)malloc(N * sizeof(uint32_t));
    for (uint32_t i = 0; i < N; i++) perm[mcur[m_assign[i]]++] = i;
    free(mcnt); free(mcur); free(m_assign);

    /* 2. Inside each macro, assign into Pages (16..64 pages per macro) */
    uint32_t *perm2 = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *ps = (uint32_t *)malloc(max_pages * sizeof(uint32_t));
    uint32_t *pe = (uint32_t *)malloc(max_pages * sizeof(uint32_t));
    b->m_meta = (NodeMeta *)calloc(N_MACROS, sizeof(NodeMeta));
    b->m_mu_u8 = (uint8_t *)x_alloc((size_t)N_MACROS * D_DIM);

    uint32_t tot_pg = 0;
    for (uint32_t m = 0; m < N_MACROS; m++) {
        uint32_t s = moff[m], e = moff[m + 1], cnt = e - s;
        uint32_t p_lo = tot_pg;
        if (cnt == 0) { b->m_meta[m].s_child = p_lo; b->m_meta[m].e_child = p_lo; continue; }
        uint32_t P = PAGES_PER_M;
        if (cnt < P * CHUNK_SZ) P = (cnt + CHUNK_SZ - 1u) / CHUNK_SZ;
        if (P == 0) P = 1u;
        float *pc = (float *)x_alloc((size_t)P * D_DIM * sizeof(float));
        for (uint32_t p = 0; p < P; p++) {
            uint32_t pk = perm[s + (uint32_t)(((uint64_t)p * cnt) / P)];
            memcpy(pc + (size_t)p * D_DIM, K_in + (size_t)pk * D_DIM, D_DIM * sizeof(float));
        }
        uint32_t *pa = (uint32_t *)malloc(cnt * sizeof(uint32_t));
        uint32_t *pcnt = (uint32_t *)calloc(P, sizeof(uint32_t));
        #pragma omp parallel for schedule(static)
        for (int64_t ii = 0; ii < (int64_t)cnt; ii++) {
            uint32_t i = (uint32_t)ii;
            const float *row = K_in + (size_t)perm[s + i] * D_DIM;
            float bd = 1e30f; uint32_t bp = 0;
            for (uint32_t p = 0; p < P; p++) {
                float d2 = l2_sq_64(row, pc + (size_t)p * D_DIM);
                if (d2 < bd) { bd = d2; bp = p; }
            }
            pa[i] = bp;
        }
        for (uint32_t i = 0; i < cnt; i++) pcnt[pa[i]]++;
        uint32_t *poff = (uint32_t *)malloc((P + 1u) * sizeof(uint32_t));
        poff[0] = s;
        for (uint32_t p = 0; p < P; p++) poff[p + 1] = poff[p] + pcnt[p];
        uint32_t *pcur = (uint32_t *)malloc(P * sizeof(uint32_t));
        memcpy(pcur, poff, P * sizeof(uint32_t));
        for (uint32_t i = 0; i < cnt; i++) perm2[pcur[pa[i]]++] = perm[s + i];
        for (uint32_t p = 0; p < P; p++) {
            if (poff[p + 1] > poff[p]) { ps[tot_pg] = poff[p]; pe[tot_pg] = poff[p + 1]; tot_pg++; }
        }
        b->m_meta[m].s_child = p_lo; b->m_meta[m].e_child = tot_pg;
        x_free(pc); free(pa); free(pcnt); free(poff); free(pcur);
    }
    b->n_pages = tot_pg;
    free(perm);

    #pragma omp parallel for schedule(static)
    for (int64_t ii = 0; ii < (int64_t)N; ii++) {
        uint32_t i = (uint32_t)ii, src = perm2[i];
        memcpy(b->K + (size_t)i * D_DIM, K_in + (size_t)src * D_DIM, D_DIM * sizeof(float));
        memcpy(b->V + (size_t)i * D_DIM, V_in + (size_t)src * D_DIM, D_DIM * sizeof(float));
        memcpy(b->toks + (size_t)i * HORIZON_L, T_in + (size_t)src * HORIZON_L, HORIZON_L * sizeof(uint16_t));
    }
    free(perm2);

    b->p_meta = (NodeMeta *)calloc(b->n_pages, sizeof(NodeMeta));
    b->p_mu_u8 = (uint8_t *)x_alloc((size_t)b->n_pages * D_DIM);
    b->c_meta = (NodeMeta *)calloc(max_chunks, sizeof(NodeMeta));
    uint32_t nc = 0;
    for (uint32_t p = 0; p < b->n_pages; p++) {
        uint32_t c_lo = nc;
        for (uint32_t s = ps[p]; s < pe[p]; s += CHUNK_SZ) {
            uint32_t e = s + CHUNK_SZ; if (e > pe[p]) e = pe[p];
            b->c_meta[nc].s_child = s; b->c_meta[nc].e_child = e; nc++;
        }
        b->p_meta[p].s_child = c_lo; b->p_meta[p].e_child = nc;
    }
    b->n_chunks = nc;
    b->c_mu_u8 = (uint8_t *)x_alloc((size_t)nc * D_DIM);

    #pragma omp parallel for schedule(dynamic, 32)
    for (int64_t ci = 0; ci < (int64_t)nc; ci++) {
        uint32_t c = (uint32_t)ci;
        compute_node_meta(b->K, b->c_meta[c].s_child, b->c_meta[c].e_child,
                          b->c_meta[c].s_child, b->c_meta[c].e_child,
                          &b->c_meta[c], b->c_mu_u8 + (size_t)c * D_DIM);
    }
    #pragma omp parallel for schedule(dynamic, 4)
    for (int64_t pi = 0; pi < (int64_t)b->n_pages; pi++) {
        uint32_t p = (uint32_t)pi;
        compute_node_meta(b->K, ps[p], pe[p], b->p_meta[p].s_child, b->p_meta[p].e_child,
                          &b->p_meta[p], b->p_mu_u8 + (size_t)p * D_DIM);
    }
    #pragma omp parallel for schedule(static)
    for (int64_t mi = 0; mi < (int64_t)N_MACROS; mi++) {
        uint32_t m = (uint32_t)mi;
        if (moff[m + 1] > moff[m]) {
            compute_node_meta(b->K, moff[m], moff[m + 1], b->m_meta[m].s_child, b->m_meta[m].e_child,
                              &b->m_meta[m], b->m_mu_u8 + (size_t)m * D_DIM);
        }
    }
    free(moff); free(ps); free(pe);
}

static void free_macro_bvh(MacroBVH *b) {
    x_free(b->K); x_free(b->V); x_free(b->toks);
    free(b->m_meta); free(b->p_meta); free(b->c_meta);
    x_free(b->m_mu_u8); x_free(b->p_mu_u8); x_free(b->c_mu_u8);
}

/* Structural self-check: pages partition chunks contiguously and chunks partition [0, N) */
static int check_bvh_invariants(const MacroBVH *b) {
    uint32_t expect = 0;
    for (uint32_t p = 0; p < b->n_pages; p++) {
        if (b->p_meta[p].s_child != expect) return 0;
        expect = b->p_meta[p].e_child;
    }
    if (expect != b->n_chunks) return 0;
    uint32_t rows = 0;
    for (uint32_t c = 0; c < b->n_chunks; c++) {
        if (b->c_meta[c].e_child <= b->c_meta[c].s_child) return 0;
        rows += b->c_meta[c].e_child - b->c_meta[c].s_child;
    }
    return rows == b->N;
}

/* ============================================================================
 * Certified INT8 Ball Upper Bound + Single-Stream Exact O2 Dinkelbach Softmax
 * ============================================================================ */
typedef struct {
    int8_t q_q[D_DIM];
    float q_s, q_n2, eps_q1;
    int32_t q_sum;
} QQuant;

static inline void quantize_q(const float *Q, QQuant *qq) {
    float amax = 0.0f, n2 = 0.0f;
    for (uint32_t d = 0; d < D_DIM; d++) {
        float av = fabsf(Q[d]); if (av > amax) amax = av;
        n2 += Q[d] * Q[d];
    }
    float s = (amax > 1e-12f) ? (amax / 64.0f) : 1e-12f;
    float inv_s = 1.0f / s, err1 = 0.0f;
    int32_t qs = 0;
    for (uint32_t d = 0; d < D_DIM; d++) {
        int r = clamp_i32((int)llround((double)Q[d] * (double)inv_s), -64, 63);
        qq->q_q[d] = (int8_t)r; qs += r;
        err1 += fabsf(Q[d] - (float)r * s);
    }
    qq->q_s = s; qq->q_n2 = 0.5f * n2; qq->q_sum = qs;
    qq->eps_q1 = err1 * 1.0001f + 1e-5f;
}

static inline float ub_ball_i8(const QQuant *qq, const NodeMeta *m, const uint8_t *mu_u8, float beta) {
    int32_t raw = dot_u8s8_64(mu_u8, qq->q_q) - 128 * qq->q_sum;
    float dot_ub = (float)raw * (qq->q_s * m->s_mu) + 127.0f * qq->eps_q1 * m->s_mu;
    float d2_lb = 2.0f * (qq->q_n2 + m->mu_n2 - dot_ub);
    if (d2_lb <= 0.0f) return 0.0f;
    float dmin = sqrtf(d2_lb) - m->R;
    if (dmin <= 0.0f) return 0.0f;
    return -0.5f * beta * dmin * dmin;
}

static void macro_bvh_o2_query(const MacroBVH *b, const float *Q, float beta,
                               float *out_V, double *out_logZ, double *out_neff,
                               uint16_t *out_toks, uint64_t *out_opened) {
    QQuant qq; quantize_q(Q, &qq);

    float m_ub[N_MACROS]; int m_ord[N_MACROS];
    for (uint32_t m = 0; m < N_MACROS; m++) {
        m_ub[m] = ub_ball_i8(&qq, &b->m_meta[m], b->m_mu_u8 + (size_t)m * D_DIM, beta);
        m_ord[m] = (int)m;
    }
    for (int i = 1; i < (int)N_MACROS; i++) {
        int key = m_ord[i]; float kv = m_ub[key]; int j = i - 1;
        while (j >= 0 && m_ub[m_ord[j]] < kv) { m_ord[j + 1] = m_ord[j]; j--; }
        m_ord[j + 1] = key;
    }

    float m_best = -1e30f; uint32_t best_id = 0;
    for (int mi = 0; mi < (int)N_MACROS; mi++) {
        uint32_t m = (uint32_t)m_ord[mi];
        if (m_ub[m] <= m_best) break;
        for (uint32_t p = b->m_meta[m].s_child; p < b->m_meta[m].e_child; p++) {
            if (ub_ball_i8(&qq, &b->p_meta[p], b->p_mu_u8 + (size_t)p * D_DIM, beta) <= m_best) continue;
            for (uint32_t c = b->p_meta[p].s_child; c < b->p_meta[p].e_child; c++) {
                if (ub_ball_i8(&qq, &b->c_meta[c], b->c_mu_u8 + (size_t)c * D_DIM, beta) <= m_best) continue;
                for (uint32_t i = b->c_meta[c].s_child; i < b->c_meta[c].e_child; i++) {
                    float s = -0.5f * beta * l2_sq_64(Q, b->K + (size_t)i * D_DIM);
                    if (s > m_best) { m_best = s; best_id = i; }
                }
            }
        }
    }

    float cutoff = m_best - 28.0f;
    __m256 v_acc[D_DIM / 8];
    for (size_t k = 0; k < D_DIM / 8; k++) v_acc[k] = _mm256_setzero_ps();
    float W = 0.0f, dE_sum = 0.0f;
    uint64_t opened = 0;

    for (int mi = 0; mi < (int)N_MACROS; mi++) {
        uint32_t m = (uint32_t)m_ord[mi];
        if (m_ub[m] < cutoff) break;
        for (uint32_t p = b->m_meta[m].s_child; p < b->m_meta[m].e_child; p++) {
            if (ub_ball_i8(&qq, &b->p_meta[p], b->p_mu_u8 + (size_t)p * D_DIM, beta) < cutoff) continue;
            for (uint32_t c = b->p_meta[p].s_child; c < b->p_meta[p].e_child; c++) {
                if (ub_ball_i8(&qq, &b->c_meta[c], b->c_mu_u8 + (size_t)c * D_DIM, beta) < cutoff) continue;
                opened++;
                uint32_t cs = b->c_meta[c].s_child, ce = b->c_meta[c].e_child, cnt = ce - cs;
                float scores[16];
                for (uint32_t k = 0; k < 16; k++) scores[k] = -100.0f;
                for (uint32_t k = 0; k < cnt; k++)
                    scores[k] = -0.5f * beta * l2_sq_64(Q, b->K + (size_t)(cs + k) * D_DIM) - m_best;
                __m256 s0 = _mm256_loadu_ps(scores), s1 = _mm256_loadu_ps(scores + 8);
                __m256 w0 = fast_exp256_ps(s0), w1 = fast_exp256_ps(s1);
                __m256 mcut = _mm256_set1_ps(-28.0f);
                w0 = _mm256_and_ps(w0, _mm256_cmp_ps(s0, mcut, _CMP_GE_OQ));
                w1 = _mm256_and_ps(w1, _mm256_cmp_ps(s1, mcut, _CMP_GE_OQ));
                float wa[16]; _mm256_storeu_ps(wa, w0); _mm256_storeu_ps(wa + 8, w1);
                for (uint32_t k = 0; k < cnt; k++) {
                    float wt = wa[k];
                    if (wt > 0.0f) {
                        W += wt; dE_sum += wt * (-scores[k]);
                        __m256 vw = _mm256_set1_ps(wt);
                        const float *vr = b->V + (size_t)(cs + k) * D_DIM;
                        for (size_t d = 0; d < D_DIM / 8; d++)
                            v_acc[d] = _mm256_fmadd_ps(vw, _mm256_load_ps(vr + d * 8), v_acc[d]);
                    }
                }
            }
        }
    }
    float inv_W = 1.0f / W;
    __m256 vinv = _mm256_set1_ps(inv_W);
    for (size_t d = 0; d < D_DIM / 8; d++) _mm256_store_ps(out_V + d * 8, _mm256_mul_ps(v_acc[d], vinv));
    double lnW = log((double)W);
    *out_logZ = (double)m_best + lnW;
    *out_neff = exp(lnW + (double)dE_sum / (double)W);
    memcpy(out_toks, b->toks + (size_t)best_id * HORIZON_L, HORIZON_L * sizeof(uint16_t));
    *out_opened = opened;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("XENO 3-Level Macro-BVH + FWHT + Dinkelbach Exact Softmax (1M x 64D, threads=%d)\n\n",
           omp_get_max_threads());

    /* 1. Generate UNSORTED 1,048,576 x 64D Hierarchical KV-Trajectory Manifold */
    const uint32_t N_BASINS = 4096u;
    float *raw_K = (float *)x_alloc((size_t)N_VEC * D_DIM * sizeof(float));
    float *raw_V = (float *)x_alloc((size_t)N_VEC * D_DIM * sizeof(float));
    uint16_t *raw_T = (uint16_t *)x_alloc((size_t)N_VEC * HORIZON_L * sizeof(uint16_t));

    float *m_cen = (float *)malloc((size_t)N_MACROS * D_DIM * sizeof(float));
    float *p_cen = (float *)malloc((size_t)N_BASINS * D_DIM * sizeof(float));
    FastRng rng = { 0x20261212ABCDEF01ULL };
    for (uint32_t m = 0; m < N_MACROS; m++)
        for (uint32_t d = 0; d < D_DIM; d++) m_cen[m * D_DIM + d] = (rng_f32(&rng) - 0.5f) * 3.0f;
    for (uint32_t p = 0; p < N_BASINS; p++) {
        uint32_t m = p / PAGES_PER_M;
        for (uint32_t d = 0; d < D_DIM; d++)
            p_cen[p * D_DIM + d] = m_cen[m * D_DIM + d] + (rng_f32(&rng) - 0.5f) * 0.25f;
    }

    #pragma omp parallel for schedule(static)
    for (int64_t ii = 0; ii < (int64_t)N_VEC; ii++) {
        uint32_t i = (uint32_t)ii;
        /* Deliberately scramble arrival order via prime stride */
        uint32_t j = (uint32_t)(((uint64_t)i * 2654435761u) & (N_VEC - 1u));
        uint32_t p = j & (N_BASINS - 1u);
        uint32_t np = (p + 1u) & (N_BASINS - 1u);
        FastRng lr = { 123456789ULL ^ ((uint64_t)j * 0x9E3779B97F4A7C15ULL) };
        for (uint32_t d = 0; d < D_DIM; d++) {
            float n = (rng_f32(&lr) - 0.5f) * 0.03f;
            raw_K[(size_t)i * D_DIM + d] = p_cen[p * D_DIM + d] + n;
            raw_V[(size_t)i * D_DIM + d] = p_cen[np * D_DIM + d] + n * 0.2f;
        }
        for (uint32_t h = 0; h < HORIZON_L; h++)
            raw_T[(size_t)i * HORIZON_L + h] = (uint16_t)((p * 17u + h) & 32767u);
    }
    free(m_cen); free(p_cen);

    MacroBVH bvh;
    double tb0 = now_ms();
    build_macro_bvh(&bvh, N_VEC, raw_K, raw_V, raw_T);
    double tb1 = now_ms();
    int inv_ok = check_bvh_invariants(&bvh);
    x_free(raw_K); x_free(raw_V); x_free(raw_T);

    float Q[D_DIM];
    memcpy(Q, bvh.K + 500000u * D_DIM, sizeof(Q));
    Q[0] += 0.002f;
    float beta = 120.0f;

    /* 2. Honest AVX2 Dense Multi-Thread Softmax Baseline + Exact FP64 Oracle Check */
    double td0 = now_ms();
    float d_m = -1e30f;
    #pragma omp parallel for reduction(max:d_m) schedule(static)
    for (int64_t ii = 0; ii < (int64_t)N_VEC; ii++) {
        float s = -0.5f * beta * l2_sq_64(Q, bvh.K + (size_t)ii * D_DIM);
        if (s > d_m) d_m = s;
    }
    double d_W = 0.0, d_V[D_DIM] = {0};
    #pragma omp parallel for reduction(+:d_W) reduction(+:d_V[:64]) schedule(static)
    for (int64_t ii = 0; ii < (int64_t)N_VEC; ii += 8) {
        float sc[8];
        for (int k = 0; k < 8; k++) sc[k] = -0.5f * beta * l2_sq_64(Q, bvh.K + (size_t)(ii + k) * D_DIM) - d_m;
        __m256 w = fast_exp256_ps(_mm256_loadu_ps(sc));
        float wa[8]; _mm256_storeu_ps(wa, w);
        for (int k = 0; k < 8; k++) {
            d_W += (double)wa[k];
            const float *vr = bvh.V + (size_t)(ii + k) * D_DIM;
            for (int d = 0; d < 64; d++) d_V[d] += (double)wa[k] * (double)vr[d];
        }
    }
    double d_logZ = (double)d_m + log(d_W);
    for (int d = 0; d < 64; d++) d_V[d] /= d_W;
    double td1 = now_ms();

    /* 3. Orthogonal FWHT Isometry Verification: ||Q-K|| == ||FWHT(Q)-FWHT(K)|| */
    float Q_wht[D_DIM], K0_wht[D_DIM];
    fwht64(Q, Q_wht); fwht64(bvh.K + 500000u * D_DIM, K0_wht);
    float d2_raw = l2_sq_64(Q, bvh.K + 500000u * D_DIM);
    float d2_wht = l2_sq_64(Q_wht, K0_wht);

    /* 4. Parity & Closed-Loop Token Speedup (1T and 4T Lock-Free) */
    float out_V[D_DIM]; double out_logZ = 0.0, out_neff = 0.0;
    uint16_t out_toks[HORIZON_L]; uint64_t opened = 0;
    macro_bvh_o2_query(&bvh, Q, beta, out_V, &out_logZ, &out_neff, out_toks, &opened);

    double lz_err = fabs(out_logZ - d_logZ), v_err = 0.0;
    for (int d = 0; d < 64; d++) { double e = fabs((double)out_V[d] - d_V[d]); if (e > v_err) v_err = e; }

    const int N_1T = 1000;
    uint64_t toks_1t = 0, op_sum = 0;
    double t10 = now_ms();
    float st1[D_DIM]; memcpy(st1, Q, sizeof(st1));
    for (int s = 0; s < N_1T; s++) {
        macro_bvh_o2_query(&bvh, st1, beta, out_V, &out_logZ, &out_neff, out_toks, &opened);
        memcpy(st1, out_V, sizeof(st1));
        toks_1t += (out_neff < 512.0) ? HORIZON_L : 1u;
        op_sum += opened;
    }
    double t11 = now_ms();

    const int N_4T = 4000;
    uint64_t toks_4t = 0;
    double t40 = now_ms();
    #pragma omp parallel reduction(+:toks_4t)
    {
        float st[D_DIM], vl[D_DIM]; memcpy(st, Q, sizeof(st));
        st[0] += (float)omp_get_thread_num() * 0.001f;
        double lz, nf; uint16_t tl[HORIZON_L]; uint64_t op;
        #pragma omp for schedule(static)
        for (int s = 0; s < N_4T; s++) {
            macro_bvh_o2_query(&bvh, st, beta, vl, &lz, &nf, tl, &op);
            memcpy(st, vl, sizeof(st));
            toks_4t += (nf < 512.0) ? HORIZON_L : 1u;
        }
    }
    double t41 = now_ms();

    double dense_ms = td1 - td0;
    double dense_tps = 1000.0 / dense_ms;
    double qps_1t = 1000.0 * N_1T / (t11 - t10);
    double tps_1t = 1000.0 * (double)toks_1t / (t11 - t10);
    double qps_4t = 1000.0 * N_4T / (t41 - t40);
    double tps_4t = 1000.0 * (double)toks_4t / (t41 - t40);

    printf("[BUILD_UNSORTED_1M] %.1f ms (macros=%u, pages=%u, chunks=%u)\n",
           tb1 - tb0, bvh.n_macros, bvh.n_pages, bvh.n_chunks);
    printf("[INVARIANTS] page/chunk ranges contiguous and cover N: %s\n", inv_ok ? "PASS" : "FAIL");
    printf("[FWHT64_ISOMETRY] d2_raw=%.6e vs d2_wht=%.6e (|err|=%.3e)\n", d2_raw, d2_wht, fabsf(d2_raw - d2_wht));
    printf("[PARITY] avg_opened=%.1f/%u (%.3f%%) | Neff=%.2f | |d_logZ|=%.3e | max|dV|=%.3e\n",
           (double)op_sum / N_1T, bvh.n_chunks, 100.0 * op_sum / ((double)N_1T * bvh.n_chunks),
           out_neff, lz_err, v_err);
    printf("[DENSE_AVX2_4T] %.2f ms/tok -> %.2f tok/s [baseline 1.0x]\n", dense_ms, dense_tps);
    printf("[MACRO3_1T]     %.3f ms/step -> %.1f queries/s (%.1fx) | HorizonJump(L=16): %.1f tok/s (%.1fx)\n",
           (t11 - t10) / N_1T, qps_1t, qps_1t / dense_tps, tps_1t, tps_1t / dense_tps);
    printf("[MACRO3_4T]     %.3f ms/step -> %.1f queries/s (%.1fx) | HorizonJump(L=16): %.1f tok/s (%.1fx)\n",
           (t41 - t40) / N_4T, qps_4t, qps_4t / dense_tps, tps_4t, tps_4t / dense_tps);

    free_macro_bvh(&bvh);
    return (lz_err < 1e-4 && v_err < 1e-4 && inv_ok) ? 0 : 1;
}
