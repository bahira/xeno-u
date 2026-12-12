/*
 * xeno_gemv_bench.c - GEMV microbenchmark for the Top7-3Bit BF16 codec.
 *
 * Measures, on the same matrix and the same query vector:
 *   - codec decode throughput, 1 thread vs OpenMP threads
 *   - dense BF16 GEMV (raw weight read)
 *   - fused decode+dot GEMV (weights read compressed, decoded in registers)
 * and checks that both GEMVs agree.
 *
 * Build: gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 xeno_gemv_bench.c -lm -o xeno_gemv_bench
 * Run:   ./xeno_gemv_bench [--weights file.f32 M K]
 */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if !defined(__AVX2__)
#error "xeno_gemv_bench.c requires AVX2: use -march=native (or -mavx2)"
#endif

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

static uint16_t f32_to_bf16_rne(float x) {
    uint32_t u; memcpy(&u, &x, sizeof(u));
    return (uint16_t)((u + (((u >> 16) & 1u) + 0x7FFFu)) >> 16);
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f; memcpy(&f, &u, sizeof(f));
    return f;
}

/* --- codec (same format as xeno_verify.c) --- */
size_t xeno_top7_3bit_compress(const uint16_t *W, size_t N,
                               uint8_t *out_top7_exp, uint8_t *out_3b,
                               uint8_t *out_sm, uint32_t *out_exc_idx,
                               uint16_t *out_exc_bf16, size_t *out_n_exc) {
    uint64_t hist[256] = {0};
    for (size_t i = 0; i < N; ++i) hist[(W[i] >> 7) & 0xFFu]++;
    int used[256] = {0}, e2c[256];
    for (int e = 0; e < 256; ++e) e2c[e] = 7;
    for (int k = 0; k < 7; ++k) {
        int be = 0; uint64_t bc = 0;
        for (int e = 0; e < 256; ++e)
            if (!used[e] && hist[e] >= bc) { bc = hist[e]; be = e; }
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

typedef struct {
    __m128i lut, shuf_win, mul_sh, mask7, maskFF, mask80, mask7F;
} dec_ctx_t;

static dec_ctx_t dec_ctx_init(const uint8_t top7_exp[8]) {
    dec_ctx_t c;
    c.lut = _mm_loadl_epi64((const __m128i *)top7_exp);
    c.shuf_win = _mm_setr_epi8(0,1, 0,1, 0,1, 1,2, 1,2, 1,2, 2,3, 2,3);
    c.mul_sh = _mm_setr_epi16(128, 16, 2, 64, 8, 1, 32, 4);
    c.mask7 = _mm_set1_epi16(7);
    c.maskFF = _mm_set1_epi16(0x00FF);
    c.mask80 = _mm_set1_epi16(0x80);
    c.mask7F = _mm_set1_epi16(0x7F);
    return c;
}

/* Decode one group of 8 BF16 values (exceptions come out as zero). */
static inline __m128i decode_group8(const dec_ctx_t *c, const uint8_t *in_3b,
                                    const uint8_t *in_sm, size_t g, size_t n8) {
    uint32_t raw4 = 0;
    if (g + 1u < n8) memcpy(&raw4, in_3b + g * 3u, 4);
    else memcpy(&raw4, in_3b + g * 3u, 3);
    __m128i bytes = _mm_cvtsi32_si128((int)raw4);
    __m128i win16 = _mm_shuffle_epi8(bytes, c->shuf_win);
    __m128i codes16 = _mm_and_si128(_mm_srli_epi16(_mm_mullo_epi16(win16, c->mul_sh), 7), c->mask7);
    __m128i is_exc = _mm_cmpeq_epi16(codes16, c->mask7);
    __m128i exps16 = _mm_and_si128(_mm_shuffle_epi8(c->lut, codes16), c->maskFF);
    __m128i sm16 = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(in_sm + g * 8u)));
    __m128i bf16 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(sm16, c->mask80), 8),
                                _mm_or_si128(_mm_slli_epi16(exps16, 7), _mm_and_si128(sm16, c->mask7F)));
    return _mm_andnot_si128(is_exc, bf16);
}

static void decode_serial(const dec_ctx_t *c, const uint8_t *in_3b, const uint8_t *in_sm,
                          const uint32_t *exc_idx, const uint16_t *exc_bf16, size_t n_exc,
                          size_t N, uint16_t *out_W) {
    size_t n8 = N / 8u;
    for (size_t g = 0; g < n8; ++g)
        _mm_storeu_si128((__m128i *)(out_W + g * 8u), decode_group8(c, in_3b, in_sm, g, n8));
    for (size_t e = 0; e < n_exc; ++e) out_W[exc_idx[e]] = exc_bf16[e];
}

/* Same decode, groups spread over the OpenMP team (exceptions patched serially). */
static void decode_parallel(const dec_ctx_t *c, const uint8_t *in_3b, const uint8_t *in_sm,
                            const uint32_t *exc_idx, const uint16_t *exc_bf16, size_t n_exc,
                            size_t N, uint16_t *out_W) {
    size_t n8 = N / 8u;
    #pragma omp parallel for schedule(static)
    for (int64_t g = 0; g < (int64_t)n8; ++g)
        _mm_storeu_si128((__m128i *)(out_W + (size_t)g * 8u),
                         decode_group8(c, in_3b, in_sm, (size_t)g, n8));
    for (size_t e = 0; e < n_exc; ++e) out_W[exc_idx[e]] = exc_bf16[e];
}

static inline __m256 bf16x8_to_f32(__m128i bf) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bf), 16));
}

static inline float hsum256_ps(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

/* y[row] = dot(W[row], x), W read raw as BF16. */
static void gemv_dense(const uint16_t *W, const float *x, uint32_t M, uint32_t K, float *y) {
    #pragma omp parallel for schedule(static)
    for (int64_t row = 0; row < (int64_t)M; ++row) {
        const uint16_t *w = W + (size_t)row * K;
        __m256 acc = _mm256_setzero_ps();
        for (uint32_t d = 0; d < K; d += 8) {
            __m128i bf = _mm_loadu_si128((const __m128i *)(w + d));
            acc = _mm256_fmadd_ps(bf16x8_to_f32(bf), _mm256_loadu_ps(x + d), acc);
        }
        y[row] = hsum256_ps(acc);
    }
}

/* y[row] = dot(W[row], x), weights decoded from the compressed stream in registers. */
static void gemv_fused(const dec_ctx_t *c, const uint8_t *in_3b, const uint8_t *in_sm,
                       const uint32_t *exc_idx, const uint16_t *exc_bf16,
                       const size_t *exc_row_start, const float *x,
                       uint32_t M, uint32_t K, float *y) {
    size_t n8 = (size_t)M * (K / 8u);
    uint32_t gpr = K / 8u;
    #pragma omp parallel for schedule(static)
    for (int64_t row = 0; row < (int64_t)M; ++row) {
        const uint8_t *p3 = in_3b + (size_t)row * gpr * 3u;
        const uint8_t *ps = in_sm + (size_t)row * K;
        __m256 acc = _mm256_setzero_ps();
        for (uint32_t gg = 0; gg < gpr; ++gg) {
            __m128i bf = decode_group8(c, p3, ps, (size_t)gg, gpr);
            acc = _mm256_fmadd_ps(bf16x8_to_f32(bf), _mm256_loadu_ps(x + gg * 8u), acc);
        }
        float s = hsum256_ps(acc);
        for (size_t e = exc_row_start[row]; e < exc_row_start[row + 1]; ++e)
            s += bf16_to_f32(exc_bf16[e]) * x[(uint32_t)exc_idx[e] - (uint32_t)row * K];
        y[row] = s;
    }
    (void)n8;
}

static int load_f32(const char *path, float **out, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return 0; }
    long bytes = ftell(f);
    rewind(f);
    if (bytes <= 0 || bytes % 4 != 0) { fclose(f); return 0; }
    *n = (size_t)bytes / 4u;
    *out = (float *)malloc(*n * sizeof(float));
    if (!*out || fread(*out, sizeof(float), *n, f) != *n) { fclose(f); free(*out); return 0; }
    fclose(f);
    return 1;
}

int main(int argc, char **argv) {
    uint32_t M = 4096, K = 896;
    float *Wf = NULL;
    size_t Nf = 0;
    if (argc == 5 && strcmp(argv[1], "--weights") == 0) {
        if (!load_f32(argv[2], &Wf, &Nf)) { fprintf(stderr, "cannot read %s\n", argv[2]); return 2; }
        M = (uint32_t)strtoul(argv[3], NULL, 10);
        K = (uint32_t)strtoul(argv[4], NULL, 10);
        if ((size_t)M * K != Nf) { fprintf(stderr, "M*K != file size\n"); return 2; }
    } else if (argc != 1) {
        fprintf(stderr, "usage: %s [--weights file.f32 M K]\n", argv[0]);
        return 2;
    }
    if (K % 8u != 0) { fprintf(stderr, "K must be a multiple of 8\n"); return 2; }
    const size_t N = (size_t)M * K;

    uint16_t *W = (uint16_t *)malloc(N * sizeof(uint16_t));
    if (!W) return 2;
    if (Wf) {
        for (size_t i = 0; i < N; ++i) W[i] = f32_to_bf16_rne(Wf[i]);
        free(Wf);
    } else {
        uint32_t s = 2026u;
        for (size_t i = 0; i < N; ++i) {
            float g = 0.0f;
            for (int t = 0; t < 6; ++t) {
                s = s * 1664525u + 1013904223u;
                g += ((float)(s >> 8) / 16777216.0f) - 0.5f;
            }
            W[i] = f32_to_bf16_rne(g * 0.028f);
        }
    }
    float *x = (float *)malloc(K * sizeof(float));
    float *y_dense = (float *)malloc(M * sizeof(float));
    float *y_fused = (float *)malloc(M * sizeof(float));
    uint8_t top7[8];
    uint8_t *out_3b = (uint8_t *)calloc((N / 8u) * 3u + 16u, 1);
    uint8_t *out_sm = (uint8_t *)malloc(N);
    uint32_t *exc_idx = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint16_t *exc_bf = (uint16_t *)malloc(N * sizeof(uint16_t));
    uint16_t *W_rec = (uint16_t *)malloc(N * sizeof(uint16_t));
    size_t *exc_row_start = (size_t *)calloc((size_t)M + 1u, sizeof(size_t));
    if (!x || !y_dense || !y_fused || !out_3b || !out_sm || !exc_idx || !exc_bf || !W_rec || !exc_row_start) return 2;

    uint32_t s2 = 7u;
    for (uint32_t d = 0; d < K; ++d) {
        s2 = s2 * 1664525u + 1013904223u;
        x[d] = ((float)(s2 >> 8) / 16777216.0f - 0.5f);
    }

    size_t n_exc = 0;
    size_t comp = xeno_top7_3bit_compress(W, N, top7, out_3b, out_sm, exc_idx, exc_bf, &n_exc);
    dec_ctx_t ctx = dec_ctx_init(top7);

    /* per-row exception ranges (exception indices are emitted in increasing order) */
    {
        size_t e = 0;
        for (uint32_t row = 0; row < M; ++row) {
            exc_row_start[row] = e;
            while (e < n_exc && exc_idx[e] < (size_t)(row + 1u) * K) e++;
        }
        exc_row_start[M] = n_exc;
    }

    /* decode throughput */
    decode_serial(&ctx, out_3b, out_sm, exc_idx, exc_bf, n_exc, N, W_rec);
    int parity = (memcmp(W, W_rec, N * sizeof(uint16_t)) == 0);
    double best1 = 1e30, bestT = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        omp_set_num_threads(1);
        double t0 = now_sec();
        decode_serial(&ctx, out_3b, out_sm, exc_idx, exc_bf, n_exc, N, W_rec);
        double t1 = now_sec();
        if (t1 - t0 < best1) best1 = t1 - t0;
        omp_set_num_threads(omp_get_num_procs());
        double t2 = now_sec();
        decode_parallel(&ctx, out_3b, out_sm, exc_idx, exc_bf, n_exc, N, W_rec);
        double t3 = now_sec();
        if (t3 - t2 < bestT) bestT = t3 - t2;
    }

    /* GEMV benchmarks, best of 3 */
    double bd1 = 1e30, bdT = 1e30, bf1 = 1e30, bfT = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        omp_set_num_threads(1);
        double t0 = now_sec(); gemv_dense(W, x, M, K, y_dense); double t1 = now_sec();
        if (t1 - t0 < bd1) bd1 = t1 - t0;
        t0 = now_sec(); gemv_fused(&ctx, out_3b, out_sm, exc_idx, exc_bf, exc_row_start, x, M, K, y_fused); t1 = now_sec();
        if (t1 - t0 < bf1) bf1 = t1 - t0;
        omp_set_num_threads(omp_get_num_procs());
        t0 = now_sec(); gemv_dense(W, x, M, K, y_dense); t1 = now_sec();
        if (t1 - t0 < bdT) bdT = t1 - t0;
        t0 = now_sec(); gemv_fused(&ctx, out_3b, out_sm, exc_idx, exc_bf, exc_row_start, x, M, K, y_fused); t1 = now_sec();
        if (t1 - t0 < bfT) bfT = t1 - t0;
    }

    double max_diff = 0.0, max_ref = 0.0;
    for (uint32_t r = 0; r < M; ++r) {
        double d = fabs((double)y_fused[r] - (double)y_dense[r]);
        if (d > max_diff) max_diff = d;
        if (fabs((double)y_dense[r]) > max_ref) max_ref = fabs((double)y_dense[r]);
    }

    int nthreads = omp_get_num_procs();
    printf("[CODEC] M=%u K=%u N=%zu | compressed=%.2f%% of BF16 | exc=%.2f%% | parity=%s\n",
           M, K, N, 100.0 * (double)comp / ((double)N * 2.0), 100.0 * (double)n_exc / (double)N, parity ? "TRUE" : "FALSE");
    printf("[DECODE] 1T: %.2f GB/s | %dT: %.2f GB/s\n", (double)N * 2.0 / 1e9 / best1, nthreads, (double)N * 2.0 / 1e9 / bestT);
    printf("[GEMV dense BF16] 1T: %.2f ms | %dT: %.2f ms\n", 1e3 * bd1, nthreads, 1e3 * bdT);
    printf("[GEMV fused Top7] 1T: %.2f ms | %dT: %.2f ms\n", 1e3 * bf1, nthreads, 1e3 * bfT);
    printf("[CHECK] max|fused-dense| = %.3e (max|dense| = %.3e, rel = %.2e)\n",
           max_diff, max_ref, max_diff / (max_ref > 0 ? max_ref : 1.0));
    printf("[VERDICT] fused/dense time ratio 1T: %.2fx | %dT: %.2fx (>1 = fused slower)\n",
           bf1 / bd1, nthreads, bfT / bdT);

    free(W); free(x); free(y_dense); free(y_fused); free(out_3b); free(out_sm);
    free(exc_idx); free(exc_bf); free(W_rec); free(exc_row_start);
    return (parity && max_diff < 1e-3) ? 0 : 1;
}
