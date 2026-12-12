/*
 * xeno_verify.c - Lossless BF16 Top7-3Bit codec + Shannon bound + Freivalds F_{2^61-1} audit
 *
 * Self-contained C99 (AVX2+FMA) with a built-in self-test:
 *   gcc -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -std=c99 xeno_verify.c -lm -o xeno_verify
 *   ./xeno_verify
 *
 * Layout: exponent plane -> 3-bit code per weight (top-7 exponents + escape) with
 * CSR exceptions, sign+mantissa kept raw. Decompression is bit-exact.
 */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if !defined(__AVX2__)
#error "xeno_verify.c requires AVX2: use -march=native (or -mavx2)"
#endif

#define MERSENNE_P ((1ULL << 61) - 1ULL)

static inline uint64_t mod_m61(__uint128_t x) {
    uint64_t r = (uint64_t)(x >> 61) + (uint64_t)(x & MERSENNE_P);
    if (r >= MERSENNE_P) r -= MERSENNE_P;
    if (r >= MERSENNE_P) r -= MERSENNE_P;
    return r;
}

/* <N> BF16 values -> top-7 exponent LUT, packed 3-bit codes, sign+mantissa plane,
 * CSR exceptions (index + original BF16). Returns the compressed byte count. */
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

void xeno_top7_3bit_decompress_avx2(const uint8_t *top7_exp, const uint8_t *in_3b,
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
                                   _mm_or_si128(_mm_slli_epi16(exps16, 7), _mm_and_si128(sm16, mask7F)));
        bf16 = _mm_andnot_si128(is_exc, bf16);
        _mm_storeu_si128((__m128i *)(out_W + g * 8u), bf16);
    }
    for (size_t e = 0; e < n_exc; ++e) out_W[exc_idx[e]] = exc_bf16[e];
}

/* Exact split-plane bound: (H(exponent) + 8 bits of sign+mantissa) / 16. */
double xeno_bf16_shannon_ratio(const uint16_t *W, size_t N) {
    uint64_t exp_hist[256] = {0};
    for (size_t i = 0; i < N; ++i) exp_hist[(W[i] >> 7) & 0xFFu]++;
    double h_exp = 0.0, dN = (double)N;
    for (int e = 0; e < 256; ++e) {
        if (exp_hist[e] > 0) {
            double p = (double)exp_hist[e] / dN;
            h_exp -= p * log2(p);
        }
    }
    return (h_exp + 8.0) / 16.0;
}

/* Freivalds: check r^T (W x) == (r^T W) x over F_{2^61-1}, one-bit forgery testable. */
int xeno_freivalds_bf16_check(const uint16_t *W, size_t M, size_t K,
                              const uint16_t *x, int flip_bit_test) {
    uint64_t pow2_mod[256];
    pow2_mod[0] = 1ULL;
    for (int e = 1; e < 256; ++e) pow2_mod[e] = mod_m61(pow2_mod[e - 1] * 2ULL);

    uint64_t *y_mod = (uint64_t *)calloc(M, sizeof(uint64_t));
    uint64_t *r = (uint64_t *)malloc(M * sizeof(uint64_t));
    if (!y_mod || !r) { free(y_mod); free(r); return -1; }

    uint32_t seed = 0x13579BDFu;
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
    if (flip_bit_test && M > 0) y_mod[0] = (y_mod[0] + 1ULL) % MERSENNE_P;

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

/* ============================ self-test ============================ */
static uint32_t g_rng = 2765u;
static float next_uniform(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return ((float)(g_rng >> 8) / 16777216.0f) - 0.5f;
}
static uint16_t gauss_bf16(void) {
    float s = 0.0f;
    for (int t = 0; t < 6; ++t) s += next_uniform();
    uint32_t u; float v = s * 0.028f;
    memcpy(&u, &v, sizeof(u));
    return (uint16_t)((u + (((u >> 16) & 1u) + 0x7FFFu)) >> 16);
}

static int self_test(void) {
    /* N is deliberately not a multiple of 8 to exercise the tail path */
    const size_t N = 1024u * 1024u + 5u;
    uint16_t *W = (uint16_t *)malloc(N * sizeof(uint16_t));
    for (size_t i = 0; i < N; ++i) W[i] = gauss_bf16();

    uint8_t top7[8];
    uint8_t *out_3b = (uint8_t *)calloc((N / 8u) * 3u + 16u, 1);
    uint8_t *out_sm = (uint8_t *)malloc(N);
    uint32_t *exc_idx = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint16_t *exc_bf = (uint16_t *)malloc(N * sizeof(uint16_t));
    uint16_t *W_rec = (uint16_t *)malloc(N * sizeof(uint16_t));
    size_t n_exc = 0;

    size_t comp = xeno_top7_3bit_compress(W, N, top7, out_3b, out_sm, exc_idx, exc_bf, &n_exc);
    xeno_top7_3bit_decompress_avx2(top7, out_3b, out_sm, exc_idx, exc_bf, n_exc, N, W_rec);

    int parity = (memcmp(W, W_rec, N * sizeof(uint16_t)) == 0);
    double sh = xeno_bf16_shannon_ratio(W, N);
    int fv_ok = xeno_freivalds_bf16_check(W, 64, 64, W, 0);
    int fv_bad = xeno_freivalds_bf16_check(W, 64, 64, W, 1);

    printf("[XENO-VERIFY] N=%zu | Parity=%s | Top7-3Bit=%.2f%% | Shannon=%.2f%% | exc=%zu | Freivalds=(%d,%d)\n",
           N, parity ? "TRUE" : "FALSE", 100.0 * (double)comp / ((double)N * 2.0),
           100.0 * sh, n_exc, fv_ok, fv_bad);

    int ok = parity && fv_ok == 1 && fv_bad == 0;
    printf("[VERDICT] %s\n", ok ? "PASS" : "FAIL");

    free(W); free(out_3b); free(out_sm); free(exc_idx); free(exc_bf); free(W_rec);
    return ok ? 0 : 1;
}

/* ============================ real weights ============================ */
static uint16_t f32_to_bf16_rne(float x) {
    uint32_t u; memcpy(&u, &x, sizeof(u));
    return (uint16_t)((u + (((u >> 16) & 1u) + 0x7FFFu)) >> 16);
}

/* Audit the codecs on a flat f32 tensor file (e.g. a Hugging Face safetensors slot). */
static int run_weights(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 2; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return 2; }
    long bytes = ftell(f);
    rewind(f);
    if (bytes <= 0 || bytes % 4 != 0) { fclose(f); return 2; }
    size_t N = (size_t)bytes / 4u;
    float *Wf = (float *)malloc(N * sizeof(float));
    uint16_t *W = (uint16_t *)malloc(N * sizeof(uint16_t));
    if (!Wf || !W || fread(Wf, sizeof(float), N, f) != N) { fclose(f); free(Wf); free(W); return 2; }
    fclose(f);
    for (size_t i = 0; i < N; ++i) W[i] = f32_to_bf16_rne(Wf[i]);
    free(Wf);

    uint8_t top7[8];
    uint8_t *out_3b = (uint8_t *)calloc((N / 8u) * 3u + 16u, 1);
    uint8_t *out_sm = (uint8_t *)malloc(N);
    uint32_t *exc_idx = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint16_t *exc_bf = (uint16_t *)malloc(N * sizeof(uint16_t));
    uint16_t *W_rec = (uint16_t *)malloc(N * sizeof(uint16_t));
    if (!out_3b || !out_sm || !exc_idx || !exc_bf || !W_rec) return 2;

    size_t n_exc = 0;
    clock_t t0 = clock();
    size_t comp = xeno_top7_3bit_compress(W, N, top7, out_3b, out_sm, exc_idx, exc_bf, &n_exc);
    clock_t t1 = clock();
    xeno_top7_3bit_decompress_avx2(top7, out_3b, out_sm, exc_idx, exc_bf, n_exc, N, W_rec);
    clock_t t2 = clock();

    int parity = (memcmp(W, W_rec, N * sizeof(uint16_t)) == 0);
    double sh = xeno_bf16_shannon_ratio(W, N);

    printf("[XENO-VERIFY --weights %s] N=%zu | Parity=%s | Top7-3Bit=%.2f%% | Shannon-Bound=%.2f%% | exc=%zu (%.2f%%)\n",
           path, N, parity ? "TRUE" : "FALSE", 100.0 * (double)comp / ((double)N * 2.0), 100.0 * sh,
           n_exc, 100.0 * (double)n_exc / (double)N);
    printf("[CODEC] enc=%.2f GB/s | dec=%.2f GB/s (single thread, CPU time)\n",
           (double)N * 2.0 / 1e9 / ((double)(t1 - t0) / CLOCKS_PER_SEC),
           (double)N * 2.0 / 1e9 / ((double)(t2 - t1) / CLOCKS_PER_SEC));
    printf("[VERDICT] %s\n", parity ? "PASS" : "FAIL");

    free(W); free(out_3b); free(out_sm); free(exc_idx); free(exc_bf); free(W_rec);
    return parity ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--weights") == 0) return run_weights(argv[2]);
    return self_test();
}
