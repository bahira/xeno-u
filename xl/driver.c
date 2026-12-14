// Parity + speed: XL-generated Top7-3Bit decode vs the hand-written AVX2 reference.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

size_t xeno_top7_3bit_compress(const uint16_t *W, size_t N, uint8_t *out_top7_exp,
                               uint8_t *out_3b, uint8_t *out_sm, uint32_t *out_exc_idx,
                               uint16_t *out_exc_bf16, size_t *out_n_exc);
void xeno_top7_3bit_decompress_avx2(const uint8_t *top7_exp, const uint8_t *in_3b,
                                   const uint8_t *in_sm, const uint32_t *exc_idx,
                                   const uint16_t *exc_bf16, size_t n_exc,
                                   size_t N, uint16_t *out_W);
void xl_top7_decode(uint16_t *out, uint8_t *top7, uint8_t *in3b, uint8_t *sm);
void xl_top7_apply_exc(uint16_t *out, uint32_t *exc_idx, uint16_t *exc_bf, size_t n_exc);

#define NG 262144
#define N ((size_t)NG * 8)

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(void) {
    uint16_t *W = malloc(N * 2);
    uint8_t top7[8], *in3b = malloc(N / 8 * 3 + 32), *sm = malloc(N);
    uint32_t *exc_idx = malloc(N * 4);
    uint16_t *exc_bf = malloc(N * 2);
    size_t n_exc = 0;
    uint32_t rng = 12345u;
    for (size_t i = 0; i < N; i++) {                    // realistic: normal weights, bf16 truncation
        rng = rng * 1664525u + 1013904223u; float u1 = ((rng >> 8) + 0.5f) / 16777216.0f;
        rng = rng * 1664525u + 1013904223u; float u2 = ((rng >> 8) + 0.5f) / 16777216.0f;
        float g = sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2) * 0.02f;
        uint32_t b; memcpy(&b, &g, 4); W[i] = (uint16_t)(b >> 16);
    }
    size_t comp = xeno_top7_3bit_compress(W, N, top7, in3b, sm, exc_idx, exc_bf, &n_exc);
    printf("N=%zu weights | compressed %zu bytes (%.2f%%) | exceptions %zu (%.2f%%)\n",
           N, comp, 100.0 * comp / (N * 2), n_exc, 100.0 * n_exc / N);
    printf("top7 LUT: "); for (int k = 0; k < 7; k++) printf("%d ", top7[k]); printf("\n");

    uint16_t *ref = malloc(N * 2), *xl = malloc(N * 2);
    xeno_top7_3bit_decompress_avx2(top7, in3b, sm, exc_idx, exc_bf, n_exc, N, ref);
    memset(xl, 0, N * 2);
    xl_top7_decode(xl, top7, in3b, sm);
    xl_top7_apply_exc(xl, exc_idx, exc_bf, n_exc);
    int exact = memcmp(ref, xl, N * 2) == 0;
    printf("parity XL vs AVX2: %s\n", exact ? "bit-exact" : "MISMATCH");

    double t_avx = 0, t_xl = 0;
    for (int r = 0; r < 7; r++) {
        double t0 = now_s(); xeno_top7_3bit_decompress_avx2(top7, in3b, sm, exc_idx, exc_bf, n_exc, N, ref); t_avx += now_s() - t0;
        t0 = now_s(); xl_top7_decode(xl, top7, in3b, sm); xl_top7_apply_exc(xl, exc_idx, exc_bf, n_exc); t_xl += now_s() - t0;
    }
    t_avx /= 7; t_xl /= 7;
    printf("AVX2 hand-written : %8.3f ms | %6.2f GB/s out\n", t_avx * 1e3, (N * 2) / t_avx / 1e9);
    printf("XL-generated      : %8.3f ms | %6.2f GB/s out | %.2fx vs AVX2\n", t_xl * 1e3, (N * 2) / t_xl / 1e9, t_avx / t_xl);
    printf("RESULT parity_exact = %d\n", exact);
    printf("RESULT avx2_ms = %.3f\n", t_avx * 1e3);
    printf("RESULT xl_ms = %.3f\n", t_xl * 1e3);
    printf("RESULT xl_vs_avx2 = %.2f\n", t_avx / t_xl);
    printf("RESULT exc_pct = %.2f\n", 100.0 * n_exc / N);
    return exact ? 0 : 2;
}
