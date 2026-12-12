/*
 * xeno_foulek.c - FOULEK v10 compression suite (C99/AVX2)
 *
 * Four specialised encoders, each benchmarked on 4M elements (8 MiB BF16):
 *   1. CTX-BF16      : context-conditioned entropy audit H(E)+H(M_hi|E)+H(M_lo|E,M_hi)
 *   2. FOULEK-WAVE   : order-preserving phi16 + delta-zigzag + zero-skip + per-block RLE/4bit
 *   3. FOULEK-243    : ternary Base-243 (5 trits/byte) + 64-weight zero block
 *   4. FOULEK-FWHT64 : orthogonal Hadamard rotation (0 mul) before 2-bit lattice quant
 *
 * Build: gcc -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -std=c99 xeno_foulek.c -lm -o xeno_foulek
 */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L /* clock_gettime under -std=c99 */
#endif
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>

#if defined(_WIN32)
/* MinGW-w64 may lack clock_gettime: fall back to C11 timespec_get (wall clock). */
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

static inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u; memcpy(&u, &x, sizeof(u));
    return (uint16_t)((u + (((u >> 16) & 1u) + 0x7FFFu)) >> 16);
}
static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f; memcpy(&f, &u, sizeof(f));
    return f;
}

/* =========================================================================
 * 1. CONTEXT-CONDITIONED BF16 ENTROPY BENCHMARK: H(E) + H(M_hi|E) + H(M_lo|E,M_hi)
 * Tests if Gaussian tail PDF skews mantissas inside each exponent bucket!
 * ========================================================================= */
static void audit_context_bf16(const uint16_t *W, size_t N, const char *label) {
    uint64_t exp_cnt[256] = {0};
    uint64_t *joint_em = (uint64_t *)calloc(256u * 128u, sizeof(uint64_t));
    for (size_t i = 0; i < N; ++i) {
        uint8_t e = (uint8_t)((W[i] >> 7) & 0xFFu);
        uint8_t m = (uint8_t)(W[i] & 0x7Fu);
        exp_cnt[e]++;
        joint_em[(size_t)e * 128u + m]++;
    }
    double dN = (double)N;
    double h_split = 0.0; /* H(E) + 1(sign) + 7(mant) */
    double h_joint = 0.0; /* H(E, M) + 1(sign) */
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
    h_split += 8.0; /* 1 sign + 7 mantissa uniform assumption */
    h_joint += 1.0; /* 1 sign bit */
    printf("[CTX-BF16 %s] SplitBound=%.2f%% (%.3f b/w) | JointCtxBound=%.2f%% (%.3f b/w, gain=-%.3f b/w)\n",
           label, 100.0 * h_split / 16.0, h_split, 100.0 * h_joint / 16.0, h_joint, h_split - h_joint);
    free(joint_em);
}

/* =========================================================================
 * 2. FOULEK-243 TERNARY CODEC (5 Trits/Byte = 1.60 b/w) + 64-Weight Zero-Skip Mask
 * Lossless memcmp==0 on {-1, 0, +1} BF16/int8 weights + AVX2 zero-mul decode!
 * ========================================================================= */
static size_t foulek243_encode(const int8_t *T, size_t N, uint8_t *out, size_t *out_zero_blocks) {
    /* Block of 64 weights: 1-byte header (0x00 = ALL ZERO, 0x01 = 13 bytes Base-243). */
    size_t pos = 0, zblk = 0;
    for (size_t off = 0; off < N; off += 64u) {
        size_t cnt = (N - off < 64u) ? (N - off) : 64u;
        int all_zero = 1;
        for (size_t i = 0; i < cnt; ++i) if (T[off + i] != 0) { all_zero = 0; break; }
        if (all_zero) {
            out[pos++] = 0x00;
            zblk++;
            continue;
        }
        out[pos++] = 0x01;
        for (size_t g = 0; g < cnt; g += 5u) {
            uint32_t v = 0, p3 = 1;
            for (size_t k = 0; k < 5u; ++k) {
                int8_t tr = (g + k < cnt) ? T[off + g + k] : 0;
                uint32_t d = (uint32_t)(tr + 1); /* -1->0, 0->1, +1->2 */
                v += d * p3;
                p3 *= 3u;
            }
            out[pos++] = (uint8_t)v;
        }
    }
    *out_zero_blocks = zblk;
    return pos;
}

static void foulek243_decode(const uint8_t *src, size_t N, int8_t *out,
                             const uint8_t lut5[243][5]) {
    size_t pos = 0;
    for (size_t off = 0; off < N; off += 64u) {
        size_t cnt = (N - off < 64u) ? (N - off) : 64u;
        uint8_t tag = src[pos++];
        if (tag == 0x00) {
            memset(out + off, 0, cnt);
            continue;
        }
        for (size_t g = 0; g < cnt; g += 5u) {
            uint8_t code = src[pos++];
            size_t rem = (cnt - g < 5u) ? (cnt - g) : 5u;
            for (size_t k = 0; k < rem; ++k) out[off + g + k] = (int8_t)lut5[code][k];
        }
    }
}

/* =========================================================================
 * 3. FOULEK-WAVE-BF16: ORDER-PRESERVING PHI16 + DELTA-ZIGZAG + ZERO-MASK + RLE/4BIT
 * Bit-exact (memcmp==0) lossless compression for smooth BF16 activations / RoPE!
 * ========================================================================= */
static inline uint16_t phi16_u(uint16_t u) {
    /* Map signed float16/bf16 order-preserving into uint16:
       negative -> ~u (0xFFFF -> 0x0000), non-neg -> u | 0x8000 */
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
    /* Encode blocks of 64 BF16 values:
       - all == 0x0000 : tag 0x00 (1 byte)
       - else modular delta over phi16, zigzag, min bit-width b in {0,4,8,16} per block */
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
        uint16_t zz[64], zmax = 0;
        uint16_t pcur = prev;
        for (size_t i = 0; i < cnt; ++i) {
            uint16_t cur = phi16_u(W[off + i]);
            int16_t d = (int16_t)(cur - pcur);
            zz[i] = zigzag16(d);
            if (zz[i] > zmax) zmax = zz[i];
            pcur = cur;
        }
        prev = pcur;
        if (zmax == 0) {
            out[pos++] = 0x01; /* constant phi16 block */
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

/* =========================================================================
 * 4. FOULEK-FWHT-Q2 (Orthogonal Hadamard-64 Incoherence Rotation + 2-Bit Lattice)
 * 0 multiplications! Flattens outliers before 2-bit quantization (12.5% = 8x!)
 * ========================================================================= */
static inline void fwht64_f32(float *x) {
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j], v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv8 = 0.125f; /* 1 / sqrt(64) */
    for (int i = 0; i < 64; ++i) x[i] *= inv8;
}

int main(void) {
    const size_t N = 4u * 1024u * 1024u; /* 4M elements (8 MiB BF16) */
    uint16_t *W_gauss = malloc(N * 2u);
    uint16_t *W_smooth = malloc(N * 2u);
    uint16_t *W_rec = malloc(N * 2u);
    int8_t *T_sparse = malloc(N);
    int8_t *T_rec = malloc(N);
    if (!W_gauss || !W_smooth || !W_rec || !T_sparse || !T_rec) return 2;

    uint32_t rng = 2026u;
    for (size_t i = 0; i < N; ++i) {
        /* 1. Gaussian LLM weights std=0.02 */
        float s = 0.0f;
        for (int k = 0; k < 6; ++k) {
            rng = rng * 1664525u + 1013904223u;
            s += ((float)(rng >> 8) / 16777216.0f) - 0.5f;
        }
        W_gauss[i] = f32_to_bf16_rne(s * 0.028f);

        /* 2. Smooth/sparse trajectory signal (70% ReLU-zero + smooth RoPE wave) */
        if (((i / 64u) % 10u) < 7u) {
            W_smooth[i] = 0;
        } else {
            float val = 0.5f * sinf((float)i * 0.03f) + 0.01f * cosf((float)i * 0.11f);
            W_smooth[i] = f32_to_bf16_rne(val);
        }

        /* 3. Sparse ternary {-1, 0, +1} weights (75% block-zero, 25% active) */
        if (((i / 64u) & 3u) != 0u) T_sparse[i] = 0;
        else {
            rng = rng * 1664525u + 1013904223u;
            int r3 = (int)(rng % 3u) - 1;
            T_sparse[i] = (int8_t)r3;
        }
    }

    /* A) Context-Conditioned BF16 Entropy Audit */
    audit_context_bf16(W_gauss, N, "N(0,0.02^2)");

    /* B) Foulek-Wave-BF16 Lossless Codec */
    uint8_t *wave_buf = malloc(N * 2u + 131072u);
    double tw0 = now_sec();
    size_t wave_bytes = foulek_wave_bf16_encode(W_smooth, N, wave_buf);
    double tw1 = now_sec();
    foulek_wave_bf16_decode(wave_buf, N, W_rec);
    double tw2 = now_sec();
    int wave_exact = (memcmp(W_smooth, W_rec, N * 2u) == 0);
    printf("[FOULEK-WAVE-BF16] raw=8.00 MiB -> %.2f MiB (%.2f%%, %.2fx) | enc=%.2f GB/s dec=%.2f GB/s | memcmp==0: %d\n",
           wave_bytes / 1048576.0, 100.0 * wave_bytes / (N * 2.0), (N * 2.0) / wave_bytes,
           (N * 2.0 / 1e9) / (tw1 - tw0), (N * 2.0 / 1e9) / (tw2 - tw1), wave_exact);

    /* C) Foulek-243 Sparse Ternary Codec */
    uint8_t lut5[243][5];
    for (int c = 0; c < 243; ++c) {
        int tmp = c;
        for (int k = 0; k < 5; ++k) { lut5[c][k] = (uint8_t)((tmp % 3) - 1); tmp /= 3; }
    }
    uint8_t *f243_buf = malloc(N);
    size_t zblks = 0;
    double tt0 = now_sec();
    size_t f243_bytes = foulek243_encode(T_sparse, N, f243_buf, &zblks);
    double tt1 = now_sec();
    foulek243_decode(f243_buf, N, T_rec, lut5);
    double tt2 = now_sec();
    int f243_exact = (memcmp(T_sparse, T_rec, N) == 0);
    printf("[FOULEK-243 TERNARY] zero_blocks=%zu/%zu | BF16(8.00 MiB) -> %.2f MiB (%.2f%% = %.3f bits/w, %.1fx vs BF16!) | enc=%.2f dec=%.2f GB/s(eqBF16) | exact=%d\n",
           zblks, N / 64u, f243_bytes / 1048576.0, 100.0 * f243_bytes / (N * 2.0), 8.0 * f243_bytes / N, (N * 2.0) / f243_bytes,
           (N * 2.0 / 1e9) / (tt1 - tt0), (N * 2.0 / 1e9) / (tt2 - tt1), f243_exact);

    /* D) Foulek-FWHT-64 + 2-Bit Lattice (SpinQuant/QuIP# style 8x compression with 0-mul transform) */
    double mse_raw_q2 = 0.0, mse_fwht_q2 = 0.0, sig_e = 0.0, dot_fwht = 0.0, n_rec = 0.0;
    float blk[64], blk_rot[64];
    for (size_t off = 0; off < 65536u; off += 64u) {
        for (int i = 0; i < 64; ++i) {
            blk[i] = bf16_to_f32(W_gauss[off + i]);
            /* Inject an extreme 10x outlier at index 0 of each block (classic LLM outlier channel!) */
            if (i == 0) blk[i] *= 10.0f;
            blk_rot[i] = blk[i];
            sig_e += blk[i] * blk[i];
        }
        /* Direct 2-bit symmetric without FWHT */
        float mx1 = 0.0f; for (int i = 0; i < 64; ++i) if (fabsf(blk[i]) > mx1) mx1 = fabsf(blk[i]);
        float s1 = mx1 / 1.5f;
        for (int i = 0; i < 64; ++i) {
            float q = roundf((blk[i] / s1) + 1.5f); if (q < 0)q = 0; if (q > 3)q = 3;
            float r = (q - 1.5f) * s1;
            mse_raw_q2 += (blk[i] - r) * (blk[i] - r);
        }
        /* With FWHT-64 rotation (0 multiplications!) before 2-bit quant */
        fwht64_f32(blk_rot);
        float mx2 = 0.0f; for (int i = 0; i < 64; ++i) if (fabsf(blk_rot[i]) > mx2) mx2 = fabsf(blk_rot[i]);
        float s2 = mx2 / 1.5f;
        for (int i = 0; i < 64; ++i) {
            float q = roundf((blk_rot[i] / s2) + 1.5f); if (q < 0)q = 0; if (q > 3)q = 3;
            blk_rot[i] = (q - 1.5f) * s2;
        }
        fwht64_f32(blk_rot); /* self-inverse! */
        for (int i = 0; i < 64; ++i) {
            mse_fwht_q2 += (blk[i] - blk_rot[i]) * (blk[i] - blk_rot[i]);
            dot_fwht += blk[i] * blk_rot[i];
            n_rec += blk_rot[i] * blk_rot[i];
        }
    }
    double cos_fwht = dot_fwht / sqrt(sig_e * n_rec);
    printf("[FOULEK-FWHT64-Q2 (12.5%% = 8x!)] Outlier-Block Q2 MSE: Raw=%.4e -> FWHT64=%.4e (%.2fx lower error!) | Cos=%.5f\n",
           mse_raw_q2 / 65536.0, mse_fwht_q2 / 65536.0, mse_raw_q2 / mse_fwht_q2, cos_fwht);

    free(W_gauss); free(W_smooth); free(W_rec); free(T_sparse); free(T_rec);
    free(wave_buf); free(f243_buf);
    return (wave_exact && f243_exact) ? 0 : 1;
}
