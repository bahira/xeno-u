/*
 * infinite_vocab.c - exact argmax over a virtual vocabulary that is never stored.
 *
 * The rows are produced on demand from a 64-bit seed (counter-based hash), so the
 * "dataset" has a size but no memory footprint. Only per-block metadata (mean,
 * radius) is kept in RAM. The search is exact: a block is skipped only when
 *   <mu_b, q> + radius_b * ||q||  <  best_so_far
 * which is a proven upper bound of every row score in the block (Cauchy-Schwarz).
 *
 * Build: gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror \
 *            -std=c99 infinite_vocab.c -lm -o infinite_vocab
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef V_ROWS
#define V_ROWS (1u << 26)      /* 67.1M virtual rows */
#endif
#define D_DIM     64u
#ifndef BLK
#define BLK       4096u
#endif

static double now_sec(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return (double)clock() / CLOCKS_PER_SEC;
#endif
}

/* counter-based generator: row r, dim d -> deterministic float in [-1,1] */
static inline float vrow(uint32_t r, uint32_t d) {
    uint64_t x = (uint64_t)r * 0x9E3779B97F4A7C15ULL ^ (uint64_t)d * 0xC2B2AE3D27D4EB4FULL;
    x ^= x >> 33; x *= 0xFF51AFD7ED558CCDULL;
    x ^= x >> 33; x *= 0xC4CEB9FE1A85EC53ULL;
    x ^= x >> 33;
    /* structured: 8 clusters so pruning is meaningful, plus noise */
    uint32_t cl = (r >> 9) & 7u;
    float base = ((int32_t)((cl * 31u + d * 7u) & 255u) - 128.0f) * (1.0f / 128.0f);
    return base + (float)(x >> 40) * (1.0f / 16777216.0f) - 0.5f;
}

static double *g_ub;
static int cmp_desc(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    double dx = g_ub[x], dy = g_ub[y];
    return (dx < dy) - (dx > dy);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    uint32_t V = V_ROWS;
    if (argc > 1) V = (uint32_t)strtoul(argv[1], NULL, 10);
    uint32_t n_blocks = (V + BLK - 1u) / BLK;
    printf("[INFINITE-VOCAB] V=%u rows x D=%u = %.2f GB of virtual data (never allocated)\n",
           V, D_DIM, (double)V * D_DIM * sizeof(float) / 1e9);

    float *mu = (float *)malloc((size_t)n_blocks * D_DIM * sizeof(float));
    float *radius = (float *)malloc((size_t)n_blocks * sizeof(float));
    if (!mu || !radius) { fprintf(stderr, "index alloc failed\n"); return 2; }

    /* pass 1 (streaming): per-block mean and max distance to it */
    double t0 = now_sec();
    #pragma omp parallel for schedule(static)
    for (int64_t bi = 0; bi < (int64_t)n_blocks; bi++) {
        uint32_t b = (uint32_t)bi;
        uint32_t r0 = b * BLK, r1 = r0 + BLK; if (r1 > V) r1 = V;
        double acc[D_DIM] = { 0 };
        for (uint32_t r = r0; r < r1; r++)
            for (uint32_t d = 0; d < D_DIM; d++) acc[d] += (double)vrow(r, d);
        double inv = 1.0 / (double)(r1 - r0);
        for (uint32_t d = 0; d < D_DIM; d++) mu[(size_t)b * D_DIM + d] = (float)(acc[d] * inv);
        double rmax = 0.0;
        for (uint32_t r = r0; r < r1; r++) {
            double s = 0.0;
            for (uint32_t d = 0; d < D_DIM; d++) {
                double x = (double)vrow(r, d) - (double)mu[(size_t)b * D_DIM + d];
                s += x * x;
            }
            if (s > rmax) rmax = s;
        }
        radius[b] = (float)sqrt(rmax);
    }
    double t_build = now_sec() - t0;
    double index_bytes = (double)n_blocks * (D_DIM + 1) * sizeof(float);
    printf("[INDEX] %.2f MB for %.2f GB of data -> %.0fx less memory than the data | build %.2f s\n",
           index_bytes / 1e6, (double)V * D_DIM * 4.0 / 1e9, ((double)V * D_DIM * 4.0) / index_bytes, t_build);

    /* query */
    float q[D_DIM];
    for (uint32_t d = 0; d < D_DIM; d++) q[d] = sinf((float)d * 0.7f);
    double qn = 0.0; for (uint32_t d = 0; d < D_DIM; d++) qn += (double)q[d] * q[d];
    qn = sqrt(qn);

    /* brute force (exact reference) */
    double tb0 = now_sec();
    double ref = -1e300; uint32_t ref_id = 0;
    #pragma omp parallel
    {
        double lb = -1e300; uint32_t lid = 0;
        #pragma omp for schedule(static)
        for (int64_t ri = 0; ri < (int64_t)V; ri++) {
            double s = 0.0;
            for (uint32_t d = 0; d < D_DIM; d++) s += (double)vrow((uint32_t)ri, d) * q[d];
            if (s > lb) { lb = s; lid = (uint32_t)ri; }
        }
        #pragma omp critical
        { if (lb > ref) { ref = lb; ref_id = lid; } }
    }
    double t_brute = now_sec() - tb0;

    /* pruned search: sort blocks by bound, scan, early exit */
    double tb1 = now_sec();
    double *ub = (double *)malloc((size_t)n_blocks * sizeof(double));
    uint32_t *ord = (uint32_t *)malloc((size_t)n_blocks * sizeof(uint32_t));
    for (uint32_t b = 0; b < n_blocks; b++) {
        double c = 0.0;
        for (uint32_t d = 0; d < D_DIM; d++) c += (double)mu[(size_t)b * D_DIM + d] * q[d];
        ub[b] = c + (double)radius[b] * qn;
        ord[b] = b;
    }
    /* sort blocks by bound, descending (qsort: n log n) */
    g_ub = ub;
    qsort(ord, n_blocks, sizeof(uint32_t), cmp_desc);
    double best = -1e300; uint32_t bid = 0; uint64_t rows_eval = 0;
    for (uint32_t oi = 0; oi < n_blocks; oi++) {
        uint32_t b = ord[oi];
        if (ub[b] < best) break;
        uint32_t r0 = b * BLK, r1 = r0 + BLK; if (r1 > V) r1 = V;
        for (uint32_t r = r0; r < r1; r++) {
            double s = 0.0;
            for (uint32_t d = 0; d < D_DIM; d++) s += (double)vrow(r, d) * q[d];
            rows_eval++;
            if (s > best) { best = s; bid = r; }
        }
    }
    double t_prune = now_sec() - tb1;
    printf("[QUERY] brute force: %.2f s | pruned: %.2f s (%.2fx) | rows evaluated %llu/%u (%.3f%%)\n",
           t_brute, t_prune, t_brute / t_prune, (unsigned long long)rows_eval, V,
           100.0 * (double)rows_eval / (double)V);
    printf("[PARITY] pruned argmax id=%u score=%.9f | brute id=%u score=%.9f | %s\n",
           bid, best, ref_id, ref, (bid == ref_id || fabs(best - ref) < 1e-9) ? "EXACT MATCH" : "MISMATCH");
    printf("[VERDICT] %s\n", (fabs(best - ref) < 1e-9) ? "EXACT" : "FAILED");
    free(mu); free(radius); free(ub); free(ord);
    return (fabs(best - ref) < 1e-9) ? 0 : 1;
}
