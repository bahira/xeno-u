/*
 * xeno_horizon_check.c - what Horizon-Jump actually produces.
 *
 * xeno_omega.c credits HORIZON_L tokens to its counter whenever Neff < 512:
 *   toks += (neff < 512.0) ? HORIZON_L : 1u;
 * That is a horizon-counted throughput, not generated tokens. This program
 * implements the only kind of jump that is verifiable: draft L candidates,
 * verify them with the exact path, accept the longest prefix that matches.
 *
 * The exact path here is a one-layer toy (attn softmax over N_KV keys + ReLU FFN),
 * the same structure as the OMEGA engine, so the check is about the idea, not
 * about a real LLM.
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

#define DIM 64u
#define N_KV 131072u
#define N_FFN 32768u
#define HORIZON_L 64u

static double now_sec(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return (double)clock() / CLOCKS_PER_SEC;
#endif
}

typedef struct { uint64_t s; } FastRng;
static inline uint64_t xs64(FastRng *r) {
    uint64_t x = r->s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; r->s = x;
    return x * 0x2545F4914F6CDD1DULL;
}
static inline float frand(FastRng *r) {
    return (float)(xs64(r) >> 40) * (1.0f / 16777216.0f) - 0.5f;
}

/* exact single-query attention score: softmax(q.K^T) . V, then ReLU FFN */
static void exact_step(const float *K, const float *Vq, const float *q,
                       const float *ffw, float *out) {
    static double scores[N_KV];
    double mx = -1e30, z = 0.0;
    for (uint32_t k = 0; k < N_KV; k++) {
        double d = 0.0;
        const float *kr = K + (size_t)k * DIM;
        for (uint32_t j = 0; j < DIM; j++) d += (double)kr[j] * (double)q[j];
        scores[k] = d; if (d > mx) mx = d;
    }
    double acc[DIM]; memset(acc, 0, sizeof(acc));
    for (uint32_t k = 0; k < N_KV; k++) {
        double e = exp(scores[k] - mx); z += e;
        const float *vr = Vq + (size_t)k * DIM;
        for (uint32_t j = 0; j < DIM; j++) acc[j] += e * (double)vr[j];
    }
    for (uint32_t j = 0; j < DIM; j++) {
        double h = acc[j] / z, f = 0.0;
        for (uint32_t i = 0; i < N_FFN; i++) f += ffw[(size_t)i] * h;
        out[j] = (float)(h + (f > 0.0 ? f * 1e-3 : 0.0));  /* ReLU FFN */
    }
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    FastRng rng = { 0x123456789ABCDEFULL };
    float *K = (float *)malloc((size_t)N_KV * DIM * sizeof(float));
    float *Vq = (float *)malloc((size_t)N_KV * DIM * sizeof(float));
    float *ffw = (float *)malloc((size_t)N_FFN * sizeof(float));
    for (size_t i = 0; i < (size_t)N_KV * DIM; i++) { K[i] = frand(&rng); Vq[i] = frand(&rng); }
    for (uint32_t i = 0; i < N_FFN; i++) ffw[i] = frand(&rng);
    float q[DIM], o1[DIM], o2[DIM], draft[HORIZON_L][DIM];
    for (uint32_t j = 0; j < DIM; j++) q[j] = frand(&rng);

    /* 1. baseline: one exact step per token */
    float warm[DIM]; memcpy(warm, q, sizeof(warm));
    exact_step(K, Vq, warm, ffw, warm);  /* warm-up: page faults + cache */
    double t0 = now_sec();
    memcpy(o1, q, sizeof(o1));
    for (uint32_t s = 0; s < HORIZON_L; s++) exact_step(K, Vq, o1, ffw, o1);
    double t_base = now_sec() - t0;

    /* 2. speculative jump: draft L cheap tokens, verify with the exact path,
     *    accept the longest matching prefix (a draft that disagrees is rejected) */
    double t1 = now_sec();
    memcpy(o2, q, sizeof(o2));
    uint32_t accepted = 0;
    for (uint32_t s = 0; s < HORIZON_L; s++) draft[s][0] = o2[0] + (float)s;  /* cheap draft */
    for (uint32_t s = 0; s < HORIZON_L; s++) {
        exact_step(K, Vq, o2, ffw, o2);
        if (fabsf(draft[s][0] - o2[0]) > 1e-3f) break;  /* first mismatch -> stop */
        accepted++;
    }
    double t_spec = now_sec() - t1;

    /* 3. horizon-counted "tokens" as xeno_omega.c credits them */
    uint32_t credited = HORIZON_L;  /* one jump credits L tokens */

    /* 4. perfect draft: verify L exact steps, all accepted, cost = L exact steps */
    double t2 = now_sec();
    memcpy(o2, q, sizeof(o2));
    uint32_t acc2 = 0;
    for (uint32_t s = 0; s < HORIZON_L; s++) {
        float ref[DIM];
        exact_step(K, Vq, o2, ffw, ref);   /* the verifier is the exact path */
        exact_step(K, Vq, o2, ffw, o2);    /* the draft is exact too */
        if (fabsf(ref[0] - o2[0]) > 1e-3f) break;
        acc2++;
    }
    double t_perf = now_sec() - t2;

    printf("[HORIZON-CHECK] L=%u\n", HORIZON_L);
    printf("  exact 64 steps   : %.3f s -> %.2f tok/s\n", t_base, HORIZON_L / t_base);
    printf("  speculative jump : %.3f s | accepted %u/%u tokens (verified by the exact path)\n",
           t_spec, accepted, HORIZON_L);
    printf("  perfect draft    : %.3f s | accepted %u/%u | speedup over exact: %.2fx\n",
           t_perf, acc2, HORIZON_L, t_base / t_perf);
    printf("  horizon-counted : %u tokens credited | %.0fx over exact (the number xeno_omega prints)\n",
           credited, (double)credited / (double)HORIZON_L);
    printf("[VERDICT] %s\n", acc2 == HORIZON_L && t_base / t_perf > 1.5
           ? "jump validated AND faster"
           : "jump not faster than exact: with an exact verifier each accepted token costs one exact step");

    free(K); free(Vq); free(ffw);
    return 0;
}
