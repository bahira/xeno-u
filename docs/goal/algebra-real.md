# Real-data algebra: Kulisch exact dot + Freivalds F(2^61-1) on Qwen2.5-0.5B weights

Subagent run, C:\Users\Yuri\Documents\xeno-u, Windows / i7-7660U (2 c / 4 t).
Tensor: `model.layers.0.self_attn.q_proj.weight`, 896 x 896 f32 (802 816 values), read from the
cached safetensors
(`~\.cache\huggingface\hub\models--Qwen--Qwen2.5-0.5B\snapshots\060db6499f32faf8b98477b0a26969ef7d8b9987\model.safetensors`).
Scripts: `%TEMP%\opencode\algebra\kulisch_real.py`, `freivalds_real.py`, `modp_kernel.py`.
Raw outputs: `kulisch_real.out.txt`, `freivalds_real.out.txt` (same directory).

Everything below is copied from a run on this machine. Seed 20261213.

## 1. Kulisch: exact dot vs float32 / float64 accumulation

Reference ("exact"): every f32 x f32 product is exact in float64 (24 + 24 <= 53 mantissa
bits), then `math.fsum` returns the correctly rounded exact sum. The reference itself was
checked against `fractions.Fraction` arithmetic on a sample: **0 mismatches on 12
(row, vector) pairs** (fully exact rational sum, rounded once).

256 random query vectors x ~ N(0, 1) f32, all 896 rows: **229 376 dot products of length 896**.

```
[ERR] naive32 (sequential f32) max=3.843e-05  mean=6.223e-07  p99=4.138e-06  max_rel=2.345e-01  p99_rel=1.754e-05
[ERR] blas32 (sgemv)           max=1.773e-05  mean=3.813e-07  p99=2.254e-06  max_rel=1.995e-01  p99_rel=1.564e-05
[ERR] seq64 (sequential f64)   max=1.776e-15  mean=1.868e-18  p99=0.000e+00  max_rel=1.056e-13  p99_rel=0.000e+00
[ERR] blas64 (dgemv)           max=1.776e-15  mean=1.053e-18  p99=0.000e+00  max_rel=1.056e-13  p99_rel=0.000e+00
[SCALE] max|exact dot| = 3.766632e+01
```

- **max |naive32 - exact| = 3.843e-05** (sequential f32 accumulation), **max |fp32 BLAS - exact| = 1.773e-05**.
  That is the error a Kulisch accumulator eliminates by construction (it is exact, err = 0).
- **max |fp64 - exact| = 1.776e-15** (both sequential and BLAS), i.e. ~1.8e-15 = a few ulps of 1.
  float64 is *not* exact, only much closer: the exact reference and fp64 differ.
- The relative errors are large (max_rel 0.23) only where the exact dot nearly cancels
  (denominator ~ 0). The p99 relative error is 1.75e-05 for f32 and 0 for f64.

## 2. Freivalds over F(2^61-1) on the real matrix

Field: p = 2^61 - 1 = 2305843009213693951 (the same prime as `MERSENNE_P` in
`xeno_omega_complete.c`). The f32 weights and x are embedded with the same ring
homomorphism the C code applies to BF16: v = (-1)^s m 2^k maps to (-1)^s m 2^k mod p.
W is 896 x 896, r is uniform in [0, p), x = phi(random f32 vector).

Correctness of the implementation before trusting it:
- `modmul64` (numpy uint64, 32-bit limbs + Mersenne fold) vs Python big ints:
  **0 mismatches on 200 081 cases** (200 000 random + 81 edge values).
- Fast `(r^T W)` route vs an independent scalar Python-int route: **0 mismatches on 1792 entries**.

1000 independent trials (seed 20261213):

```
[CROSS] fast vs slow (r^T W) over 1792 entries: mismatches = 0
[RUN] 1000 trials, M=K=896, p=2^61-1, r uniform in [0,p), x = phi(random f32)
[HONEST] accepted = 1000/1000
[FORGED] one element of Wx changed (index 0, +1 mod p): accepted = 0/1000
[RATE] empirical detection rate = 100.0%  (theoretical false-accept <= 1/p = 4.34e-19)
[TIME] field setup 37.6 s | 1000 trials 910.9 s
```

- The honest product is accepted every time: no false rejections.
- The forged product (one element of y = Wx changed by +1 mod p) is rejected **1000/1000**:
  empirical detection rate **100 %**, consistent with the theoretical bound 1/p = 4.34e-19
  (a false accept would need r . delta = 0, delta a fixed non-zero vector).

## 3. `xeno_omega_complete --quick` ALGEBRA line

Built from source in the scope dir with the repo's documented flags
(`gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c11
xeno_omega_complete.c -lm`, GCC 15.2.0). One run of `xeno_omega_complete.exe --quick`:

```
=== XENO-SINGULARITY OMEGA (QUICK/ASAN mode: N_KV=131072, N_FFN=131072) ===
[FOULEK] CtxBF16: Split=65.78% Joint=65.19% | Top7=74.59% (exact=1) | Wave=26.77% (exact=1) | Base243=3.32% (exact=1)
[ALGEBRA] Kulisch=3.141593 (err=0.0e+00) | Freivalds=(honest:1, cheat:0) | NaN_Heal=2/2
[OMEGA-BUILD] Atlas=25735.0 ms | FFN=16951.0 ms
[OMEGA-PARITY] Att_open=56/9768 (err=2.384e-07) | FFN_open=128/9530 (err=4.694e-07) | Single_open=56 (Neff=23.5)
[SPEED] Dense8T=1.16 tok/s (863.00 ms) | OMEGA-B16-8T=3440.9 q/s (2969.5x) | HorizonJump(L=64)=220214.9 tok/s (190045.5x!)
[STATUS] ALL_PASS_BIT_EXACT
```

The ALGEBRA line is identical to the one registered in `docs/VERIFIED.md` §6:
`Kulisch=3.141593 (err=0.0e+00)` is the `1e18 + pi - 1e18` cancellation test, restored exactly;
`Freivalds=(honest:1, cheat:0)` accepts the honest 64x64 BF16 product and rejects the
one-element corruption; `NaN_Heal=2/2`. (The SPEED ratios are machine-load dependent and are
not part of this report's claims.)

## Verdict

| Question | Measured answer | Verdict |
|---|---|---|
| Does the Kulisch accumulator remove a real error? | max abs err naive f32 = 3.843e-05, fp32 BLAS = 1.773e-05, exact = 0 | TRUE |
| How close is fp64 (not exact)? | max abs err 1.776e-15 | TRUE (few ulps, not exact) |
| Is Freivalds effective on the real 896x896 matrix? | honest 1000/1000 accepted, forged 0/1000 accepted | TRUE (probabilistic, bound 1/p) |

- On this real weight matrix the naive float32 dot is wrong by up to ~3.8e-05 (2.3e-05 with BLAS),
  which is ~1e-06 of the largest exact dot (max |exact| = 37.7) but up to 23 % relative where the
  dot nearly cancels. A Kulisch accumulator makes it exactly 0. float64 already brings it down to
  1.8e-15, so Kulisch only matters beyond double precision or for bit-exactness.
- Freivalds detects a single-element tamper 100 % of the time over 1000 trials on real data,
  with an unconditional false-accept bound of 1/p per trial. It certifies algebraic consistency of
  the product, not the validity of the weights themselves.

Residual limits: one tensor (one layer, q_proj) and one seed; the tamper is a single element at
index 0; x is a random Gaussian vector, not a real activation. Timings (910.9 s for 1000 trials)
depend on the machine load and are not a claim.
