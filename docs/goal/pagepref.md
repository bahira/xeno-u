# Page-tier L1 pre-bound (`XENO_EXPERIMENT_PAGEPREF`)

## What was tried

In `spectral_vh_argmax` (page tier), compute a cheap upper bound of `spec_node_ub`
for each page of an unpruned macro *before* the exact bound, and skip the page when the
cheap bound is already below `best`.

The cheap bound uses only scalar fields already stored in `SpecNodeMeta`
(`s_mu`, `radius_u`, `s_box`, `res_norm_max`, `eps_orth_max`, `b_max`) plus query norms:

```
||tq||_1 = tsum_p - tsum_n                     (exact, t_k >= 0 <=> tp, negative <=> tn)
pre_b    = 127 * ||tq||_1 * s_mu * tsc + radius_u * t_norm
pre_x    = 127 * ||tq||_1 * s_box * tsc * VH_ETA
pre_ub   = min(pre_b, pre_x) + res_norm_max * x_perp_norm + eps_orth_max * t_norm
                                 + (radius_u + 1) * q_u_err_sum + b_max + VH_EPS
return pre_ub * (1 + 1e-9)
```

Why it is a **proven** upper bound of `spec_node_ub`:

- `mu32/lo32/hi32` hold quantized values `q` with `q - 128 = i8 in [-127,127]`, so
  `|<q-128, tq>| <= 127 * ||tq||_1` (Holder), hence the ball center
  `r_ball*s_mu*tsc <= 127*||tq||_1*s_mu*tsc` and the box center
  `|u_x| <= 127*||tq||_1*s_box*tsc` with `ub_x = u_x + |u_x|*(ETA-1) <= |u_x|*ETA`.
- The tail terms (`res_norm_max*x_perp_norm`, `eps_orth_max*t_norm`,
  `(radius_u+1)*q_u_err_sum`, `b_max`, `VH_EPS`) are the exact ones, added in the same
  order, so IEEE rounding is monotone: `pre_ub >= spec_node_ub`.
- The `(1+1e-9)` factor absorbs the last-ulp difference between the two center formulas.

So the pre-bound can never skip a page the exact bound would keep: parity is preserved by
construction, and the experiment only measures whether it skips anything useful.

Implementation detail: pre-pruned pages are *compacted out* of the per-macro page arrays
(`pg_ub`/`pg_ord` sorted as pairs), so the sorted early-exit loop never reads a stale
bound. A first version left holes with uninitialized `pg_ub` values; that was fixed
before the runs below.

## Commands

```
gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 xeno_spectral_lmhead.c -lm -o %TEMP%\spec_default.exe
gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 -DXENO_EXPERIMENT_PAGEPREF xeno_spectral_lmhead.c -lm -o %TEMP%\spec_pagepref.exe
%TEMP%\spec_default.exe
%TEMP%\spec_pagepref.exe
%TEMP%\spec_default.exe  --weights C:\Users\Yuri\AppData\Local\Temp\opencode\xeno-weights\lm_head.f32 151936 896
%TEMP%\spec_pagepref.exe --weights C:\Users\Yuri\AppData\Local\Temp\opencode\xeno-weights\lm_head.f32 151936 896
```

Both builds: `rc = 0`, no warnings with `-Wall -Wextra -Werror`.

## Results

### Self-test

- default: `OVERALL_PARITY: PASS (0 MISSES)`
- with the define: `OVERALL_PARITY: PASS (0 MISSES)`

`eval%` per case is identical between builds except the first 32K clustered case
(6.242% default vs 6.349% in one defined run), i.e. no material change; all `misses=0`.

Pages pre-pruned by the cheap bound on the self-test (stderr, one line per query, last
lines of the run): `181 / 21606` (0.84%) on the flat negative control, `5 / 128` on the
first 32K case. So the bound does fire a little on synthetic data, never enough to change
an argmax.

### Real weights (`lm_head.f32 151936 896`, 16 queries, 3 runs each, alternating)

| run | default | define |
|---|---|---|
| 1 | 31.562 ms/tok | 37.062 ms/tok |
| 2 | 27.500 ms/tok | 27.562 ms/tok |
| 3 | 24.188 ms/tok | 25.438 ms/tok |

- `eval=61.688%` and `misses=0/16` in **all 6 runs** (parity holds; eval did not increase).
- The reported ratio `x` (dense/spectral) was `0.59 / 0.56 / 0.67` for default and
  `0.53 / 0.55 / 1.07` for the define. The dense baseline is itself noisy, so `x` is only
  an order of magnitude: the define is not consistently faster, and in 2 of 3 paired runs
  it is slower.
- Pages pre-pruned on the real weights: `0 / 9504` (0.00%) in all three runs, for all 16
  queries. The cheap bound never falls below `best` on this tensor: the L1 bound
  `127*||tq||_1*s_mu*tsc` is far looser than the exact center `|<mu-128, tq>|*s_mu*tsc`,
  because `mu` only uses a small part of the `[-127,127]` range.

## Verdict

**REJECTED.** The pre-bound is correct (parity exact, eval unchanged, never prunes a page
the exact bound keeps), but it prunes 0 of 9504 page visits on the real lm_head, so it adds
a few scalar operations per page without removing any work. The timing difference is
noise, not a gain. Reverted with `git checkout -- xeno_spectral_lmhead.c`.

Note: `x` is measured against a dense INT8 baseline that jitters by a factor of ~1.5
between runs on this machine; only `eval%` and `misses` are deterministic and they are
identical to the default build. Nothing here was measured beyond these runs.
