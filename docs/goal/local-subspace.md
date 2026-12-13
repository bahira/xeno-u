# Local subspaces: does per-cluster rank-32 fix the loose bounds?

Hypothesis (from docs/goal/spectrum.md): the global rank-32 subspace captures only 24.05%
of the output-projection energy, so the spectral bounds are loose. Within a tight cluster
a local rank-32 subspace might capture far more, enabling much stronger pruning.

Scripts: `C:\Users\Yuri\AppData\Local\Temp\opencode\localsub\` (`local_sub.py`,
MiniBatchKMeans from sklearn 1.7.2, float64). Data: real Qwen output projection
151936 x 896.

## L1+L2 run

```
global rank-32 energy: 24.05%  (rank 48: 26.23%, rank 64: 28.30%)
cluster sizes: min 1 median 2 max 99613
clusters usable: 3/64 | local rank-32 energy: min 17.5% median 31.1% mean 37.8% max 64.8%
queries: 16 | GLOBAL rank-32 pre-screen survivors: 61.759%  (C measured 61.688%)
queries: 16 | LOCAL  rank-32 per-cluster survivors: 60.868%  (K=64)
```

## Verdict: FALSIFIED (at the simulation stage, so no C implementation)

- The float64 simulation reproduces the C measurement almost exactly (61.759% vs
  61.688%), so the comparison is trustworthy.
- Local subspaces reduce survivors by 0.9 point only (61.759% -> 60.868%), and that
  number is already generous: 61 of the 64 clusters have ~2 rows, and a 1-row cluster has
  a perfect bound (residual 0), which is an advantage no real index gets.
- Cost: per query, K=64 clusters need 64 projections of 896x32 instead of one, i.e. 64x
  the matvec work, to prune 0.9% more rows. Clearly not worth it.
- Why it fails: the dominant direction (17.3% of the energy) is shared by all rows; the
  remaining energy is spread over many directions, so any rank-32 sketch - global or
  local - leaves a large residual norm. Next idea would need a higher local rank or a
  different bound family, both measured before any C change.

Ledger: L1 done, L2 done (falsifies L3), L3 skipped by measurement, L4 this file.
