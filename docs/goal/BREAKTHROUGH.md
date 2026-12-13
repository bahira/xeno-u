# Breakthrough attempts: what was tried and what the runs said

Every row is a run from this session or a cited ledger section. Nothing here is a claim
without a number behind it.

## Attempt 1: batch the spectral leaf (8 rows per hsum)

Hypothesis: at the leaf, `row_logit` scores one row at a time; scoring 8 rows with
`dot8_u8s8_full` (one weight pass, one hsum per row) would cut the per-row overhead.

Implementation: batched leaf enabled only when every block is full (`V % 16 == 0`), so
the argmax and the threshold path stay identical to the scalar version.

Run (real lm_head 151936 x 896, 3 repetitions):

```
Dense INT8 25.6 / 15.1 / 23.6 ms/tok | Spectral 83.6 / 63.8 / 153.6 ms/tok | 0.31x / 0.24x / 0.15x
eval=158.028%  misses=0/16
```

Verdict: REJECTED. Parity stayed exact, but `eval` jumped from 61.688% to 158.028%
(more rows are touched than the vocabulary has) and the ratio got worse. Cause: the
row-level pre-screen is not applied in the batched path, so every full block is scored
even when its rows would have been pruned individually, and `dot8` reads 8 rows of
weights per iteration instead of skipping them. Reverted with `git checkout`.

Lesson: the pre-screen is where the pruning wins; batching must stay *after* it, which
does not batch well because survivors are irregular. The scalar path is kept.

## Ceiling check (why a 1000x gain is not claimable)

- Dense Qwen2.5-0.5B fp32: 3.84 tok/s (VERIFIED.md §5). 1000x = 3840 tok/s on a 2-core
  laptop: far beyond its memory bandwidth.
- llama.cpp Q4_K_M, the best dense path measured here: 6.97-8.95 tok/s (§5). Same wall.
- Where large ratios exist, they are pruning ratios (OMEGA: 99%+ of chunks skipped, §3),
  and they are data-dependent: on real weights same machinery never wins (0.27x-0.85x, §7b).

Honest verdict: on this node the largest *measured* improvement over the fp32 baseline
is llama.cpp's 4-bit path (>=1.8x). x1000 is not a measurable outcome here.
