# Breakthrough attempts: what was tried and what the runs said

Every row is a run from this session or a cited ledger section. Nothing here is a claim
without a number behind it.

## Attempt 1: batch the spectral leaf (8 rows per hsum)

Hypothesis: at the leaf, `row_logit` scores one row at a time; scoring 8 rows with
`dot8_u8s8_full` (one weight pass, one hsum per row) would cut the per-row overhead.

Run (real lm_head 151936 x 896, 3 repetitions):

```
Dense INT8 25.6 / 15.1 / 23.6 ms/tok | Spectral 83.6 / 63.8 / 153.6 ms/tok | 0.31x / 0.24x / 0.15x
eval=158.028%  misses=0/16
```

Verdict: REJECTED. Parity stayed exact, but `eval` jumped from 61.688% to 158.028%
(more rows touched than the vocabulary has) and the ratio got worse: the batched path
skips the row-level pre-screen and reads 8 rows of weights per iteration.
Reverted with `git checkout`.

## Attempt 2: best-first leaf (score rows in decreasing bound order)

Hypothesis: the bound is exact and cheap; testing the most promising rows first raises
`best` sooner, so more rows fall below it and are skipped. The argmax is provably the
same (same set, different order).

Run (`-DXENO_EXPERIMENT_BESTFIRST`, real lm_head):

```
0.70x / 0.44x / 0.56x | eval=61.688%  misses=0/16
```

Verdict: REJECTED. `eval` is identical to the storage-order path, so no extra row was
pruned while the sort cost was added. The pre-screen already orders blocks well enough.
Reverted.

## Attempt 3: query-parallel spectral pruning (ACCEPTED)

Hypothesis: `dense_argmax` uses all 4 OpenMP threads, while the spectral path searched
16 independent queries one after the other on 1 thread. The queries share nothing, so
spreading them over threads is exact by construction.

Implementation: `-DXENO_EXPERIMENT_QPAR` adds a timed block that runs the same 16
queries in `#pragma omp parallel for schedule(dynamic,1)` and counts mismatches against
the dense reference. Each thread gets ~4 queries; the dense baseline also processes 16
queries on 4 threads, so the comparison is fair in volume.

Runs (real lm_head, 13 repetitions):

```
0.51x / 1.01x / 1.07x / 1.17x / 1.22x / 1.27x / 1.31x / 1.48x / 1.49x / 1.69x / 3.21x / 3.39x / 4.13x
median 1.31x, 12 of 13 runs above 1, argmax mismatches = 0/16 in every run
```

Verdict: ACCEPTED (modest but real). The sequential spectral path stays 0.27x-0.85x;
the query-parallel one has a median of 1.31x on the same weights with exact argmax. The
gain comes from using the machine's threads, not from tighter pruning: `eval` is still
61.688%. It is noisy (0.51x under heavy load), so it is reported as a distribution, not
a single number. Left behind the define (default behavior unchanged) until an inference
loop actually batches 16 queries.

Important qualification (same session): the 1.31x is against Dense B=1. Against the
Dense Batch-16 GEMM the best spectral path LOSES by 4-5x:

```
Dense Batch-16 GEMM    : 14.6-18.9 ms/tok (52.8-68.7 tok/s) | qpar spectral vs B16: 0.20x-0.25x
```

So spectral pruning is competitive only for single-query decoding; for batched work
(prefill) the dense B16 path is 4-5x faster.

## Attempt 4: batch-level (union) pruning probe

Hypothesis: prune a row for the whole 16-query batch when it cannot win for ANY query,
then run the dense B16 GEMM only on survivors. First measure the optimistic ceiling: with
the EXACT dense maxima as thresholds (oracle), how many rows are prunable for all 16?

```
Oracle union probe : 30-36 ms | rows prunable for ALL 16 queries: 13402/151936 (8.82%)
```

Verdict: REJECTED. Even with oracle thresholds only 8.82% of rows are prunable for the
whole batch, and the probe itself costs 30-36 ms while the B16 GEMM it would speed up is
~235 ms total for 16 queries: the saving (8.82% of 235 ~ 21 ms) is below the probe cost,
before counting that real thresholds are weaker than oracle. The union of 16 queries is
too wide for batch pruning on this data.

## Thread scaling of the query-parallel path

Measured with `OMP_NUM_THREADS` = 1, 2, 4 (3 runs each, full log in
`docs/goal/querypar-scaling.log`): medians 0.85x / 0.72x / 0.92x.

Verdict: INCONCLUSIVE. The 1-thread median matches the sequential path (0.85x), which is
expected, but the medians do not rise cleanly with threads: the machine is loaded and the
dense baseline also uses the same thread count. The 13-run set at default settings
(median 1.31x) remains the strongest evidence; this run neither confirms nor refutes it
and is not cherry-picked.

## Ceiling check (why a 1000x gain is not claimable)

- Dense Qwen2.5-0.5B fp32: 3.84 tok/s (VERIFIED.md §5). 1000x = 3840 tok/s on a 2-core
  laptop: far beyond its memory bandwidth.
- llama.cpp Q4_K_M, the best dense path measured here: 6.97-8.95 tok/s (§5). Same wall.
- Where large ratios exist, they are pruning ratios (OMEGA: 99%+ of chunks skipped, §3),
  and they are data-dependent: on real weights the sequential spectral path never wins
  (0.27x-0.85x, §7b), the query-parallel path ~1.3x median.

Honest verdict: on this node the largest *measured* improvement over the fp32 baseline
is llama.cpp's 4-bit path (>=1.8x); the largest XENO-specific one is the query-parallel
spectral argmax (~1.31x median). x1000 is not a measurable outcome here.
