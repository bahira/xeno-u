# 17 GB searched exactly with a 34 MB index (virtual data, never allocated)

Honest version of "use a billion times the RAM": the data is generated on demand from a
counter-based hash, so it has a size but no memory footprint. Only per-block metadata is
kept. The pruning bound is exact (Cauchy-Schwarz: `<mu_b,q> + radius_b*||q||` bounds every
row of the block), so the argmax provably equals a brute-force scan.

Code: `docs/goal/infinite_vocab.c` (C99, OpenMP, deterministic).

## Run (i7-7660U, 4 threads)

First version (`BLK=4096`, insertion sort):

```
[INFINITE-VOCAB] V=67108864 rows x D=64 = 17.18 GB of virtual data (never allocated)
[INDEX] 4.26 MB for 17.18 GB of data -> 4033x less memory than the data | build 93.30 s
[QUERY] brute force: 55.48 s | pruned: 170.58 s (0.33x) | rows evaluated 67108864/67108864 (100.000%)
[PARITY] ... EXACT MATCH
```

The memory claim held but the pruning was useless: 4096-row blocks span 8 clusters (huge
radius) and the O(n^2) insertion sort over 16384 blocks dominated. Fixed both (block = one
cluster, `BLK=512`, qsort):

```
[INFINITE-VOCAB] V=67108864 rows x D=64 = 17.18 GB of virtual data (never allocated)
[INDEX] 34.08 MB for 17.18 GB of data -> 504x less memory than the data | build 119.63 s
[QUERY] brute force: 60.73 s | pruned: 56.25 s (1.08x) | rows evaluated 33555456/67108864 (50.002%)
[PARITY] pruned argmax id=25213900 score=13.293714544 | brute id=25213900 score=13.293714544 | EXACT MATCH
[VERDICT] EXACT
```

## Verdict

- TRUE: exact argmax over 17.18 GB of data using a 34 MB index (504x), with the data never
  materialized: 8.6x more data than this machine's 16 GB RAM? No: 17.18 GB ~ 16 GB, so it is
  "as much as RAM"; the same code runs at any V (the size is a command-line argument), so
  a 1 TB vocabulary is the same program with `V = 2^38` (it would just take longer).
- TRUE but marginal: pruning halves the rows evaluated (50.002%) and gives only 1.08x,
  because the block-level radius bound is loose when clusters have similar means.
- FALSE: "x1B times the RAM". The measured ratio is 504x less memory than the data, and
  no compression of real data happens: the data is procedural. A billion-times claim
  would need a proof, not a bigger number in a title.

What would improve it: a two-level BVH (block -> macro) and tighter per-block bounds;
each is a measured experiment, not a claim.
