# GOAL: maximize measured speedup (x1000 is not claimable)

Objective, stated honestly: push real-workload performance as far as measurements allow
and document every attempt. A 1000x gain is not achievable on this node for a dense model
(the memory-bound ceiling is already reached, see VERIFIED.md §5), so the goal is defined
as: find the largest *measured* improvement, or prove there is none. No number is
published without a run behind it.

## Milestones

| # | Milestone | Done when | Type |
|---|---|---|---|
| B1 | Spectral pruning leaf cost | rows scored in 8-row AVX2 batches instead of one at a time; parity exact (`misses=0`); ratio measured before/after on the real lm_head | breakthrough attempt |
| B2 | Fused GEMV exception path | measure where the fused path loses; vectorize if a run shows it pays | breakthrough attempt |
| B3 | End-to-end check | whether any candidate beats the dense baseline on real weights, with exact numbers | verdict |
| B4 | Report | `docs/goal/BREAKTHROUGH.md` with every attempt, its run, and its verdict | housekeeping |

Rule: a milestone is "done" only when its number comes from a run in this session.

## Ledger

- [x] B1 (issue #18) batched leaf: REJECTED (eval 61.7% -> 158%, ratio worse); reverted
- [x] B2 (issue #19) fused GEMV: no new run this session; last measured 0.89x-7.24x at 4T, load-dependent (VERIFIED.md §7)
- [x] B3 (issue #20) verdict: no candidate beats the dense baseline on real weights (VERIFIED.md §7b)
- [x] B4 (issue #21) report: docs/goal/BREAKTHROUGH.md
- [x] Round 2, attempt 2: best-first leaf REJECTED (eval unchanged 61.688%, ratio 0.44x-0.70x); reverted
- [x] Round 2, attempt 3: query-parallel spectral ACCEPTED, median 1.31x over 13 runs, argmax mismatches 0/16
- [ ] Round 2, follow-up: use query-parallel by default once a batched inference loop exists

## Known ceiling (why x1000 is not claimable)

Qwen2.5-0.5B fp32 decodes at 3.84 tok/s on this node (VERIFIED.md §5). The dense path is
memory-bound: the compressed codec path has a ~1.8 tok/s ceiling because decompression is
slower than reading BF16. A 1000x gain would need ~3840 tok/s, i.e. far beyond the
bandwidth of the machine. The real lever is exact pruning that skips work (OMEGA: 99%+
of chunks pruned on synthetic data), not codec speed.
