# Horizon-Jump: what it actually produces

## The claim in the code

`xeno_omega.c` (lines 799, 818) and `xeno_omega_complete.c` (line 1310) credit tokens like this:

```c
toks_1t += (neff0[q] < 512.0) ? HORIZON_L : 1u;
```

When pruning is aggressive (`Neff < 512`) the counter adds 64 tokens per query. No token is
generated or verified in that branch: it is a *horizon-counted* throughput. The ratio printed
(`86137.6x` in VERIFIED.md §6) is that counter divided by a dense baseline.

## The verifiable version

A jump is only real if the L candidates are checked. `docs/goal/horizon_check.c` implements
the only verifiable kind: draft L tokens, verify with the exact path (one-layer toy: softmax
attention over 131072 keys + ReLU FFN), accept the longest matching prefix.

Run (GCC 15.2.0, i7-7660U, after warm-up, 2 runs):

```
[HORIZON-CHECK] L=64
  exact 64 steps   : 5.102 s -> 12.54 tok/s      (second run: 4.426 s -> 14.46 tok/s)
  speculative jump : 0.067 s | accepted 0/64 tokens (bad draft, rejected by the verifier)
  perfect draft    : 10.955 s | accepted 64/64 | speedup over exact: 0.47x   (second run: 0.40x)
  horizon-counted : 64 tokens credited | 1x over exact (the number xeno_omega prints)
[VERDICT] jump not faster than exact: with an exact verifier each accepted token costs one exact step
```

## Verdict

- The 64-token credit is NOT a validated generation: with a wrong draft, 0 tokens pass the
  verifier while the counter still credits 64.
- Even with a perfect draft, the jump is SLOWER (0.40x-0.47x): verifying each token with the
  exact path costs one exact step, plus the draft. Speculative decoding only wins when the
  verifier is cheaper per step than the model (e.g. one batched forward for L tokens), which
  the exact single-query path here is not.
- So the documented limit stands and is now measured: Horizon-Jump is a counted-horizon
  metric, not a generation speedup.
