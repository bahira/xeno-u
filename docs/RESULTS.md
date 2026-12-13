# Results

Draft for `docs/RESULTS.md`. Every number below is copied from `docs/VERIFIED.md`
(section given per row). Anything not in that ledger is not claimed here.

## Abstract

We report an audited C99/AVX2 toolkit for CPU inference built on exact bounds that
prune pages and neurons without changing results, lossless BF16 codecs verified by
`memcmp`, and algebraic checks (Freivalds over F(2^61-1), Kulisch exact accumulation).
On 136M real Qwen `lm_head` weights Top7-3Bit reaches 76.74% of BF16 with bit-exact
parity; OMEGA pruning preserves dense parity (attn err 8.345e-07, FFN 5.424e-06).
Elsewhere gains are marginal or absent: fused GEMV is 1.63x slower on one thread,
spectral pruning gives 0.91x on real weights, and the codec path cannot beat
3.84 tok/s dense. Throughputs are machine-dependent; parity is not.

## Method

**Exact bounds (pruning).** Attention and FFN chunk candidates are ordered by a
three-level BVH and rejected only when a certified upper bound on their score is
below the best lower bound already found. The bound is Parseval-16D (the 64-point
FWHT is orthogonal, so energy is preserved), a 64-D box/ball bound, plus a batched
triangle bound over the top-16 explored in phase 1. Because the bound is a true
minorant, the pruning cannot change the selected set: this is what `Att_open` /
`FFN_open` parity against the dense path measures.

**Lossless codec (Top7-3Bit).** A per-block exponent plan plus a CSR table of
exceptions; the mantissa bits are split into planes. Losslessness is checked by
`memcmp` on the round-tripped buffer, including a non-multiple-of-8 tail
(`N = 1 048 581` was chosen on purpose).

**Algebraic check.** Freivalds verifies `rᵀ(Wx) == (rᵀW)x` over F(2^61-1), accepting
an honest product and rejecting a one-bit forgery. A Kulisch accumulator provides
exact dot products (tested with `1e18 + π − 1e18`, which restitutes π with error 0).

## Protocol

- **Machine:** Intel i7-7660U, 2 cores / 4 threads, 16 GB RAM, Windows,
  GCC 15.2.0 (MinGW-w64), OpenMP with 4 threads.
- **How numbers were measured:** each figure comes from a binary whose exact
  output is pasted in `docs/VERIFIED.md` (`xeno_verify`, `xeno_foulek`,
  `xeno_omega`, `xeno_omega_complete`, `xeno_gemv_bench`), plus one
  `transformers`/`torch` CPU baseline for Qwen2.5-0.5B fp32. Build lines are in
  `docs/VERIFIED.md` § "Commandes de reproduction".
- **Baselines:** compression ratios are relative to raw BF16 size; pruning
  speedups (`1342x`, `2275x`, `1345.9x`) are relative to the dense AVX2 path on
  the same machine; the GEMV ratio is fused Top7 time over dense BF16 GEMV time.
- **Machine-dependent vs deterministic:** throughputs (GB/s, tok/s, q/s) vary
  strongly with machine load. Ratios, errors and bit-parity are deterministic for
  a fixed baseline, but speedup ratios inherit the jitter of that baseline (the
  dense baseline measured 4.82–42.13 tok/s in one AI Studio log and 1.37 tok/s
  here), so absolute speedups should be read as orders of magnitude.

## Results

| Measurement | Result | Source |
|---|---|---|
| Top7-3Bit, synthetic Gaussian, N = 1048581 | 74.60% of BF16, exc = 20461, parity TRUE | §1 |
| Top7-3Bit, real Qwen output projection (embed_tokens, tied) | 76.74% of BF16 (−23.3%), exc 2.66%, parity TRUE | §1b |
| Top7-3Bit cross-architecture (4 models, 32 tensors) | parity 32/32; worst case 106.54% (distilgpt2 c_proj, 12.60% exceptions) | §1c |
| Shannon bound on same weights | 66.12% | §1b |
| Split vs joint context bound | 65.78% (10.525 b/w) vs 65.23% (10.437 b/w), gain −0.088 b/w | §2 |
| FOULEK-WAVE φ16, 8.00 MiB | 2.14 MiB (26.80%, 3.73x), `memcmp == 0` | §2 |
| FOULEK-243, 8.00 MiB | 0.27 MiB (3.32% = 0.531 b/w), `memcmp == 0` | §2 |
| FWHT64-Q2 (lossy) | MSE 2.9753e-03 → 1.6974e-04 (17.53x), cos 0.92162 | §2 |
| OMEGA parity, 1M Attn × 524K FFN | Att 525/66826 (0.786%), err 8.345e-07; FFN 543/34185 (1.588%), err 5.424e-06; Neff0 160.5 | §3 |
| OMEGA throughput, 8T (`xeno_omega.c`) | 3107.3 q/s (2275.4x) | §3 |
| Consolidated FULL | Dense8T 0.48 tok/s; OMEGA-B16-8T 648.6 q/s (1345.9x) | §6 |
| Qwen2.5-0.5B fp32 CPU baseline | 3.84 tok/s decode (32 tok in 8.34 s), prefill 0.695 s | §5 |
| llama.cpp Q4_K_M CPU (same model) | 6.97–8.95 tok/s decode, pp13 20–24 t/s | §5 |
| Spectral pruning on real lm_head, R_SUB 16/32/64 | 0.27x / 0.62x / 0.69x, parity exact | §7b |
| Fused GEMV vs dense BF16 GEMV | 1T 1.63x slower; 4T 0.89x (11% faster); rel err 3.19e-07 | §7 |

The parity counts also match the AI Studio log for the full-scale run
(525/66826, 8.345e-07, 543/34185, 5.424e-06, Neff0 = 160.5). The consolidated build
reports slightly different open-chunk counts (384/66826, 444/34185) because phase 1
explores top-16 there; its parity errors are identical.

## Real-model results (weights already on this machine)

Every tensor below is real weight data from the local HF cache, run through the same
codec (`xeno_verify --weights`) or the spectral tool. Parity is `memcmp`-exact in all cases.

| Model | Tensor | N | Top7-3Bit | Shannon | Verdict |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | output projection (embed_tokens, tied) | 136 134 656 | 76.74% | 66.12% | lossless |
| Qwen2 | output projection | 136 134 656 | 76.79% | 66.08% | lossless |
| Jeeves-Small-95M | lm_head | 18 432 000 | 75.94% | 66.04% | lossless |
| Jeeves-Small-95M | q_proj / ffn.down | 331 776 / 884 736 | 78.23% / 77.13% | 66.6% / 66.0% | lossless |
| distilgpt2 | attn c_proj | 589 824 | 106.54% | 70.08% | lossless but bigger |
| BitNet-1.58-2B | linear (ternary) | 6 553 600 | 68.75% | 56.25% | lossless, 0 exceptions |
| BitNet-1.58-2B | output projection | 328 335 360 | 79.49% | 66.58% | lossless |
| Qwen2.5-0.5B | norm (1-D) | 896 | 69.20% | 60.33% | lossless |

- 32/32 tensors across 4 architectures keep exact parity; the ratio is exception-driven
  (`ratio ≈ (1.375 + 6·exc)/2`), and the worst case (distilgpt2 c_proj, 12.6% exceptions)
  makes the codec larger than BF16. Whisper-small weights also grow (193-315%, reported).
- BitNet ternary: Top7-3Bit is exactly 68.75% with zero exceptions; Base-243 costs
  1.75 b/w = 9.14x vs BF16 (not 30x), and 42.21% of the ternary weights are zero.
- Exact algebra on real Qwen q_proj: naive fp32 dot error 3.843e-05 (Kulisch eliminates
  it); Freivalds accepted 1000/1000 honest products and 0/1000 one-element forgeries.

## Negative results and limits

- **Spectral pruning on real weights.** On the Qwen `lm_head` the same machinery
  never wins: 0.27x-0.69x across `R_SUB` 16/32/64 and `VH_ETA` 1.01, 0.49x-0.65x
  after parallelizing the macro tier (one isolated run: 0.85x), with exact parity
  (`misses=0/16`) in every configuration (VERIFIED.md §7b). Pruning rates are
  data-dependent; the ~99.2% H16 page reduction holds on the dense unsorted test
  data, not on real weights.
- **Fused GEMV on one thread.** 628.98 ms fused vs 386.58 ms dense (1.63x slower):
  decompression costs more than the 23% of bandwidth it saves. At 4 threads it is
  only marginally faster (216.12 ms vs 242.51 ms, 0.89x), and that gain is
  fragile. Decode throughput here is 0.36 GB/s (1T), which differs from the
  1.35 GB/s measured by `xeno_verify --weights`; different harness, so the
  figure carries that caveat.
- **Codec path cannot accelerate dense inference.** Qwen2.5-0.5B fp32 runs at
  3.84 tok/s; the compressed BF16 weights are 0.75 GB and single-thread decode is
  1.35 GB/s, giving a ceiling of ~0.55 s/token ≈ 1.8 tok/s, below the dense
  baseline. Verdict: on this node XENO is a RAM/VRAM saver (×0.77 in BF16), not an
  inference accelerator for a dense model.
- **Horizon-Jump is horizon-counted.** It credits `L` tokens per jump when `Neff`
  crosses a threshold; it is not multi-token generation that was accepted and
  verified.
- **Base-243's 30.1x is data-specific.** It holds for this ~75% zero-block data;
  on dense ternary (BitNet 1.58b) the format costs 14 bytes per 64 weights =
  1.75 b/w ≈ 9.1x vs BF16.

## What was NOT verified

- **CUDA / T4 (`sm_75`):** there is no GPU and no nvcc on this machine; the kernel
  only exists in `notebooks/qwen4_xeno_colab_t4.ipynb` and has never run here.
- **Unsourced AI Studio blocks:** `v6 tANS`, `XENO-LOCAL-KRR`, `XENO-SYNAPSE-LORA`,
  MPPI, Heston, CRISPR and the like have no source in the repo and remain claims.
  The `608 866 tok/s` figure is not reproduced, and the general `30x` claim for
  Base-243 on BitNet is false as stated.
- **ASAN/UBSAN locally:** MinGW provides no libasan/libubsan. Sanitizers run only
  in CI and Colab; the `rc = 0` from the AI Studio log was not re-checked locally.
- Model IDs (`Qwen/Qwen4-35B-A3B`, `unsloth/Qwen4-35B-A3B-GGUF`,
  `Qwen/Qwen2.5-3B-Instruct`) answer HTTP 200, but their contents were not
  downloaded or executed here.
