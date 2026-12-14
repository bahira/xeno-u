# xeno-u

Exact pruning, lossless compression and algebraic verification for CPU inference, in C99/AVX2: never read data that cannot win, and audit every number.

![CI](https://github.com/bahira/xeno-u/actions/workflows/ci.yml/badge.svg)

![xeno-u overview](docs/readme-hero.svg)

The idea in three lines: exact mathematical bounds (Parseval, BVH, box/ball, batched triangle) eliminate pages and neurons without ever changing the result; lossless BF16 codecs (`memcmp == 0`) shrink what remains; a proof ledger [`docs/VERIFIED.md`](docs/VERIFIED.md) records every exact output, its command and its limits. Anything not in it has not been verified.

## Quick start

```
gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c11 \
    xeno_omega_complete.c -lm -o xeno_omega_complete
./xeno_omega_complete --quick     # ALL_PASS_BIT_EXACT
```

The full test (1M Attn × 524K FFN) takes a few minutes on 2 cores; `--quick` is the CI/ASAN configuration.

### CLI (`tools/xeno_cli.py`)

```
python tools/xeno_cli.py codec-check    weights.u16 --lib libxeno_codec.dll
python tools/xeno_cli.py codec-compress weights.u16 out.xeno --lib libxeno_codec.dll
python tools/xeno_cli.py lmhead W.f32 151936 896 --lib libxeno_lmhead.dll
python tools/xeno_cli.py --build-help
```

`codec-check` compresses, decompresses and compares (`memcmp`) a bf16 tensor file, printing the ratio;
`lmhead` compares the dense and the exact spectral argmax on the real lm_head and prints the rows
evaluated. On Windows, a DLL built with `-fopenmp` also needs MinGW's `libgomp-1.dll` on the DLL search
path; without OpenMP the header falls back to a serial build (`XENO_OMP_THREADS() = 1`), which ctypes
loads with no extra dependency.

![--quick run, real log lines](docs/readme-demo.gif)

The animated demo replays the real `--quick` output (`docs/make_demo_gif.py` rebuilds it from those log lines).

## Files

| File | Purpose |
|---|---|
| `xeno_omega_complete.c` | Single-file build: FOULEK v10 + exact algebra + OMEGA engine. `--quick` and FULL modes. |
| `xeno_omega.c` | OMEGA engine alone: Parseval-16D, Shared-BVH Batch-16, exact ReLU FFN, Horizon-Jump. Sizes overridable (`-DN_KV=…`). |
| `xeno_foulek.c` | FOULEK v10 codecs: context audit H(E,M), WAVE φ16, Base-243, FWHT64-Q2. |
| `xeno_verify.c` | Lossless Top7-3Bit, split-plane Shannon bound, Freivalds F(2^61−1). `--weights file.f32` mode. |
| `xeno_gemv_bench.c` | GEMV: fused decode+dot vs raw BF16 read, 1T/4T decode. |
| `xeno_spectral_lmhead.c` | Exact LM-head: rank-32 spectral SVD + 3-level BVH, compared to a dense INT8 oracle. |
| `xeno_macro_dinkelbach_1m.c` | 1M × 64D: macro BVH, FWHT-64 (Parseval check), exact softmax (Dinkelbach). |

## Verified results (i7-7660U, 2 cores / 4 threads)

| Measurement | Result | Status |
|---|---|---|
| OMEGA 1M × 524K: parity vs dense | Att_open 525/66826 (0.79 %), err 8.3e-07 · FFN 543/34185 (1.59 %), err 5.4e-06 | exact |
| Consolidated `--quick` / FULL | `ALL_PASS_BIT_EXACT`, same errors (8.345e-07 / 5.424e-06) | exact |
| Top7-3Bit on real Qwen output projection (embed_tokens, tied) | 76.74 % of BF16, bit-exact over 136M weights | lossless |
| Top7-3Bit cross-architecture (4 models, 32 tensors) | parity 32/32; 76–86 % typical; worst 106.54 % (distilgpt2 c_proj, dense exceptions) | lossless, ratio data-dependent |
| FOULEK-WAVE / Base-243 / FWHT-Q2 | 26.80 % · 3.32 % · MSE ÷ 17.53 | 2 lossless, 1 lossy |
| Fused GEMV vs raw BF16 | 1T: 1.63× slower · 4T: 0.89× (11 % faster) | marginal |
| Qwen2.5-0.5B fp32 CPU (baseline) | 3.84 tok/s decode, 0.695 s prefill | reference |
| llama.cpp Q4_K_M CPU (same model) | 6.97–8.95 tok/s decode (≥1.8× the fp32 baseline) | reference |
| Spectral pruning on real lm_head | 0.27×–0.69× for R_SUB ∈ {16,32,64}; 0.49×–0.65× with the macro tier parallelized | loses |
| Query-parallel spectral pruning (16 queries on 4 threads) | ~1.3× median over 16 runs but not robust (3/16 below 1), exact argmax | wins vs dense B=1 only, sometimes; 0.14–0.39× vs Batch-16 |
| Paired qpar vs dense (exact sign test, bootstrap CI) | 7/7 runs faster (4 Qwen, 3 BitNet); p = 0.125 / 0.25; median 1.79× / 1.17×, CI [1.21, 2.80] / [1.14, 1.52] | consistent, not significant (too few runs) |
| Spectral pruning on real hidden states (Qwen2.5-0.5B) | argmax exact 90/90 vs the C INT8 oracle; 97.6–98.7 % of rows evaluated; 0.79× vs C dense INT8 | exact but loses |
| XENO GPU decode on a T4 (Colab) | 76.75 / 76.01 GB/s out (138.7 / 139.0 GB/s core) vs 1.09 / 1.84 GB/s CPU, parity exact | 70.6× / 41.4× the CPU |
| Fused XENO GEMV v3 vs cuBLAS on a T4 | 0.54× (4096²) and 0.66× (real lm_head) of cuBLAS, 0.56× / 0.48× of the raw BF16 kernel, despite −25/−27 % DRAM | loses on GPU |
| XPv4 on a real Qwen KV cache (layer 0) | cosine 0.999974, relative error 0.73 %, argmax 8/14 heads | approximate: not an exact router |
| Associative int64 bucketing (1T vs 8T) | bit-exact (IEEE754 hex equal); naive FP32 drifts by 0.122 | exact |
| XL (xeno-lang) port of the Top7 decode | bit-exact vs the AVX2 reference, but 0.84× its speed | no gain |

Pruning ratios are data-dependent: on real weights the spectral pruning is ineffective (0.91× on lm_head). Throughputs depend on the machine; parity does not.

## Known limits

- Gains depend on data structure; on real weights pruning does not win (0.91×).
- ASAN/UBSAN is impossible locally (MinGW has no libasan): CI and Colab only.
- The CUDA `sm_75` kernel has never run here (no GPU); see `notebooks/`. On a Colab T4 the GPU decode reaches 76-139 GB/s (vs 1-3 GB/s CPU), exact, but the fused GEMV is still slower than raw BF16 (docs/goal/t4-gpu-results.md).
- Horizon-Jump counts `L` tokens when `Neff` crosses a threshold: "horizon-counted" throughput, not validated tokens.
- Absolute `tok/s` from one AI Studio log do not reproduce on another machine; parity ratios do.

## Tooling

Every binary builds with `gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror` (`-std=c99`, or `-std=c11` for `xeno_omega_complete.c`). Tested with GCC 15.2.0 (MinGW-w64); CI compiles with gcc and clang on ubuntu-latest, with ASAN/UBSAN.

## License

MIT.
