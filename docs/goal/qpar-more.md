# Query-parallel spectral pruning across models and dims (QPAR-2)

Built from the repo source `xeno_spectral_lmhead.c` (commit HEAD, read-only) with:

```
gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 xeno_spectral_lmhead.c -lm -o <temp>\sl_default.exe
gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 -DXENO_EXPERIMENT_QPAR -DXENO_EXPERIMENT_UNION xeno_spectral_lmhead.c -lm -o <temp>\sl_qpar.exe
```

Both compiled clean (`-Werror`). Binaries and logs live in `C:\Users\Yuri\AppData\Local\Temp\opencode\qpar2\`
(`qwen_qpar_*.log` from the interactive runs, `bitnet_qpar_*.log`, `qwen_default_1.log`, `bitnet_default_1.log`).
i7-7660U, 4 OpenMP threads. **Timings are noisy** (Dense B=1 alone swings 56.8–101.2 ms/tok on the same tensor);
only `eval%`, `misses` and the union row count are deterministic.

## Qwen2.5-0.5B lm_head (V=151936, D=896)

`sl_qpar.exe --weights lm_head.f32 151936 896`, run 1:

```
=== Real LM-head: C:\Users\Yuri\AppData\Local\Temp\opencode\xeno-weights\lm_head.f32 (V=151936, D=896) ===
  Build (SVD32 + Cluster + DualBounds): 29815.0 ms (SpecIdx=5.56 MiB vs Dense=129.83 MiB)
  Dense INT8 B=1       : 56.812 ms/tok (   17.6 tok/s) [baseline 1.00x]
  NEW Spectral-32D BVH : 64.750 ms/tok (   15.4 tok/s) |  0.88x | eval=61.688% | misses=0/16
  Spectral-32D query-par : 25.250 ms/tok (   39.6 tok/s) |  2.25x | argmax mismatches=0/16
  Dense Batch-16 GEMM    :  9.750 ms/tok (  102.6 tok/s) | qpar spectral vs B16:  0.39x
  Oracle union probe     : 22.000 ms | rows prunable for ALL 16 queries: 13402/151936 (8.82%)
```

Run 2:

```
  Build (SVD32 + Cluster + DualBounds): 45122.0 ms (SpecIdx=5.56 MiB vs Dense=129.83 MiB)
  Dense INT8 B=1       : 101.188 ms/tok (    9.9 tok/s) [baseline 1.00x]
  NEW Spectral-32D BVH : 193.312 ms/tok (    5.2 tok/s) |  0.52x | eval=61.688% | misses=0/16
  Spectral-32D query-par : 112.500 ms/tok (    8.9 tok/s) |  0.90x | argmax mismatches=0/16
  Dense Batch-16 GEMM    : 15.688 ms/tok (   63.7 tok/s) | qpar spectral vs B16:  0.14x
  Oracle union probe     : 127.000 ms | rows prunable for ALL 16 queries: 13402/151936 (8.82%)
```

Run 3:

```
  Build (SVD32 + Cluster + DualBounds): 50624.0 ms (SpecIdx=5.56 MiB vs Dense=129.83 MiB)
  Dense INT8 B=1       : 76.750 ms/tok (   13.0 tok/s) [baseline 1.00x]
  NEW Spectral-32D BVH : 134.062 ms/tok (    7.5 tok/s) |  0.57x | eval=61.688% | misses=0/16
  Spectral-32D query-par : 99.812 ms/tok (   10.0 tok/s) |  0.77x | argmax mismatches=0/16
  Dense Batch-16 GEMM    : 26.812 ms/tok (   37.3 tok/s) | qpar spectral vs B16:  0.27x
  Oracle union probe     : 36.000 ms | rows prunable for ALL 16 queries: 13402/151936 (8.82%)
```

### Sequential reference (`sl_default.exe --weights lm_head.f32 151936 896`, once)

```
  Dense INT8 B=1       : 78.375 ms/tok (   12.8 tok/s) [baseline 1.00x]
  NEW Spectral-32D BVH : 118.375 ms/tok (    8.4 tok/s) |  0.66x | eval=61.688% | misses=0/16
```

## BitNet-b1.58-2B embed_tokens / output projection (V=128256, D=2560)

`sl_qpar.exe --weights bitnet\embed_tokens.f32 128256 2560`, run 1:

```
=== Real LM-head: C:\Users\Yuri\AppData\Local\Temp\opencode\bitnet\embed_tokens.f32 (V=128256, D=2560) ===
  Build (SVD32 + Cluster + DualBounds): 70914.0 ms (SpecIdx=4.69 MiB vs Dense=313.12 MiB)
  Dense INT8 B=1       : 49.812 ms/tok (   20.1 tok/s) [baseline 1.00x]
  NEW Spectral-32D BVH : 63.000 ms/tok (   15.9 tok/s) |  0.79x | eval=52.713% | misses=0/16
  Spectral-32D query-par : 42.562 ms/tok (   23.5 tok/s) |  1.17x | argmax mismatches=0/16
  Dense Batch-16 GEMM    : 15.188 ms/tok (   65.8 tok/s) | qpar spectral vs B16:  0.36x
  Oracle union probe     : 22.000 ms | rows prunable for ALL 16 queries: 9356/128256 (7.29%)
```

Run 2:

```
  Build (SVD32 + Cluster + DualBounds): 72254.0 ms (SpecIdx=4.69 MiB vs Dense=313.12 MiB)
  Dense INT8 B=1       : 88.875 ms/tok (   11.3 tok/s) [baseline 1.00x]
  NEW Spectral-32D BVH : 112.812 ms/tok (    8.9 tok/s) |  0.79x | eval=52.713% | misses=0/16
  Spectral-32D query-par : 58.375 ms/tok (   17.1 tok/s) |  1.52x | argmax mismatches=0/16
  Dense Batch-16 GEMM    : 30.688 ms/tok (   32.6 tok/s) | qpar spectral vs B16:  0.53x
  Oracle union probe     : 26.000 ms | rows prunable for ALL 16 queries: 9356/128256 (7.29%)
```

Run 3:

```
  Build (SVD32 + Cluster + DualBounds): 86011.0 ms (SpecIdx=4.69 MiB vs Dense=313.12 MiB)
  Dense INT8 B=1       : 63.500 ms/tok (   15.7 tok/s) [baseline 1.00x]
  NEW Spectral-32D BVH : 95.500 ms/tok (   10.5 tok/s) |  0.66x | eval=52.713% | misses=0/16
  Spectral-32D query-par : 55.562 ms/tok (   18.0 tok/s) |  1.14x | argmax mismatches=0/16
  Dense Batch-16 GEMM    : 21.938 ms/tok (   45.6 tok/s) | qpar spectral vs B16:  0.39x
  Oracle union probe     : 22.000 ms | rows prunable for ALL 16 queries: 9356/128256 (7.29%)
```

### Sequential reference (`sl_default.exe --weights embed_tokens.f32 128256 2560`, once)

```
  Dense INT8 B=1       : 44.125 ms/tok (   22.7 tok/s) [baseline 1.00x]
  NEW Spectral-32D BVH : 55.250 ms/tok (   18.1 tok/s) |  0.80x | eval=52.713% | misses=0/16
```

## Medians (3 qpar runs each)

| Model | D | qpar ms/tok (3 runs) | **median vs Dense B=1** | **median vs Dense B16** | Union % | eval % |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B lm_head | 896 | 25.250 / 112.500 / 99.812 | **0.90x** (2.25 / 0.90 / 0.77) | **0.27x** (0.39 / 0.14 / 0.27) | 8.82 % (13402/151936) | 61.688 % |
| BitNet-2B embed | 2560 | 42.562 / 58.375 / 55.562 | **1.17x** (1.17 / 1.52 / 1.14) | **0.39x** (0.36 / 0.53 / 0.39) | 7.29 % (9356/128256) | 52.713 % |

Sequential spectral (one run each, for the qpar-vs-sequential contrast):
Qwen 0.66x, BitNet 0.80x. Argmax mismatches = 0/16 in every run; union row count identical in all runs of a model.

## Verdict

- **Is the qpar gain robust across models and dims? Not to Dense B=1.** BitNet D=2560: median 1.17x, 3/3 runs > 1. Qwen D=896: median 0.90x, 1/3 runs > 1 (a single lucky 2.25x). Combined with §7c's Qwen median of 1.31x on a lighter machine, the honest statement is: qpar beats sequential spectral (0.66x/0.80x here) and *can* beat Dense B=1, but the sign flips between models and runs on this loaded node. It is not a robust win.
- **Against Dense Batch-16 it loses everywhere**: 0.27x (Qwen) and 0.39x (BitNet) medians, best-case 0.53x. Batched prefill stays 2-4x faster than spectral qpar.
- **Union % is similar on both models**: 8.82 % (Qwen f32-dense head) vs 7.29 % (BitNet ternary). Ternary weights do not make the 16-query oracle union more prunable here; if anything slightly less. Note the union probe uses exact dense maxima as thresholds, so these are upper bounds: at most ~8 % of rows can be skipped for all 16 queries at once, which is why batch-pruning this way has little headroom.
- Build time dominates (`30-86 s` per run, SVD32 + clustering) and is not included in the per-token figures.

Shortcuts / risks: one default-binary run per model (sequential reference is indicative, not a median); timings vary by up to ~2x run-to-run on this 2-core machine; the BitNet tensor is the tied embedding used as output projection, not a separate lm_head.
