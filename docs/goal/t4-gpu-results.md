# T4 GPU measurements (Colab, Tesla T4 sm_75) - the GPU half, finally measured

Source: `qwen4_xeno_t4_masterpiece_v3 (3).ipynb` run by the user on Colab, outputs read
from the file. GPU: Tesla T4, compute 7.5, 15.64 GB VRAM, 40 SMs, 2 CPU cores.
Every number below comes from that run; nothing is extrapolated.

## Decode throughput: the compressed path wins on GPU

Top7-3Bit decode, CPU AVX2 vs GPU v2 (uint4 + shared memory + SHF.R), parity verified:

| N | ratio | CPU AVX2 | GPU v1 | GPU v2 total | GPU v2 core | speedup vs CPU |
|---:|---:|---:|---:|---:|---:|---:|
| 8M | 75.14 % | 1.09 GB/s | 45.76 GB/s | 76.75 GB/s | 138.7 GB/s | 70.6x |
| 32M | 75.12 % | 1.84 GB/s | 55.30 GB/s | 76.01 GB/s | 139.0 GB/s | 41.4x |

This answers the memory-bound question from `notebooks/xeno_t4_memory_bound.ipynb`: a GPU
decode reachable ~76-139 GB/s is far above the ~1-3 GB/s a CPU gives, and on a 320 GB/s T4
it is the regime where a compressed weight stream can pay off. VERDICT TRUE: the GPU decode
throughput is no longer the bottleneck.

## Fused XENO GEMV v3 (zero materialization, 1 kernel, 0 atomics)

4096 x 4096 synthetic: raw BF16 33.55 MB vs XENO CSR 24.51 MB (-27 % DRAM traffic);
raw 0.1233 ms (272.09 GB/s) vs XENO 0.1373 ms (equivalent BF16 244.43 GB/s), max_abs_err 7.15e-07.
Real Qwen4 tensor (`layers.0.mlp.experts.down_proj`): raw 0.1252 ms (268.08 GB/s) vs XENO
0.1614 ms (207.89 GB/s), 25.26 MB (-24.7 % DRAM), max_err 9.54e-07.

VERDICT TRUE that it reads less DRAM; VERDICT FALSE that it is faster: the fused GEMV is
slower than raw BF16 on both (0.1373 vs 0.1233 ms, 0.1614 vs 0.1252 ms) - the decode work
costs more than the bandwidth saved at this size. It is exact (error ~1e-6, float level).

## Real Qwen4 shard through the codec, CPU and GPU

Shard 12 (3.76 GB), five tensors: Shannon 66.02-66.26 %, exceptions 3.05-3.25 %, exact=True
everywhere; CPU decode 2.19-3.48 GB/s, GPU decode 72.64-73.22 GB/s. Freivalds F_M61:
honest=1, 1bit_cheat=0. Matches the earlier partial run (same shard, same ratios).

## Associative int64 exponent bucketing (bit-exact across thread counts)

FP32 naive 1T vs 8T: drift 1.222e-01; XENO int64 buckets: drift 0.0, IEEE754 hex
0xC48D1C7E identical (bit_exact=True). VERDICT TRUE: the summation is order-independent.

## Model-level VRAM (Qwen2.5-3B on the T4, generation)

| configuration | tok/s | peak VRAM |
|---|---:|---:|
| normal fp16 | 16.25 | 6.30 GB |
| NF4 quantized | 10.81 | 2.24 GB |

XENO audit of the same weights: raw BF16 6.17 GB -> Top7 5.04 GB (81.71 %), Shannon
floor 4.12 GB (66.69 %). The XENO generation number is not in the outputs (the run stops
before it), so the VRAM/speed duel is 2 of 3 columns.

## What failed in the run

The llama.cpp cell was interrupted and the Qwen4 generation tests then failed with
code 127 (`timeout: failed to run command ''`) because `/tmp/llama_bin_path.txt` was never
written - no Qwen4 text generation in this run. The UD-IQ2_XXS GGUF (11.9 + 11.5 GB) did
download. That is an infrastructure failure of the notebook, not a measurement.

## Limits

- One shard of 33 for the real-weight audit; the GEMV is one tensor.
- The GEMV/decoder benchmarks are synthetic tensors for the kernel numbers.
- Timings are Colab-T4 numbers, single runs; the ratios are stable, the absolute GB/s less so.
