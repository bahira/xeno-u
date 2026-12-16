# T4 GPU measurements (Colab, Tesla T4 sm_75) - the GPU half, finally measured

Source: `qwen4_xeno_t4_masterpiece_v3 (3).ipynb` run by the user on Colab, outputs read
from the file. GPU: Tesla T4, compute 7.5, 15.64 GB VRAM, 40 SMs, 2 CPU cores.
Every number below comes from that run; nothing is extrapolated.

## GPU vs GPU: XENO against cuBLAS and the raw BF16 kernel (same T4, same matrix)

Source: `notebooks/xeno_gpu_vs_cublas_t4.ipynb` executed on Colab. cuBLAS = torch bf16
matmul (the standard GPU path); raw = the notebook's hand-written BF16 CUDA GEMV; XENO =
the fused v3 CSR GEMV on compressed weights. Same weights, same vector, same process.

| shape | cuBLAS | raw BF16 | XENO v3 | XENO/cuBLAS | XENO/raw |
|---|---:|---:|---:|---:|---:|
| 4096 x 4096 (33.6 MB, XENO 73.0 %) | 0.1402 ms (239.4 GB/s) | 0.1437 ms (233.5 GB/s) | 0.2590 ms (equiv 129.5, DRAM 94.6 GB/s) | 0.54x | 0.56x |
| lm_head 151936 x 896 (272.3 MB, XENO 74.4 %) | 1.7532 ms (155.3 GB/s) | 1.2717 ms (214.1 GB/s) | 2.6433 ms (equiv 103.0, DRAM 76.6 GB/s) | 0.66x | 0.48x |

VERDICT FALSE: on a T4, the XENO fused GEMV is slower than both cuBLAS and the raw BF16
kernel on both shapes, even though it reads 25-27 % fewer DRAM bytes. The decode work
exceeds the bandwidth saved. Accuracy is float-level (`max|XENO - raw|` 3.6e-07 to 7.2e-07;
the 7e-03 to 1e-02 gap to cuBLAS is cuBLAS returning bf16 while XENO accumulates in float).

Decode alone vs a plain bf16 copy (67.1 MB, 32M weights, XENO 75.1 %): copy 0.5772 ms
(232.5 GB/s of read+write traffic) vs XENO decode v2 0.8886 ms total (75.5 GB/s out, core
0.4953 ms = 135.5 GB/s). The decode core moves its bytes at roughly copy-level DRAM
efficiency, but the total path is 0.65x of the copy.

## Decode throughput: GPU decode is 41-71x the CPU (but not faster than a plain read)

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

## xnt-gpu: the `.xnt` CUDA decoder on the T4 (first GPU run ever)

`xnt-gpu/notebooks/T4_verify.ipynb` executed on Colab (xeno-2765 `50f62b8`, xnt-gpu `af9d247`):
the `sm_75` kernel builds, the Python mirror matches the CPU codec bit-exactly on all modes
(v7, v7e, raw, noise), but the CUDA kernel itself **fails** on the first real tensor
(`layers.17.linear_attn.in_proj_qkv.weight`, 1024 blocks) with `CUDA error: misaligned address`
(rc 716).

Cause, by reading the kernel: the `.xnt` payload is a byte stream with arbitrary block offsets,
so the packed headers and the 3-byte exception records were dereferenced at unaligned
addresses - a 2/4-byte load there faults on CUDA. First fix (`9e56e95`: aligned shared header
copy, byte-wise exceptions) was syntax-checked but the T4 run at `9e56e95` failed with the same
`misaligned address` - so there is at least one more source. Second fix (`937aec2`): the
`sym[v] = tid` fill over `[cum[s], cum[s]+freq)` is memset-like, nvcc vectorizes it into 16-byte
shared stores, and `cum[s]` is arbitrary -> misaligned shared store. Kept byte-wise with a
`volatile` pointer.

VERDICT TRUE for the diagnosis class (unaligned multi-byte accesses on a byte-stream payload,
mirror passing while the kernel faults); UNVERIFIABLE for the fixes until a T4 run says PASS.
The notebook was regenerated (`b4fd0b1`): it now runs `compute-sanitizer --tool memcheck` on one
block automatically when step 5 fails. On the next run the sanitizer named the real fault:
`Invalid __global__ read of size 8 bytes at xnt_decode_blocks_kernel+0x60`, i.e. `offsets[b]`
(a `uint64` load) at an odd address - `np.ascontiguousarray` on a `frombuffer` view of an mmap
slice returns the SAME unaligned buffer. So the root cause was in the test harness, not in the
kernel; fixed at `b8704df` (force a copy for both payload and offsets). The two kernel changes
(`9e56e95`, `937aec2`) were defensive, not the cause - kept because they remove real hazards.
The next run (`b8704df`) removed the misalignment and the sanitizer then reported the same
8-byte read as `out of bounds`: the harness was passing HOST pointers to a CUDA kernel (the
aligned heap address is simply not GPU-accessible). Fixed at `5d49455` by moving the buffers
with torch tensors and copying the outputs back. The kernel itself has never been shown to be
wrong - every failure so far was in the harness.
VERDICT TRUE for the root cause (host pointers, named by the sanitizer); UNVERIFIABLE for the
kernel's correctness until the rerun at `5d49455`.

**Rerun at `5d49455`: `cuda_verify: PASS`** - 16 777 216 valeurs bit-exactes sur 1024 blocs
(mode 1, v7e), CUDA 0.09 s (0.357 GB/s) contre CPU 0.36 s (0.092 GB/s), soit 3.9x. C'est la
première vérification GPU du décodeur `.xnt`. Le débit reste loin des 76 GB/s du kernel Top7
(`t4-gpu.md` ci-dessus) : ce chemin décode un bloc par thread-block avec un range coder
sériel, c'est la parallélisation qui limite, pas la bande passante.

Piste débit appliquée ensuite (`62f19d6`) : la mémoire partagée était le limiteur d'occupation
(28 KB/bloc -> 2 blocs par SM sur une T4). Le mode 3 emballe maintenant ses 4 flux de range
decoders en 8 KB qui partagent le buffer avec `nib`, et décode directement depuis cet
emballage : ~12 KB/bloc -> ~5 blocs/SM, soit 2.5x plus de décodeurs sériels en vol. Les
maths d'index ont été validées en Python (16384/16384 positions), la syntaxe avec des stubs
g++, mais **pas encore mesuré sur T4**.

## Tokens/s on the T4: which toggle actually multiplies throughput

Source: `notebooks/xeno_t4_tokens_per_second.ipynb` executed on Colab (Qwen2.5-0.5B/3B,
greedy, warmup + median of 3).

| configuration | tok/s | reading |
|---|---:|---|
| 0.5B SDPA | 36.49 | baseline |
| 0.5B eager attention | 29.49 | SDPA is 1.24x faster |
| 0.5B torch.compile | 33.30 | 0.91x - slower than SDPA on this model |
| 0.5B batch 1 / 4 / 8 | 35.41 / 138.51 / 161.19 | 3.9x and 4.55x total throughput |
| per-sequence at batch 8 | 20.15 | latency per sequence collapses |
| 3B fp16 | 23.64 | peak VRAM 7.17 GB |

VERDICT TRUE: batching is the only large multiplier (3.9x at B=4, 4.55x at B=8).
VERDICT FALSE: torch.compile helps (0.91x). NF4 and speculative decoding have no numbers yet
(the NF4 cell failed on a missing bitsandbytes; the notebook now installs it and guards the cell).

## What failed in the run

The llama.cpp cell was interrupted and the Qwen4 generation tests then failed with
code 127 (`timeout: failed to run command ''`) because `/tmp/llama_bin_path.txt` was never
written - no Qwen4 text generation in this run. The UD-IQ2_XXS GGUF (11.9 + 11.5 GB) did
download. That is an infrastructure failure of the notebook, not a measurement.

## Limits

- One shard of 33 for the real-weight audit; the GEMV is one tensor.
- The GEMV/decoder benchmarks are synthetic tensors for the kernel numbers.
- Timings are Colab-T4 numbers, single runs; the ratios are stable, the absolute GB/s less so.
