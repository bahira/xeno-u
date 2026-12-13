# Blocked items (M5)

What cannot be done on this node, why, and what would unblock it. Everything else in the
repo has a verdict in `docs/VERIFIED.md`.

| Item | Status | Why blocked | Unblocked by |
|---|---|---|---|
| CUDA kernel `sm_75` | UNVERIFIABLE | no GPU / nvcc on this machine | a Colab T4 run of `notebooks/qwen4_xeno_colab_t4.ipynb` |
| `v6 tANS`, `XENO-LOCAL-KRR`, `XENO-SYNAPSE-LORA`, MPPI, Heston, CRISPR, GIGA-1B/BITBUCKET, Plato's Key, Kokoro, SCHRODINGER-FLOW, NetLSD, zram telemetry | UNVERIFIABLE | only exist as claims in the AI Studio logs; no source was provided | Bahira sends the AI Studio source of one block |
| ASAN/UBSAN locally | UNVERIFIABLE locally | MinGW has no libasan/libubsan | already covered by GitHub CI (ubuntu, gcc + clang) |
| llama.cpp Q4 baseline | DONE | measured with `llama-bench` (VERIFIED.md §5) | - |
| LiquidAI/LFM2.5-2.6B, Qwen3.5-2B, Qwen4-35B-A3B, gemma-4-E2B, opt-350m, laya | UNVERIFIABLE today | only metadata cached, weights absent; no download in this session | weights present in the HF cache (or an explicit download) |
| GGUF models (Qwen3.5-0.8B, Qwen3.8-2B-Distill, Bitnet-Llama-105M) | BLOCKED on the CPU path | the Qwen3.8-2B GGUF now measures cleanly on the Vulkan (Intel iGPU) backend (pp512 17.26 t/s, tg128 2.59 t/s; `docs/goal/gguf-qwen38.md`), replacing the old under-load numbers; but `llama-bench` still produces nothing on CPU alone (`-dev CPU` rejected, `-ngl 0` exit 1). `Qwen3.5-0.8B-UD-Q4_K_XL.gguf` still exits 1 | an updated llama.cpp build with a working CPU backend |
| Codec-extra agent (whisper/NLI/distilbert/Qwen2 vs 2.5) | DONE | relaunched; report in `docs/goal/codec-extra.md` (all tensors parity exact; whisper measured from the hand-parsed CTranslate2 dumps) | - |

## Needs a GPU / a bigger machine (item #50)

These are not "unknown": they are known-doable but physically out of reach on this node
(i7-7660U, 2 cores / 4 threads, no GPU). Each one would be unblocked by the hardware named.

| Item | Needs | Why this node cannot |
|---|---|---|
| CUDA kernel `sm_75` parity + speed | an NVIDIA GPU (T4) + nvcc | no GPU, no CUDA toolkit; only the CPU (AVX2) path is testable here |
| T4 numbers of the Triton/numeric-invariants paper | a T4 with Triton | the paper's numbers are GPU-kernel latencies; no GPU here |
| Qwen4-35B-A3B (and any >2 GB model) end-to-end run | >= 16 GB free RAM or a GPU | 35B weights do not fit; even IQ2 needs more than this machine has free |
| B16 / batched-throughput claims at scale | more cores or a GPU | 2 cores: batch-16 GEMM timings are noisy and not representative |
| Video generation for the README | credits on the generation key | the key has no credits (`Insufficient credits`); not a hardware limit |


Rule: an item leaves this table only with a cited output (log line, file, or command
result), never because the text around it changed.
