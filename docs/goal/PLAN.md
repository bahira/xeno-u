# GOAL round: local subspaces (does per-cluster rank-32 fix the loose bounds?)

Objective: the global rank-32 subspace captures only 24.05% of the output-projection
energy (docs/goal/spectrum.md), which explains why spectral pruning loses on real weights
(61.688% of rows still evaluated). Hypothesis: within a tight cluster of rows, a local
rank-32 subspace captures far more energy, so per-cluster bounds would prune much more.
Done when: measured, and either a local-subspace C experiment runs with exact parity and a
better eval%, or the idea is falsified with numbers.

| # | Milestone | Done when | Type |
|---|---|---|---|
| L1 | Local rank-32 energy per cluster (numpy, k-means k=64) | energy curve per cluster vs the global 24.05% | quick win |
| L2 | Simulate the row pre-screen with local subspaces | survivor count vs the measured 61.688% | quick win |
| L3 | If L2 is much lower: per-cluster subspace in C behind a define | parity exact + eval% measured on the real lm_head | breakthrough attempt |
| L4 | Report and commit | docs/goal/local-subspace.md with every run | housekeeping |

Parallel agents (independent, non-overlapping):
- W1: re-verify the whisper codec claim (no dump was kept).
- W2: per-layer SVD energy of q_proj on Qwen2.5. DONE: L0 84.04% is an outlier, L5/L11/L12/L23 = 28.65/39.00/30.09/33.69%; only k_proj (95.21%) justifies a high rank (`docs/goal/layer-svd.md`).

# GOAL: MUST-HAVE experiments on the models already on this machine

Objective: extract every inédit/innovant/précurseur result possible from what is already
downloaded, respecting the machine (i7-7660U: 2 cores / 4 threads, 16 GB RAM, Windows,
MinGW GCC 15.2.0, AVX2, no GPU/CUDA, no clang locally). An item counts only when a run
backs its number. Parity, ratios and errors are deterministic; timings are noisy.

## Inventory (what is really on disk)

Weights downloaded (HF cache): Qwen2.5-0.5B, Qwen2.5-0.5B-Instruct, Qwen2-0.5B-Instruct,
microsoft/bitnet-b1.58-2B-4T (real ternary), Jeeves-Small-95M (D=576), opt-125m,
distilgpt2, faster-whisper-small, nli-MiniLM2-L6-H768, distilbert-sst2, glublm-36m,
Qwen3.5-0.8B-GGUF, Qwen3.8-2B-Distill-GGUF, Bitnet-Llama-105M.
Metadata only (weights absent, nothing downloaded): LiquidAI/LFM2.5-2.6B (the "LiquidLM"
check), Qwen3.5-2B, Qwen4-35B-A3B, gemma-4-E2B, opt-350m, laya.
Datasets cached: glue, bounding/ag_news, wikitext, gsm8k, imdb, cifar10, emotions, and more.

## TOP 10

| # | Item | Status |
|---|---|---|
| 1 | BitNet-1.58-2B: real ternary codec (Base-243, Top7-3Bit, parity) | DONE (68.75% flat with 0 exc; zero fraction 42.21%; Base-243 = 9.14x, not 30x) |
| 2 | Codec matrix across architectures, 32 tensors | DONE (parity 32/32; worst 106.54%) |
| 3 | Shannon bound per tensor on the matrix | DONE (gap exception-driven) |
| 4 | Freivalds F(2^61-1) on real weight matrices | DONE (1000/1000 honest accepted, 0/1000 forgery) |
| 5 | Kulisch exact dot on real rows vs fp32 | DONE (naive fp32 error 3.843e-05 on real dots) |
| 6 | OMEGA pruning on BitNet ternary weights | DONE (embed 0.52x eval 52.7%; q_proj D=2560 0.96x; parity exact, still loses) |
| 7 | BitNet zero-block census | DONE (42.21% zeros, 2.448% all-zero blocks) |
| 8 | Query-parallel spectral pruning | DONE (median 1.31x vs B=1) |
| 9 | 17 GB exact search with a 34 MB index | DONE (504x) |
| 10 | Jeeves-Small-95M direct codec run | DONE (75.9-78.2%, parity TRUE) |

## TOP 25

| # | Item | Status |
|---|---|---|
| 11 | whisper-small encoder tensors through the codec | DONE (CTranslate2 fp16 parsed by hand; codec 66.29-73.76% on 4 tensors, parity exact; codec-extra.md) |
| 12 | NLI MiniLM cross-encoder tensors through the codec | DONE (66.35-67.27% on 3 tensors, parity exact; codec-extra.md) |
| 13 | distilbert SST-2 head: codec + algebra | DONE (65.50-66.60% on 3 tensors + head 66.24%, parity exact; tiny biases > 100%; codec-extra.md) |
| 14 | Qwen2-0.5B vs Qwen2.5-0.5B same-size comparison | DONE (embed 66.39 vs 66.41%, q_proj 67.59 vs 67.78%; codec-extra.md) |
| 15 | Per-layer ratio variance on Qwen (which layers compress best) | DONE (q_proj: min 66.91% L1, max 68.22% L16, spread 1.32 pt, std 0.40; codec-stats.md) |
| 16 | Exception histogram per tensor type | DONE (0.019-0.077% of weights; 3 B per exception, XenoV7Exc packed; codec-stats.md) |
| 17 | glublm-36m: smallest model, codec overhead vs payload | DONE (ONNX uint8 only: 100-104% raw, 65.7-66.1% dequantized bf16; a 640-weight norm = 1325%; codec-stats.md) |
| 18 | Combined codec on BitNet (ternary structure + Top7) | DONE (Base-243 1 418 774 B beats the packed 2-bit 1 638 400 B by 1.15x; Top7 9 011 200 B) |
| 19 | FOULEK H(E,M) context audit on real text tokens (cached datasets) | DONE (split gap ~4 b/token on real text vs 0.088 b/w on Gaussian weights) |
| 20 | Tail exactness (N not multiple of 8) on a real tensor slice | DONE (N=331773, Parity=TRUE, 78.23%) |
| 21 | Freivalds on a tampered real matrix | DONE (0/1000 forged accepted) |
| 22 | Kulisch throughput vs naive fp32 sum | DONE (error delta measured; exact vs 3.8e-05) |
| 23 | GGUF Qwen3.5-0.8B Q4 baseline via llama-bench | BLOCKED (llama-bench exits 1 on this GGUF; see blocked.md) |
| 24 | Determinism: same tensor twice -> identical bytes | DONE (identical output lines) |
| 25 | RESULTS.md real-model section | DONE (table of real tensors) |

## TOP 50

| # | Item | Status |
|---|---|---|
| 26 | Qwen3.8-2B-Distill GGUF bench | DONE on Vulkan (pp512 17.26 t/s, tg128 2.59 t/s); CPU path still blocked (gguf-qwen38.md) |
| 27 | Bitnet-Llama-105M: second ternary source | DONE (NOT ternary: F32 dense, 0.0007% zeros; codec 76.4-80.2%) |
| 28 | SVD rank spectrum of real embedding matrices (what rank-32 captures) | DONE (rank-32 = 24.05% energy; 90% needs rank 713; q_proj 84.04%) |
| 29 | Spectral pruning rank choice per model (32/48/64) | DONE (rank 48/64 add only +2.2/+4.3 pts on the embedding; per-tensor rank justified) |
| 30 | Query-parallel on a second model's output projection | DONE (BitNet median 1.17x, Qwen median 1.79x, 0/16 mismatches; top50.md) |
| 31 | Dense B16 vs spectral qpar on BitNet head | DONE (already in qpar-more.md: median 0.39x BitNet / 0.27x Qwen vs B16, best case 0.53x) |
| 32 | Codec + pruning combined: bytes read after pruning vs codec size | DONE (exact C survivor dump: 61.688%; 16 queries = 9.86x dense bytes, union floor 0.97x; codec-pruning.md) - CAVEAT: 61.688% is on synthetic queries; on real hidden states 97.8-98.0% of rows are evaluated (runner.md, long-context.md) and the spectral path measured 0.79x vs the C dense INT8 (27.3 vs 21.5 ms), so the pruning gain on real queries is a loss today; the lm_head share falls from 49% (L=128) to 7.4% (L=16k), so long context makes it less relevant, not more |
| 33 | Shannon-gap ranking across models | DONE (v7 codec 0.13-0.35 pt above Shannon for all 4 models; Top7-3Bit gaps 10-17 pt; shannon-gap.md) |
| 34 | Exception histogram per architecture | DONE (0.014-0.077% of weights on 5 architectures, norms 0; all blocks v7e4 but 3 raw; exception-hist.md) |
| 35 | Kulisch on attention outputs of a real forward | DONE (o_proj 100% of f32 dots wrong, q·k 100%; max abs 8.3e-06 / 2.0e-03; exact ref 0 mismatches vs Fraction; kulisch-attn.md) |
| 36 | Freivalds on every layer of one model | DONE (24 layers x 64 trials: honest 1536/1536, forged 0/1536; top50.md) |
| 37 | Tail cases for every tensor shape seen | DONE (18 shapes incl. N%8=2 and N%8=5: 18/18 exact; tail-shapes.md) |
| 38 | Codec determinism (same input twice) | DONE (payload + exceptions byte-identical, roundtrip exact; top50.md) |
| 39 | Tied vs untied output projection (Qwen tied, Jeeves untied) | DONE (Qwen tied: no lm_head tensor; Jeeves untied: explicit lm_head; top50.md) |
| 40 | fp16 vs fp32 source rounding effect (opt-125m is fp16) | DONE (87.3% of elements lose mantissa bits at BF16 rounding; codec 76.39%) |
| 41 | 1-D norm tensors through the codec | DONE (69.20%, exc 0, Parity=TRUE) |
| 42 | Largest tensor (Qwen embed, 544 MB) full audit | DONE (136.1M weights, 66.41% of bf16, roundtrip exact; top50.md) |
| 43 | Fused GEMV on Jeeves output projection | DONE (int8 dequant+dot fused: 1.61-1.93x, median 1.78x, reads 3.55x fewer bytes; gemv-jeeves.md) |
| 44 | Row-norm heavy-tail analysis of real weights | DONE (unimodal, CV 13%, excess kurtosis 1.04: not heavy-tailed) |
| 45 | Codec block-size sweep (needs a code change) | DONE (XENO_V7_BLK is redefined unguarded: not configurable as-is; guarded copy: 16384 beats 8192-2048 by 1.6-2.1 pt, 32768 only -0.15 pt on big tensors; N not a multiple crashes; block-exc-budget.md) |
| 46 | Exception-budget fallback prototype (needs a code change) | DONE (capping all exceptions gains at most 0.115 pt for max abs err 1.0: not worth it; block-exc-budget.md) |
| 47 | BitNet ternary pruning with zero blocks | DONE (zero structure does not help pruning; eval 52.713% reproduced) |
| 48 | Freivalds on one random real matrix per model | DONE (BitNet 8/8, Jeeves 32/32, Qwen 32/32 honest; 0 forged; freivalds-models.md) |
| 49 | Final real-model report merging all agent files | DONE (docs/goal/FINAL-REPORT.md) |
| 50 | Final "needs GPU / bigger machine" list in docs/goal/blocked.md | DONE (blocked.md section) |

## Machine limits respected by design

No GPU/CUDA (nothing here requires it); 2 cores (timing items run alone, parallel agents
do correctness-bound work: parity, ratios, errors); 16 GB RAM (largest model 1.12 GB, no
model loaded twice); no downloads (only the HF cache).

## Ledger

- [x] TOP 10: 10 done
- [x] TOP 25: all done (23 blocked on the GGUF CPU path, cited in blocked.md)
- [x] TOP 50: all statued (DONE or BLOCKED with a reason in blocked.md)
