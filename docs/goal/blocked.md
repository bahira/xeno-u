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
| GGUF models (Qwen3.5-0.8B, Qwen3.8-2B-Distill, Bitnet-Llama-105M) | BLOCKED | `llama-bench` exits 1 with no output on `Qwen3.5-0.8B-UD-Q4_K_XL.gguf` (GGUF version or architecture unsupported by the installed llama.cpp build); the Qwen3.8-2B-Distill numbers (0.55 pp13, 0.08 tg32) were measured under heavy CPU load and are unreliable | an updated llama.cpp build, and an idle machine |
| Codec-extra agent (whisper/NLI/distilbert/Qwen2 vs 2.5) | LOST | the server restarted while the subagent was running; no report was written | relaunch the agent |

Rule: an item leaves this table only with a cited output (log line, file, or command
result), never because the text around it changed.
