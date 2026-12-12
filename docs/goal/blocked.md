# Blocked items (M5)

What cannot be done on this node, why, and what would unblock it. Everything else in the
repo has a verdict in `docs/VERIFIED.md`.

| Item | Status | Why blocked | Unblocked by |
|---|---|---|---|
| CUDA kernel `sm_75` | UNVERIFIABLE | no GPU / nvcc on this machine | a Colab T4 run of `notebooks/qwen4_xeno_colab_t4.ipynb` |
| `v6 tANS`, `XENO-LOCAL-KRR`, `XENO-SYNAPSE-LORA`, MPPI, Heston, CRISPR, GIGA-1B/BITBUCKET, Plato's Key, Kokoro, SCHRODINGER-FLOW, NetLSD, zram telemetry | UNVERIFIABLE | only exist as claims in the AI Studio logs; no source was provided | Bahira sends the AI Studio source of one block |
| ASAN/UBSAN locally | UNVERIFIABLE locally | MinGW has no libasan/libubsan | already covered by GitHub CI (ubuntu, gcc + clang) |
| llama.cpp Q4 baseline | BLOCKED ON RUN | `llama-cli` run was backgrounded and has not produced output yet | completion of shell `sh_26c3a256b001mx8rf81xK337bR`, or rerun |

Rule: an item leaves this table only with a cited output (log line, file, or command
result), never because the text around it changed.
