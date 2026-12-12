# GOAL: "do all of them"

Objective: close the five next steps agreed for xeno-u: (1) the llama.cpp Q4 baseline on
Qwen2.5-0.5B, (2) a one-command demo that regenerates the evidence instead of hand-copied
numbers, (3) a short `docs/RESULTS.md` paper, (4) an honest probe of whether OMEGA pruning
can win on real weights, (5) an explicit ledger of what is blocked (missing sources, T4/CUDA).

Ground rules: no unverified number gets published; benchmarks run sequentially (2 cores,
load-sensitive); everything lands in `docs/goal/` before it lands in the README.

## Milestones

| # | Milestone | Done when | Type |
|---|---|---|---|
| M1 | llama.cpp Q4 baseline | `llama-cli` tok/s on `qwen2.5-0.5b-instruct-q4_k_m.gguf` measured, recorded in `docs/VERIFIED.md` §5 + README table | quick win |
| M2 | One-command demo | `demo.ps1` builds every binary and writes fresh logs to `docs/goal/run-output/`; a human can rerun it | quick win |
| M3 | `docs/RESULTS.md` | Short paper: method, bounds, protocol, verified results, limits; every number traced to the ledger | paper |
| M4 | Real-weights OMEGA probe | Experiments on the real Qwen lm_head recorded with exact numbers and a verdict: a config that wins, or proof that none does on this node | research |
| M5 | Blocked ledger | `docs/VERIFIED.md` + PLAN list exactly what cannot be done here (CUDA T4, unsourced AI Studio blocks) and what would unblock each | housekeeping |

## Ledger

- [x] M1 (issue #13) llama.cpp Q4 baseline
- [x] M2 (issue #14) demo script
- [x] M3 (issue #15) docs/RESULTS.md
- [x] M4 (issue #16) real-weights OMEGA probe
- [x] M5 (issue #17) blocked ledger

## M1 result

`llama-bench` CPU (`-ngl 0`, 4T): pp13 20.44-24.44 t/s, tg 6.97 (64 tok) - 8.95 (32 tok) t/s,
vs 3.84 tok/s for the HF fp32 baseline. `llama-cli` produced no output on this machine.

## M4 result

Spectral pruning on the real lm_head never wins: 0.27x (R_SUB=16), 0.62x (R_SUB=32),
0.69x (R_SUB=64 or ETA=1.01), parity exact (misses=0/16) in every configuration.
Recorded in VERIFIED.md §7b.

## Notes

- Swarm is limited on this task: the machine has 2 cores / 4 threads and every benchmark
  is load-sensitive, so parallel benchmark runs would corrupt each other's numbers.
  Independent *non-timing* work (drafting, cross-checking files) can still be delegated.
