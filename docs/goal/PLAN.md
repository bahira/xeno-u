# Goal: finish milestones & issues + Colab T4 notebook

Objective: close out the 12 open issues and 3 milestones on bahira/xeno-u (done, or
genuinely blocked with evidence), and deliver a complete, runnable Colab T4 notebook
that builds, tests and benchmarks both kernels.

## Milestones

| # | Milestone | Done criterion | Quick win |
|---|---|---|---|
| M1 | Repo hygiene | LICENSE (#9) + GitHub Actions CI gcc/clang (#8) + CPU recorded in README (#6 partial) | yes |
| M2 | Code hardening | Portability guards (#12), edge-case cases (#3), Dinkelbach chunk invariants, `-Werror` green | yes |
| M3 | Real weights | `--weights file.bin V D` mode in `xeno_spectral_lmhead.c`, run on Qwen2.5-0.5B lm_head (#5) | no |
| M4 | Colab notebook | `notebooks/xeno_u_colab_t4.ipynb`: env check, gcc+clang build, ASAN/UBSAN (#1), both benchmarks, real weights, T4 GPU dense baseline | no |
| M5 | Close-out | Commit+push, comment/close all issues, close milestones (#2 #4 #7 #10 #11) | no |
| M6 | Report | Final table with verified facts and residual risks | yes |

## Decisions
- #1 ASAN: impossible on this MinGW (no libasan/libubsan) -> executed in the notebook (Linux gcc).
- #7 152K clustered: dense batch-16 wins -> investigate once, then document as a regime limit.
- #10 visibility: stays PRIVATE until Bahira confirms.
- #12: OpenMP gets a serial fallback; AVX2 gets an explicit `#error` (a full scalar path is out of scope).
- #5: 500 MB weight download is done in the notebook (or locally if bandwidth allows).

## Log
- M1 done: LICENSE (MIT), CI workflow (gcc+clang, -Werror, ASAN job), CPU recorded in README.
- M2 done: portability guards, edge-case cases (V=257, V=1), Dinkelbach invariants, -Werror green.
- M3 done with a negative result: real Qwen2.5-0.5B lm_head (151936x896) -> exact (0/16 misses) but eval=61.7%, 0.91x (no speedup).
- M4 done: notebooks/xeno_u_colab_t4.ipynb (18 cells: env, clone, gcc, clang, ASAN x2, benchmarks, real weights, T4 GPU baseline).
- M5: issues closed with evidence, milestones closed.
- M6: final report delivered.
