# Static audit of `notebooks/` (T4 / Colab)

Date: 2026-12-13. Auditor: subagent, static audit only.
Scope: `notebooks/qwen4_xeno_colab_t4.ipynb`, `notebooks/xeno_u_colab_t4.ipynb` (read-only) and this report.
Nothing was executed: no notebook cell, no repo program, no compiler. This machine has no GPU, no `nvcc`, no CUDA, no `clang`.
Every claim below cites a cell and the exact JSON line of the notebook, or the external source that was queried read-only.

Cell numbering: cells are counted in JSON order starting at 1, **markdown cells included**. `Lx-y` is the JSON line range.
Both notebooks have `execution_count: null` and `outputs: []` on every code cell: **neither notebook has ever produced a recorded output in this repo.** A notebook that has never run is a claim, not a result.

---

## 1. Findings table

Severity: HIGH = wrong result or crash that looks like success; MED = misleading claim / likely failure; LOW = robustness, style, edge case; INFO = checked and fine.

### `notebooks/qwen4_xeno_colab_t4.ipynb`

| ID | Sev | Cell | What | Evidence |
|---|---|---|---|---|
| Q1 | MED | 1 (md, L3-23) | Claims a *verified run output* for the "C/AVX2 half" that **no cell in this notebook can produce**. The quoted format is the `printf` of `xeno_verify.c` (a different program, not referenced by the notebook), and the numbers differ from the recorded ledger (`docs/VERIFIED.md` §1: `Top7-3Bit=74.60%`, `Shannon=65.78%`, `exc=20461` vs `75.22%`, `65.92%`, `22622`). There is no seed, no N, no log. | L16: ``"| Cell 1, C/AVX2 half | VERIFIED: compiled `-Werror` and run here: `Parity=True \| Top7-3Bit=75.22% \| Shannon=65.92% \| exc=22622 \| Freivalds=(1,0)` |"``. `Parity` occurs exactly once in the whole `notebooks/` tree (this line). Cell 3 only defines functions (L42-187), no `main`, no `printf` of a parity line. |
| Q2 | MED | 3 (code, L31-257) | CUDA source is piped to `nvcc` on **stdin** (`-x cu -`). `nvcc`'s documented interface takes input *files*; stdin (`-`) is not documented. If `nvcc` rejects `-`, `subprocess.run(..., check=True)` raises and the CUDA half never runs. Nothing here can test it (no `nvcc`). | L248-250: `subprocess.run(["nvcc", "-O3", "-arch=sm_75", "-shared", "-Xcompiler", "-fPIC", "-x", "cu", "-", "-o", "/tmp/libxpv4_t4.so"], input=cu_src.encode(), check=True)` |
| Q3 | MED | 3 (code, L31-257) | The `sm_75` kernel **is invoked** but its result is never validated: `p_ub_out` is never copied back, compared, or printed; there is no `cudaGetLastError`, no `cudaMalloc` check. Inputs are constant `memset`s (`d_mu=1`, `q_hi=2`, `q_lo=3`, scales 0). The printed milliseconds would still look plausible if the launch failed. | L226-228 (memsets), L231 and L235 (launches), L237 (elapsed time), L241 (`return ms / 100.0f`), L254-255 (prints). No read-back of `d_out` anywhere in L219-242. |
| Q4 | LOW | 3 (code) | `torch.cuda.get_device_name(0)` runs **before** `assert torch.cuda.is_available()`, so on a CPU runtime the user gets a raw CUDA error instead of the intended "Runtime -> Change runtime type -> T4 GPU" message. | L38 vs L40 |
| Q5 | LOW | 3 (code) | `ctypes` call without `argtypes`; the second label calls the page-sized benchmark "Chunks". | L252-255 (`run_t4_dp4a_bench(4096)` labelled "4,096 Pages", `(65536)` labelled "65,536 Chunks"); parameter is `n_pages` (L219) |
| Q6 | LOW | 5 (code, L268-335) | `ctypes` calls to `xeno_top7_3bit_decompress_avx2` and `xeno_freivalds_bf16_check` never set `argtypes`; `N` and `n_exc` (C `size_t`) are passed as default 32-bit `c_int`. Correct in practice for N <= 8 Mi, undefined behaviour beyond 2^31. | L315-318, L329-330 |
| Q7 | LOW | 5 (code) | `os.remove(shard_path)` deletes the HF cache **snapshot symlink**, not the blob: the ~3.7 GB download is not actually freed, contrary to the markdown ("then deletes the shard"). | L333; markdown L265 |
| Q8 | MED | 5 (code) | The codec **tail path is not exercised**: `N` is capped at exactly 8 Mi elements, a multiple of 8, so `N % 8 != 0` never happens - while `docs/VERIFIED.md` §1 stresses that N is deliberately not a multiple of 8 to test the tail. | L300: `N = min(w_u16.size, 8 * 1024 * 1024)` |
| Q9 | MED | 7 (code, L346-379) | Memory sizing is a guess with no fallback: a standard T4 Colab VM has ~12.7 GB RAM and 15.6 GB VRAM, while the selected `UD-IQ2_XXS` is **23.4 GB** (11.88 + 11.52 GB) and `UD-Q3_K_XL` is **30.9 GB** (19.36 + 11.52 GB). The single `llama-cli` run has no exit-code check, so an OOM/failed load would not be asserted. Cannot be verified without a T4. | L360-362 (RAM branch), L371-377 (single run, no `set +e`/assert) |
| Q10 | LOW | 7 (code) | `-DLLAMA_CURL=ON` needs libcurl dev headers on the Colab image; if missing, `cmake` fails and `set -e` aborts the cell. Not verified. | L357 |
| Q11 | LOW | 7 (code) | Guard checks only `spec-type` in `--help` but then passes two flags (`--spec-type` **and** `--spec-draft-n-max`); a build with one and not the other would error. (Current llama.cpp `master` has both.) | L367 |
| Q12 | MED | 9 (code, L391-438) | Loads Qwen2.5-3B-Instruct in BF16 on CPU (~6.2 GB) and then does `m = m.half().cuda()`: a transient **double copy** on CPU (~12.4 GB + runtime) on a 12.7 GB Colab VM -> OOM risk. Also `torch_dtype=` is deprecated since transformers 4.56 and renamed `dtype` in 5.x (`docs/VERIFIED.md` records transformers 5.15.0). | L415 (`from_pretrained(..., torch_dtype=torch.bfloat16)`), L427 (`m = m.half().cuda()`) |
| Q13 | MED | 8 (md) / 9 (code) | The "duel BF16 vs NF4 vs XENO" has **no XENO benchmark**: the XENO arm only computes a Shannon entropy bound over the weights and prints it as a size. The two measured arms are fp16 HF and NF4 HF. The label calls the entropy bound "exact bound", which it is not (a bound is not a codec; `docs/VERIFIED.md` §1 says so explicitly). | L384 ("BF16 vs NF4 vs XENO"), L426 (`[XENO BF16 Lossless] ... ({...}% exact bound)`), L428 and L435 (the only two benchmarks) |
| Q14 | LOW | 8 (md) | "Qwen4-35B-A3B in BF16 is 72.7 GB" is wrong: the HF model card reports 56,823,261,808 BF16 parameters -> **113.6 GB** (used storage 123 GB). The conclusion ("cannot fit a T4") still holds, but the number is ~1.6x off. | L386; HF API `huggingface.co/api/models/Qwen/Qwen4-35B-A3B` -> `safetensors.parameters.BF16 = 56823261808` |
| Q15 | LOW | 5 (code) | The shard name is hardcoded (12 of 33). Valid today, brittle if the repo is re-sharded. | L287-289; HF API lists `model-00012-of-00033.safetensors` (HTTP 200, 3.76 GB) |

Checked and **true** (INFO) in the same notebook:

- L18 "Model IDs ... VERIFIED: HTTP 200": `Qwen/Qwen4-35B-A3B`, `unsloth/Qwen4-35B-A3B-GGUF`, `Qwen/Qwen2.5-3B-Instruct` all exist (HF API 200). The Qwen4 repo has exactly 33 shards and `model.safetensors.index.json` (L286 also valid). `UD-IQ2_XXS` and `UD-Q3_K_XL` both exist in the unsloth GGUF repo, so `-hf repo:QUANT` resolves (llama.cpp `find_best_model` matches the tag as a path token, subdirectory included).
- L19 is honest: the llama.cpp flags are indeed build-dependent; `-fa on`, `-ctk/-ctv`, `--n-cpu-moe`, `--spec-type`, `--spec-draft-n-max` all exist in current llama.cpp `master`.
- L388 "sm_75 has no native BF16": correct (BF16 starts at sm_80).
- `-ot "per_layer_token_embd=CPU"` (L374): the tensor name exists in llama.cpp's `qwen4exp` implementation and the override is matched with `std::regex_search` (substring), so the pattern matches `per_layer_token_embd.weight`.

### `notebooks/xeno_u_colab_t4.ipynb`

| ID | Sev | Cell | What | Evidence |
|---|---|---|---|---|
| X1 | LOW | 3 (md, L30-39) | "The repo is private: set `GITHUB_TOKEN`..." is **outdated**: `github.com/bahira/xeno-u` is public (`private: false` from the GitHub API), so L50-52 clones without a token. Harmless, but the instruction misleads. | L36-37 vs GitHub API `api.github.com/repos/bahira/xeno-u` -> `"private": false` |
| X2 | LOW | 4 (code, L40-61) | If `GITHUB_TOKEN` is set, it is pasted into the clone URL and `r.stderr[-400:]` is printed; git errors can echo the URL -> **token leak into notebook output** (and the token is kept in `xeno-u/.git/config`). | L50-53 |
| X3 | LOW | 4/6/7/9/10 | `SRC` is a Python variable set in cell 4 and interpolated in later shell magics; running the build cells without cell 4 gives `NameError`. If the clone fails and no `.c` files were uploaded, the `assert` at L82 fails without a clear message. | L48, L58, L78, L95, L119, L129, L82 |
| X4 | MED | 9, 10 (code) | ASAN + UBSAN built with `-fopenmp`. LeakSanitizer is on by default on Linux and routinely flags leaks in the OpenMP runtime -> non-zero exit. There is no `ASAN_OPTIONS=detect_leaks=0` and no check of the exit code, so a sanitizer finding neither fails the cell nor reaches the summary - while the summary asserts "ASAN/UBSAN: exit 0 (both kernels)". | L118 (`SAN = "... -fsanitize=address,undefined -fno-sanitize-recover=all ..."`), L120, L130 (bare `!/content/dk_asan`, `!/content/sl_asan`), L244 |
| X5 | LOW | 9, 10 | The sanitizer builds are exercised only on the synthetic path; the `--weights` path is never sanitized. | L120, L130 vs L184 |
| X6 | LOW | 2 / 7 | `apt-get` runs through `subprocess.run` with no `check` (L92); `!(clang --version ...) || true` is fine but `!nvidia-smi` (L24) is not guarded. On a CPU runtime the cell prints a shell error but continues. | L24, L27, L92 |
| X7 | LOW | 18 (md) | The summary lists expected outputs as if collected ("ASAN/UBSAN: exit 0", "OVERALL_PARITY: PASS (0 MISSES)", "misses = 0/16"). Note `OVERALL_PARITY` is only printed by the synthetic run of `xeno_spectral_lmhead` (L1294 of the .c), never by the `--weights` run. | L243-247 |

Checked and **true** (INFO) in the same notebook:

- Both referenced sources exist at the repo root: `xeno_spectral_lmhead.c` and `xeno_macro_dinkelbach_1m.c` (cells 6, 7, 9, 10; L77, L94, L119, L129).
- The clone URL (L47) matches the actual remote (`git remote -v` -> `https://github.com/bahira/xeno-u.git`), default branch `main`.
- Cell 15's HF references are valid: `Qwen/Qwen2.5-0.5B` has a single `model.safetensors`; config is `hidden_size=896`, `vocab_size=151936`, `tie_word_embeddings=true`, so the `lm_head.weight` fallback to `embed_tokens.weight` (L179) has exactly the `151936 x 896` shape that L184 hardcodes for `--weights`.
- `xeno_spectral_lmhead --weights file V D` is the real CLI: `main` accepts `argc == 5` with `argv[1] == "--weights"` (L1280-1281 of the .c).

---

## 2. Verdicts per question

### (a) Does the CUDA `sm_75` kernel exist and is it actually invoked by a cell?

| Notebook | Verdict | Basis |
|---|---|---|
| `qwen4_xeno_colab_t4.ipynb` | **OK (exists and is invoked) - but no correctness check** | Kernel `xpv4_dp4a_page_ub_kernel` is defined in cell 3 (`cu_src`, L193-217), compiled with `-arch=sm_75` (L248), and launched at L231 and L235 inside `run_t4_dp4a_bench`, which the Python side calls at L254-255. `__dp4a` requires sm_61+, so sm_75 is valid. Its output `p_ub_out` is never read back, so the cell proves a launch happened, not that the math is right (Q3). No reference implementation of this kernel exists in the repo (grep for `xpv4_dp4a_page_ub_kernel` / `dp4a` in `*.c`: no match), so there is nothing to compare it against. |
| `xeno_u_colab_t4.ipynb` | **OK (N/A, honestly documented)** | No CUDA kernel at all. The markdown says both kernels are CPU AVX2 and the T4 is used only for a dense torch baseline (L9-11); the only GPU cell is plain PyTorch (cell 17, L204). That is an accurate description of what the notebook does. |

### (b) Would it run end to end on a Colab T4, and are the referenced source files present?

| Notebook | Verdict | Basis |
|---|---|---|
| `qwen4_xeno_colab_t4.ipynb` | **SUSPECT** | It references **no repo source file** (the C/CUDA is embedded), so there is nothing missing from the repo. Every external reference it uses exists: HF model IDs, the 33 shards + index, the unsloth quants (Q15/INFO). End-to-end is not established, for concrete reasons: nvcc-stdin (Q2), `libxpv4_t4.so` loaded by ctypes must find `libcudart` at load time (no `-Wl,-rpath` is set, L248-250), 23-31 GB of GGUF on a 12.7 GB-RAM T4 VM (Q9), and a 3B model loaded twice in RAM (Q12). None of these is proven fatal; none is proven to work either. |
| `xeno_u_colab_t4.ipynb` | **SUSPECT** | All referenced repo files are present with the expected names (the two `.c` files at the repo root) and the clone URL is correct and public (X1). The pipeline is plausible (strict builds, ASAN, benchmarks, real weights, GPU baseline), but nothing in the repo proves it ran end to end: every code cell has empty outputs, the ASAN exit status is never checked (X4), and the `-fopenmp -Werror` builds of these two files are not in the verified ledger (it records no `-fopenmp` build of these files and no build of the Dinkelbach file at all). |

### (c) Cells with hardcoded outputs or fake results?

| Notebook | Verdict | Basis |
|---|---|---|
| `qwen4_xeno_colab_t4.ipynb` | **SUSPECT** | No *code cell* prints a number it did not compute: every `print` in L37-38, L254-255, L322, L331, L426, L411 uses a computed variable. What is misleading is prose and labels: L16 quotes a run output that no cell can produce and that contradicts the ledger (Q1); L426 calls a Shannon bound "exact bound" and prefixes it "XENO BF16 Lossless" while nothing is compressed (Q13); L384 announces a "XENO" duel arm that is never measured. |
| `xeno_u_colab_t4.ipynb` | **OK** | No hardcoded result in any code cell; every printed value is computed. The only risk is the summary template (X7), which lists expected outputs as if they were collected - a reader could mistake them for results. |

### (d) Obvious bugs (wrong flags, missing includes, paths, T4 incompatibility)?

| Notebook | Verdict | Basis |
|---|---|---|
| `qwen4_xeno_colab_t4.ipynb` | **BUG (several, none proven fatal)** | Real defects: `get_device_name` before the availability assert (Q4); no CUDA error checks and an unvalidated kernel (Q3); `argtypes` missing on size_t parameters (Q6); the tail path is never tested (Q8); `os.remove` on a symlink (Q7); double model copy in RAM + deprecated `torch_dtype` (Q12). Flags/includes themselves look right: `-arch=sm_75`, `-Xcompiler -fPIC`, `#include <cuda_runtime.h>`, `-fa on -ctk q8_0 -ctv q8_0`, `--n-cpu-moe`, `-ot per_layer_token_embd=CPU` all exist in current llama.cpp; `__dp4a` is legal on sm_75. The `sm_75` kernel is *not* AVX2 code compiled for a GPU path: the AVX2 part is host C compiled by gcc for the VM CPU (L245-247), the CUDA part is separate (L248-250). |
| `xeno_u_colab_t4.ipynb` | **OK (no obvious bug found statically)** | Paths are right (`SRC`, `/content/sl`, `/content/dk`, `/content/lm_head.f32`), the weights dimensions match the model (151936 x 896), flags match the sources' documented compile lines, and the T4 is used only where torch needs it. Remaining risks are runtime ones: ASAN+OpenMP leak reports (X4), clang `-Werror` on this code (never run with clang here), and the private-repo instruction (X1). |

---

## 3. What could NOT be checked without a GPU / without running

- Whether `nvcc -x cu -` accepts source on stdin, and whether the CUDA shared library links and loads (`libcudart` resolution at `ctypes.CDLL`).
- Whether the `sm_75` kernel compiles cleanly and what its timings are for 4,096 pages / 65,536 pages. The numbers printed at L254-255 are pure hardware measurements; nothing in the repo records them.
- Whether the kernel's bound math is correct: it is never compared to a CPU reference, even on a T4 (Q3).
- Whether the Qwen4 GGUF actually loads in 15.6 GB VRAM + ~12.7 GB RAM with `--n-cpu-moe 40`, whether flash attention with `q8_0` K/V cache is supported for this architecture on sm_75, and whether the MTP sidecar resolves for `UD-IQ2_XXS`.
- Whether bitsandbytes NF4 works for Qwen2.5-3B on the T4 and whether the BF16->fp16 CPU conversion OOMs (Q12).
- Whether `torch_dtype=` still works on the transformers version Colab installs.
- ASAN/UBSAN exit status of `dk_asan`/`sl_asan` on a Linux Colab VM (X4), and whether `clang -Werror -fopenmp` accepts both `.c` files.
- Exactness of the inline Top7-3Bit codec copy in cell 5 (round-trip `exact=`), and the AVX2 unpacking correctness in general: it can only be settled by running it. Static reading of L98-125 is self-consistent (the 3-bit windows and multipliers line up), but self-consistent is not verified.
- The provenance of the `75.22% / 65.92% / exc=22622` claim (Q1): no log, no seed, no N anywhere in the repo.

## 4. Bottom line

Both notebooks are plausible, honest in most of their prose, and unexecuted. The `xeno_u_colab_t4.ipynb` is the cleaner one: its references exist, its claims are modest, its T4 use is explicitly a baseline. The `qwen4_xeno_colab_t4.ipynb` has the real `sm_75` `__dp4a` kernel wired up and invoked, but its headline "VERIFIED" line (L16) does not come from any cell it contains, its CUDA result is never checked, and its memory budget on a standard T4 Colab VM is a guess. Treat both as unverified until they produce outputs.
