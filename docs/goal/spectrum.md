# SVD spectrum & row-norm analysis of Qwen2.5-0.5B tensors (PLAN TOP-28 / TOP-29 / TOP-44)

Author: subagent run. Date: 2026-12-13. Machine: i7-7660U, 2 cores, no GPU.
Scope: read-only on the repo; all scripts/results live in
`C:\Users\Yuri\AppData\Local\Temp\opencode\spectrum\` (`spectrum.py`, `check.py`, `results.json`, `run.log`, `check.log`).

## What was measured

| Field | Value |
|---|---|
| Source | `C:\Users\Yuri\.cache\huggingface\hub\models--Qwen--Qwen2.5-0.5B\snapshots\060db6499f32faf8b98477b0a26969ef7d8b9987\model.safetensors` (symlink to a 988 097 824-byte blob) |
| Tensors | `model.embed_tokens.weight` (151936x896, output projection), `model.layers.0.self_attn.q_proj.weight` (896x896), `model.layers.0.mlp.gate_proj.weight` (4864x896) |
| Stored dtype | bfloat16 for all three (read via `safetensors.safe_open`, cast to float64) |
| SVD | `torch.linalg.svdvals` (LAPACK, float64), torch 2.9.1+cpu, numpy 2.2.6 |
| Energy | `E(k) = sum_{i<=k} s_i^2 / sum_i s_i^2` (squared-Frobenius share captured by the best rank-k approximation) |
| Runtime | 84.5 s (embedding SVD), 0.67 s (q_proj), 1.65 s (gate_proj) |

Reproduce:

```
python C:\Users\Yuri\AppData\Local\Temp\opencode\spectrum\spectrum.py
python C:\Users\Yuri\AppData\Local\Temp\opencode\spectrum\check.py
```

Cross-checks actually run:

- Embedding singular values recomputed from a reduced QR (`numpy.linalg.qr` then `svdvals(R)`):
  max relative difference **2.47e-15** over all 896 values → the spectrum is numerically exact.
- `lm_head.f32` (151936x896 f32 dump, 544 538 624 bytes) read at rows {0, 1, 12345, 70000, 151935}
  and compared with `embed_tokens`: max abs difference **0.0** → the dump and `embed_tokens` are the
  same tensor, bit for bit (consistent with the tied-embedding note in VERIFIED.md §1b).

## 1. Embedding / output projection (151936x896)

### Cumulative energy

| Rank | Energy | Marginal gain |
|---|---|---|
| 1 | 17.30 % | 17.30 pts |
| 8 | 20.15 % | +2.85 |
| 16 | 21.67 % | +1.52 |
| **32** | **24.05 %** | **+2.38** |
| 48 | 26.23 % | +2.18 |
| 64 | 28.30 % | +2.08 |
| 96 | 32.27 % | +3.97 |
| 128 | 36.05 % | +3.78 |
| 256 | 49.96 % | +13.91 |

### Effective rank

| Criterion | Rank (of 896) |
|---|---|
| 90 % energy | **713** |
| 95 % energy | 786 |
| 99 % energy | 860 |
| 99.9 % energy | 888 |
| Stable rank (`||A||_F^2 / ||A||_2^2`) | 5.78 |
| Entropy effective rank (`exp(H(s_i^2))`) | 412.3 |
| `s_max` / `s_min` | 75.769 / 1.579 (full rank, no null space) |
| Frobenius norm | 182.163 |

Top singular values: 75.769, 16.216, 13.555, 10.876, 10.705, 9.935, 9.303, 8.919, ...

Interpretation: one dominant direction (17.3 % alone) then a long, slowly decaying tail.
To capture 90 % of the energy you need 713 of 896 directions: the output projection is
essentially **full rank**. The best rank-32 approximation leaves 76 % of the energy behind,
i.e. a relative Frobenius residual of `sqrt(1-0.2405)` = **87.2 %**.

## 2. Comparison: one attention projection and one MLP projection

| Rank | q_proj (896x896) | gate_proj (4864x896) | embed_tokens (151936x896) |
|---|---|---|---|
| 8 | 65.36 % | 8.91 % | 20.15 % |
| 16 | 74.88 % | 15.32 % | 21.67 % |
| **32** | **84.04 %** | **21.98 %** | **24.05 %** |
| 48 | 88.76 % | 25.74 % | 26.23 % |
| 64 | 91.55 % | 28.77 % | 28.30 % |
| 96 | 94.84 % | 34.20 % | 32.27 % |
| 128 | 96.63 % | 39.19 % | 36.05 % |
| 256 | 99.16 % | 56.15 % | 49.96 % |
| Rank @ 90 % | **55** | **659** | **713** |
| Rank @ 95 % | 99 | 758 | 786 |
| Rank @ 99 % | 239 | 860 | 860 |
| Stable rank | 2.87 | 63.82 | 5.78 |
| Entropy eff. rank | 26.3 | 630.1 | 412.3 |

The three tensor types differ by a factor of ~13 in concentration at rank 32
(84.0 % q_proj vs 22.0 % gate_proj vs 24.1 % embedding). `q_proj` is concentrated
(rank 55 already reaches 90 %); the MLP and the embedding are not.

## 3. Row-norm analysis of the embedding (151936 rows)

Row L2 norms:

| Statistic | Value |
|---|---|
| min | 0.2869 |
| p50 | 0.4607 |
| mean | 0.4633 |
| p90 | 0.5403 |
| p99 | 0.6148 |
| p99.9 | 0.7018 |
| max | 0.8066 |
| std / CV | 0.0614 / 13.3 % |
| max / p50 | 1.75x |
| max / p99.9 | 1.15x |
| Excess kurtosis | 1.04 |

Histogram (24 uniform bins over [0.2869, 0.8066]):

```
  [lo, hi)                 count     share
  [0.2869, 0.3085)     4100    2.70%  #########
  [0.3085, 0.3302)     1429    0.94%  ###
  [0.3302, 0.3518)     1366    0.90%  ###
  [0.3518, 0.3735)     2315    1.52%  #####
  [0.3735, 0.3951)     5685    3.74%  #############
  [0.3951, 0.4168)    12271    8.08%  ############################
  [0.4168, 0.4385)    21554   14.19%  #################################################
  [0.4385, 0.4601)    26494   17.44%  ############################################################
  [0.4601, 0.4818)    23447   15.43%  #####################################################
  [0.4818, 0.5034)    17713   11.66%  ########################################
  [0.5034, 0.5251)    13180    8.67%  ##############################
  [0.5251, 0.5467)     9730    6.40%  ######################
  [0.5467, 0.5684)     6173    4.06%  ##############
  [0.5684, 0.5900)     3310    2.18%  #######
  [0.5900, 0.6117)     1514    1.00%  ###
  [0.6117, 0.6334)      747    0.49%  ##
  [0.6334, 0.6550)      386    0.25%  #
  [0.6550, 0.6767)      225    0.15%  #
  [0.6767, 0.6983)      124    0.08%
  [0.6983, 0.7200)       95    0.06%
  [0.7200, 0.7416)       39    0.03%
  [0.7416, 0.7633)       25    0.02%
  [0.7633, 0.7849)       11    0.01%
  [0.7849, 0.8066)        3    0.00%
```

Verdict on the tail: **not heavy-tailed in the power-law sense.** The distribution is
unimodal around 0.46, right-skewed, with max/median = 1.75 and excess kurtosis 1.04
(a Gaussian has 0; a genuinely heavy tail would be >> 1 with max/median in the tens).
There is a small cluster of ~4 % of rows above 0.55 and 3 rows above 0.78, but nothing
that would break a per-token or per-row budget. Row norms are nearly uniform, which is
what makes the global energy fractions above a reasonable proxy for the average row.

## 4. Verdict

**Is rank 32 a good choice for the output projection?** In terms of captured energy, no:
rank 32 keeps **24.05 %** of the squared-Frobenius energy, leaving an 87.2 % relative
residual. 90 % of the energy needs rank 713. Rank 32 is a *compressed sketch*, not a
faithful approximation of this matrix. Whether that is "good" depends on the use: for
bounding-based pruning (VERIFIED.md §7b) the relevant question is how tight the bound
stays, and the 61.688 % eval rate at R_SUB=32 measured there is consistent with a
rank-32 subspace that captures only a quarter of the energy: the residual has to be
paid for in the bound.

**Would rank 48/64 capture much more (per-model rank, TOP-29)?**

- 32 → 48: +2.18 pts (24.05 → 26.23 %), 1.5x the projection cost.
- 32 → 64: +4.26 pts (24.05 → 28.30 %), 2x the cost.
- 64 → 128: +7.74 pts.

The gain is real but logarithmic: each doubling of the rank buys ~4 pts on the embedding.
On `q_proj` the same doublings buy more in absolute terms (32 → 64: +7.51 pts) because its
spectrum is steeper. So the *rank needed for a given energy target varies by ~13x across
tensors* (rank 55 vs 713 for 90 %). That is the strongest support for a per-model (indeed
per-tensor) rank: a single rank-32 is over-provisioned for `q_proj` and under-provisioned
for the embedding and the MLP. For this embedding specifically, going to 48 or 64 does not
change the picture qualitatively: it is still a low-energy sketch.

## Limits (what is not verified)

- Only 3 tensors, and only layer 0 for q_proj / gate_proj: no per-layer dispersion was measured here
  (VERIFIED.md §1c reports codec ratios varying across layers, not spectra).
- The spectra are those of the **stored bf16** weights cast exactly to f64; they are not the
  spectra of the original fp32 training weights.
- Energy fraction is a global (Frobenius) measure. Per-row rank behaviour is NOT measured:
  I did not compute per-row residuals, so "rank-32 for each token" could still be better or
  worse than the global 24 % suggests. The near-uniform row norms (CV 13 %) make the global
  figure a plausible proxy, but that is an argument, not a measurement.
- No timing claim: the SVD times (84.5 s etc.) are single runs on a loaded machine.
