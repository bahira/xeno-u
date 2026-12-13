# Layer & tensor-type SVD spectra of Qwen2.5-0.5B (PLAN: complete the picture after `spectrum.md`)

Author: subagent run. Date: 2026-12-13. Machine: i7-7660U, 2 cores, no GPU.
Scope: read-only on the repo; script + raw results live in
`C:\Users\Yuri\AppData\Local\Temp\opencode\layersvd\` (`layersvd.py`, `results.json`, `run.log`).

## What was measured

| Field | Value |
|---|---|
| Source | `...\models--Qwen--Qwen2.5-0.5B\snapshots\060db6499f32faf8b98477b0a26969ef7d8b9987\model.safetensors` |
| Model | Qwen2.5-0.5B: hidden 896, 24 layers, intermediate 4864, GQA (k/v_proj = 128x896 = 2 KV heads x 64) |
| Tensors | 23: `{q,k,v,o}_proj` at layers {0, 5, 11, 12, 23}; `gate_proj`/`up_proj`/`down_proj` at layer 0 |
| Stored dtype | bfloat16 (read via `safetensors.safe_open`, cast exactly to float64) |
| SVD | `torch.linalg.svdvals` (LAPACK, float64), torch 2.9.1+cpu, numpy 2.2.6 |
| Energy | `E(k) = sum_{i<=k} s_i^2 / sum_i s_i^2` (squared-Frobenius share captured by the best rank-k approximation) |
| Rank@X% | first k with `E(k) >= X%` (searchsorted on the cumulative curve) |
| Runtime | 494.9 s for the 23 SVDs (single runs, loaded machine, no timing claim) |

Reproduce:

```
python C:\Users\Yuri\AppData\Local\Temp\opencode\layersvd\layersvd.py
```

Cross-check against the previous agent's numbers: **q_proj layer 0 E(32) = 84.042 %** (they reported
84.04 %) and **gate_proj layer 0 E(32) = 21.982 %** (they reported 21.98 %). Reproduced exactly.
The embedding (151936x896, E(32) = 24.05 %) was not re-measured here; it is cited from `spectrum.md`.

## 1. q_proj across layers (896x896, all 24 layers present; 5 measured)

| Layer | E(1) | E(8) | E(16) | **E(32)** | E(48) | E(64) | rank@90% | rank@95% | stable rank |
|---|---|---|---|---|---|---|---|---|---|
| 0  | 34.89 % | 65.36 % | 74.88 % | **84.04 %** | 88.76 % | 91.55 % | **55**  | 99  | 2.87 |
| 5  | 1.42 %  | 9.74 %  | 17.03 % | **28.65 %** | 37.74 % | 45.22 % | **307** | 399 | 70.23 |
| 11 | 3.28 %  | 14.46 % | 23.65 % | **39.00 %** | 50.61 % | 59.04 % | **202** | 275 | 30.53 |
| 12 | 1.55 %  | 10.11 % | 17.95 % | **30.09 %** | 39.26 % | 46.67 % | **299** | 390 | 64.61 |
| 23 | 2.64 %  | 13.00 % | 21.26 % | **33.69 %** | 43.51 % | 51.72 % | **239** | 322 | 37.83 |

Layer 0 is a clear outlier: E(32) is 2.9x the value of layer 5, and rank@90% is 55 vs 202-307 for
the rest. Layers 5-23 are remarkably homogeneous (E(32) 28.7-39.0 %, rank@90% 202-307).

## 2. Other attention projections and the MLP (layer 0)

Rank 32 is capped by the smaller dimension: k/v_proj are 128x896, so they have at most 128 singular values.

| Tensor | Shape | E(1) | E(8) | E(16) | **E(32)** | E(48) | E(64) | rank@90% | rank@95% | stable rank |
|---|---|---|---|---|---|---|---|---|---|---|
| q_proj  | 896x896  | 34.89 % | 65.36 % | 74.88 % | **84.04 %** | 88.76 % | 91.55 % | 55  | 99  | 2.87 |
| k_proj  | 128x896  | 21.01 % | 72.89 % | 86.24 % | **95.21 %** | 98.03 % | 99.17 % | 21  | 32  | 4.76 |
| v_proj  | 128x896  | 2.64 %  | 18.27 % | 32.71 % | **54.93 %** | 70.38 % | 81.63 % | 81  | 94  | 37.94 |
| o_proj  | 896x896  | 5.32 %  | 18.72 % | 29.40 % | **46.26 %** | 59.40 % | 68.38 % | 186 | 275 | 18.78 |
| gate_proj | 4864x896 | 1.57 % | 8.91 % | 15.32 % | **21.98 %** | 25.74 % | 28.77 % | 659 | 758 | 63.82 |
| up_proj   | 4864x896 | 0.35 % | 2.33 % | 4.28 % | **7.87 %**  | 11.24 % | 14.45 % | 689 | 772 | 288.12 |
| down_proj | 896x4864 | 0.98 % | 3.30 % | 5.34 % | **8.92 %**  | 12.19 % | 15.27 % | 680 | 759 | 102.23 |

For context, from `spectrum.md`: `embed_tokens` (151936x896) has E(32) = 24.05 %, rank@90% = 713.

### Cross-layer view of the same projections (bonus, same run)

| Tensor | L0 | L5 | L11 | L12 | L23 | spread of E(32) |
|---|---|---|---|---|---|---|
| q_proj | 84.04 % | 28.65 % | 39.00 % | 30.09 % | 33.69 % | 2.9x |
| k_proj | 95.21 % | 59.59 % | 65.16 % | 61.46 % | 71.10 % | 1.6x |
| v_proj | 54.93 % | 33.80 % | 42.68 % | 36.57 % | 55.99 % | 1.6x |
| o_proj | 46.26 % | 20.77 % | 40.59 % | 23.44 % | 26.31 % | 2.2x |

k/v/o at layer 0 are also the most concentrated of the five layers, but the effect is much smaller
than for q_proj (1.6-2.2x vs 2.9x, and rank@90% for k_proj stays 62-72 elsewhere against 21 at L0).

## 3. Tensor type -> rank-32 energy (layer 0 unless noted; embedding from `spectrum.md`)

| Tensor type | E(32) | rank@90% | of max rank | verdict at rank 32 |
|---|---|---|---|---|
| k_proj (128x896)    | **95.21 %** | 21  | 128 | highly concentrated at L0 |
| q_proj (896x896) L0 | **84.04 %** | 55  | 896 | concentrated at L0 only |
| q_proj (896x896) L5-L23 | **28.65-39.00 %** | 202-307 | 896 | NOT concentrated |
| v_proj (128x896)    | **54.93 %** | 81  | 128 | intermediate |
| o_proj (896x896)    | **46.26 %** | 186 | 896 | intermediate |
| embed_tokens (151936x896) | **24.05 %** | 713 | 896 | NOT concentrated |
| gate_proj (4864x896) | **21.98 %** | 659 | 896 | NOT concentrated |
| down_proj (896x4864) | **8.92 %** | 680 | 896 | NOT concentrated |
| up_proj (4864x896)   | **7.87 %** | 689 | 896 | NOT concentrated |

Rank-32 energy spans a factor of **12x** (95.2 % to 7.9 %) and rank@90% spans a factor of **33x**
(21 to 689) across tensor types.

## 4. Verdict

**Which tensor types justify a high-rank subspace?**

- **Justify it (steep spectrum):** k_proj (at every layer, E(32) 59.6-95.2 %, rank@90% 21-72 of 128)
  and q_proj **only at layer 0** (rank@90% = 55, E(64) = 91.6 %). These are the only tensors where a
  rank-32/64 subspace keeps a majority of the energy.
- **Do not justify it (flat spectrum):** `up_proj` (7.9 %), `down_proj` (8.9 %), `gate_proj` (22.0 %)
  and the embedding (24.1 %). Even rank 64 stays below 30 % for all four; 90 % needs rank ~660-713.
  A high-rank subspace on these buys almost nothing per dimension.
- **Borderline:** v_proj (54.9 %) and o_proj (46.3 %) at layer 0 - roughly half the energy at rank 32,
  90 % needing rank 81-186.

**Does the layer index matter?** Yes, and more than the tensor type for q_proj:
- q_proj E(32) goes from 84.0 % (L0) to 28.7 % (L5): the 84.04 % figure of `spectrum.md` is a
  layer-0 outlier, **not** representative of the model. The median-ish layers sit at ~30-40 %.
- The same ranking of tensor types therefore holds only per layer: at layer 0, k/q dominate;
  at layer 5, k_proj (59.6 %) is the only one above 50 %.
- Layer 0 is special (first layer, directly fed by embeddings) and should not be used alone to
  choose a per-model rank.

Practical consequence for a per-tensor rank budget: spend rank on k_proj everywhere and on layer-0
q_proj/o_proj; a single global rank (e.g. 32) is over-provisioned for k_proj and under-provisioned
for every MLP matrix and the embedding.

## Limits (what is not verified)

- 5 of 24 layers for the attention projections (0, 5, 11, 12, 23), layer 0 only for the MLP:
  intermediate layers are interpolated by nothing - the spread could be wider elsewhere.
- The spectra are those of the **stored bf16** weights cast exactly to f64, not the original
  training weights.
- Energy is a global (Frobenius) measure: per-row / per-token rank behaviour is NOT measured.
- Energy fraction says how much of the best rank-k approximation of the *weights* is kept; it
  does not, by itself, predict the accuracy of a model pruned to that rank.
- No timing claim beyond the total wall time (single run on a loaded 2-core machine).
