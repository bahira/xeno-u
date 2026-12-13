# Codec matrix across architectures (Top7-3Bit vs Shannon bound)

Status: **measured** on this machine (i7-7660U, 2 cores / 4 threads, Windows, MinGW GCC 15.2.0,
AVX2). Every number below comes from a run; the exact program output is quoted in §4.

## 1. What was run

| Item | Value |
|---|---|
| Codec | `Top7-3Bit` (BF16 exponent plane → 3-bit codes, CSR exceptions, sign+mantissa raw) |
| Bound | `Shannon-Bound` = exact split-plane bound `(H(exponent) + 8) / 16` (`xeno_bf16_shannon_ratio`, `xeno_verify.c:115`) |
| Binary | `xeno_verify.exe` was **not present** in the repo (only `xeno_verify.c`). Rebuilt with the documented command into the temp dir, no repo file created: `gcc -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -std=c99 xeno_verify.c -lm -o %TEMP%\opencode\codecmatrix\xeno_verify.exe` → **BUILD OK** |
| Invocation | `xeno_verify.exe --weights <flat f32 file>` for each tensor |
| Data prep | Python 3 + torch 2.9.1+cpu + safetensors: load snapshot weights, `.float().numpy().astype('<f4').tofile(...)` |
| Temp work dir | `C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\` (`dump.py`, `manifest.json`, `verify.log`, `*.f32`) |
| Downloads | none |

Models and weight files actually read (symlinks resolved to `blobs/`):

| Model | Snapshot | Weights file | Source dtype |
|---|---|---|---|
| Qwen/Qwen2.5-0.5B | `060db6499f32faf8b98477b0a26969ef7d8b9987` | `model.safetensors` (988 097 824 B) | bfloat16 |
| Anurich/Jeeves-Small-95M | `08c5f05990fd4e88f6ea2bc3e6a9d17d77472b8d` | `model.safetensors` (459 010 592 B) | float32 |
| facebook/opt-125m | `27dcfa74d334bc871f3234de431e71c6eeba5dd6` | `pytorch_model.bin` (250 540 281 B) — the main snapshot has **no** safetensors, loaded with `torch.load(weights_only=True)` | float16 |
| distilgpt2 | `2290a62682d06624634c1f46a6ad5be0f47f38aa` | `model.safetensors` (352 824 413 B) | float32 |

All four models loaded. No load failure.

### Tensor inventory (structure)

Full name/shape listing was printed for every tensor (`dump.log`); the families are:

| Model | Tensors | Structure |
|---|---|---|
| Qwen2.5-0.5B | 290 | `model.embed_tokens.weight` (151936, 896); 24 × {`self_attn.{q,k,v,o}_proj.weight+bias`, `mlp.{gate,up,down}_proj.weight`, `input_layernorm`, `post_attention_layernorm`}; `model.norm.weight` (896). **No `lm_head`** (tied embeddings). |
| Jeeves-Small-95M | 223 | `tok_emb.weight` / `lm_head.weight` (32000, 576); 11 × `early_layers.*` + 10 × `late_layers.*` + `loop_block.*`, each {`attention.{q,k,v,o}_proj`, `alpha_logit`, `attn_norm`, `ffn.{gate,up,down}_proj`, `ffn_norm`}; `norm.weight` (576) |
| opt-125m | 197 | `model.decoder.embed_tokens` (50272, 768) + `embed_positions` (2050, 768); 12 × {`self_attn.{q,k,v,out}_proj`, `fc1`, `fc2`, 2 × `*_layer_norm`}; `lm_head` (50272, 768) |
| distilgpt2 | 82 | `transformer.wte` (50257, 768), `wpe` (1024, 768); 6 × {`attn.c_attn` (768, 2304) fused QKV, `attn.c_proj`, `mlp.c_fc`, `mlp.c_proj`, `ln_1`, `ln_2`}; `ln_f`. **No `lm_head`** (tied). |

Tied weights were checked, not assumed: `Jeeves tok_emb == lm_head: True`,
`opt-125m embed_tokens == lm_head: True`, `Qwen lm_head present: False`, `distilgpt2 lm_head present: False`.
That is why the embed and lm_head rows of Jeeves and opt-125m are identical.

## 2. Representative tensor per type

One tensor per type, layer 0, first name matching the type pattern:

| Type | Qwen2.5-0.5B | Jeeves-Small-95M | opt-125m | distilgpt2 |
|---|---|---|---|---|
| embed | `model.embed_tokens.weight` (151936, 896) | `tok_emb.weight` (32000, 576) | `model.decoder.embed_tokens.weight` (50272, 768) | `transformer.wte.weight` (50257, 768) |
| lm_head | absent (tied) | `lm_head.weight` (32000, 576) | `lm_head.weight` (50272, 768) | absent (tied) |
| attn q | `layers.0.self_attn.q_proj.weight` (896, 896) | `early_layers.0.attention.q_proj.weight` (576, 576) | `layers.0.self_attn.q_proj.weight` (768, 768) | `h.0.attn.c_attn.weight` (768, 2304) fused QKV |
| attn k | `…k_proj.weight` (128, 896) | `…k_proj.weight` (192, 576) | `…k_proj.weight` (768, 768) | absent (fused) |
| attn v | `…v_proj.weight` (128, 896) | `…v_proj.weight` (192, 576) | `…v_proj.weight` (768, 768) | absent (fused) |
| attn o | `…o_proj.weight` (896, 896) | `…o_proj.weight` (576, 576) | `…out_proj.weight` (768, 768) | `h.0.attn.c_proj.weight` (768, 768) |
| mlp up | `mlp.gate_proj.weight` (4864, 896) | `ffn.gate_proj.weight` (1536, 576) | `layers.0.fc1.weight` (3072, 768) | `h.0.mlp.c_fc.weight` (768, 3072) |
| mlp down | `mlp.down_proj.weight` (896, 4864) | `ffn.down_proj.weight` (576, 1536) | `layers.0.fc2.weight` (768, 3072) | `h.0.mlp.c_proj.weight` (3072, 768) |
| norm | `layers.0.input_layernorm.weight` (896) | `early_layers.0.attn_norm.weight` (576) | `layers.0.self_attn_layer_norm.weight` (768) | `h.0.ln_1.weight` (768) |

## 3. Matrix: model × tensor type

Ratio and bound in % of BF16 (16 bits/value). Gap = ratio − bound. exc = exception rate.

| Model | Type | Top7-3Bit | Bound | Gap | exc | Parity |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | embed | 76.74 | 66.12 | +10.62 | 2.66 | TRUE |
| Qwen2.5-0.5B | attn q | 84.88 | 67.91 | +16.97 | 5.37 | TRUE |
| Qwen2.5-0.5B | attn k | 86.50 | 68.12 | +18.38 | 5.92 | TRUE |
| Qwen2.5-0.5B | attn v | 79.33 | 66.57 | +12.76 | 3.52 | TRUE |
| Qwen2.5-0.5B | attn o | 80.52 | 66.85 | +13.67 | 3.92 | TRUE |
| Qwen2.5-0.5B | mlp up | 78.20 | 66.26 | +11.94 | 3.15 | TRUE |
| Qwen2.5-0.5B | mlp down | 76.52 | 66.25 | +10.27 | 2.59 | TRUE |
| Qwen2.5-0.5B | norm | 69.20 | 60.33 | +8.87 | 0.00 | TRUE |
| Jeeves-Small-95M | embed | 75.94 | 66.04 | +9.90 | 2.40 | TRUE |
| Jeeves-Small-95M | lm_head | 75.94 | 66.04 | +9.90 | 2.40 | TRUE |
| Jeeves-Small-95M | attn q | 78.23 | 66.60 | +11.63 | 3.16 | TRUE |
| Jeeves-Small-95M | attn k | 79.52 | 66.53 | +12.99 | 3.59 | TRUE |
| Jeeves-Small-95M | attn v | 78.76 | 66.42 | +12.34 | 3.34 | TRUE |
| Jeeves-Small-95M | attn o | 77.37 | 66.50 | +10.87 | 2.87 | TRUE |
| Jeeves-Small-95M | mlp up | 76.32 | 65.89 | +10.43 | 2.52 | TRUE |
| Jeeves-Small-95M | mlp down | 77.13 | 66.04 | +11.09 | 2.79 | TRUE |
| Jeeves-Small-95M | norm | 69.44 | 57.72 | +11.72 | 0.00 | TRUE |
| opt-125m | embed | 76.39 | 65.87 | +10.52 | 2.55 | TRUE |
| opt-125m | lm_head | 76.39 | 65.87 | +10.52 | 2.55 | TRUE |
| opt-125m | attn q | 79.95 | 67.21 | +12.74 | 3.73 | TRUE |
| opt-125m | attn k | 79.78 | 66.97 | +12.81 | 3.68 | TRUE |
| opt-125m | attn v | 79.26 | 66.40 | +12.86 | 3.50 | TRUE |
| opt-125m | attn o | 79.32 | 66.65 | +12.67 | 3.52 | TRUE |
| opt-125m | mlp up | 79.22 | 66.25 | +12.97 | 3.49 | TRUE |
| opt-125m | mlp down | 80.03 | 66.67 | +13.36 | 3.76 | TRUE |
| opt-125m | norm | 69.27 | 53.15 | +16.12 | 0.00 | TRUE |
| distilgpt2 | embed | 76.09 | 66.07 | +10.02 | 2.45 | TRUE |
| distilgpt2 | attn q (fused) | 87.98 | 68.32 | +19.66 | 6.41 | TRUE |
| distilgpt2 | attn o | **106.54** | 70.08 | **+36.46** | 12.60 | TRUE |
| distilgpt2 | mlp up | 78.67 | 67.05 | +11.62 | 3.31 | TRUE |
| distilgpt2 | mlp down | 77.75 | 66.50 | +11.25 | 3.00 | TRUE |
| distilgpt2 | norm | 69.27 | 54.55 | +14.72 | 0.00 | TRUE |

Aggregates (plain means over the tensors present):

| Model | mean ratio | mean bound | mean gap | mean exc |
|---|---|---|---|---|
| Qwen2.5-0.5B | 78.99 | 66.05 | +12.93 | 3.39 |
| Jeeves-Small-95M | 76.52 | 65.31 | +11.21 | 2.56 |
| opt-125m | 77.73 | 65.00 | +12.73 | 2.98 |
| distilgpt2 | 82.72 | 65.43 | +17.29 | 4.63 |

| Type | mean ratio | mean bound | mean gap | mean exc |
|---|---|---|---|---|
| embed | 76.29 | 66.03 | +10.27 | 2.52 |
| lm_head | 76.16 | 65.96 | +10.21 | 2.47 |
| attn q | 82.76 | 67.51 | +15.25 | 4.67 |
| attn k | 81.93 | 67.21 | +14.73 | 4.40 |
| attn v | 79.12 | 66.46 | +12.65 | 3.45 |
| attn o | 85.94 | 67.52 | +18.42 | 5.73 |
| mlp up | 78.10 | 66.36 | +11.74 | 3.12 |
| mlp down | 77.86 | 66.37 | +11.49 | 3.04 |
| norm | 69.29 | 56.44 | +12.86 | 0.00 |

## 4. Exact outputs

Per tensor (`xeno_verify --weights`), verbatim (two lines each; the `[CODEC] enc/dec GB/s`
line in between is timing noise on this loaded 2-core machine and is omitted here, full log
in `verify.log`):

```
### distilgpt2__attn_o.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\distilgpt2__attn_o.f32] N=589824 | Parity=TRUE | Top7-3Bit=106.54% | Shannon-Bound=70.08% | exc=74289 (12.60%)
[VERDICT] PASS
### distilgpt2__attn_q.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\distilgpt2__attn_q.f32] N=1769472 | Parity=TRUE | Top7-3Bit=87.98% | Shannon-Bound=68.32% | exc=113441 (6.41%)
[VERDICT] PASS
### distilgpt2__embed.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\distilgpt2__embed.f32] N=38597376 | Parity=TRUE | Top7-3Bit=76.09% | Shannon-Bound=66.07% | exc=944227 (2.45%)
[VERDICT] PASS
### distilgpt2__mlp_down.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\distilgpt2__mlp_down.f32] N=2359296 | Parity=TRUE | Top7-3Bit=77.75% | Shannon-Bound=66.50% | exc=70779 (3.00%)
[VERDICT] PASS
### distilgpt2__mlp_up.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\distilgpt2__mlp_up.f32] N=2359296 | Parity=TRUE | Top7-3Bit=78.67% | Shannon-Bound=67.05% | exc=77985 (3.31%)
[VERDICT] PASS
### distilgpt2__norm.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\distilgpt2__norm.f32] N=768 | Parity=TRUE | Top7-3Bit=69.27% | Shannon-Bound=54.55% | exc=0 (0.00%)
[VERDICT] PASS
### Jeeves-Small-95M__attn_k.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\Jeeves-Small-95M__attn_k.f32] N=110592 | Parity=TRUE | Top7-3Bit=79.52% | Shannon-Bound=66.53% | exc=3968 (3.59%)
[VERDICT] PASS
### Jeeves-Small-95M__attn_o.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\Jeeves-Small-95M__attn_o.f32] N=331776 | Parity=TRUE | Top7-3Bit=77.37% | Shannon-Bound=66.50% | exc=9535 (2.87%)
[VERDICT] PASS
### Jeeves-Small-95M__attn_q.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\Jeeves-Small-95M__attn_q.f32] N=331776 | Parity=TRUE | Top7-3Bit=78.23% | Shannon-Bound=66.60% | exc=10480 (3.16%)
[VERDICT] PASS
### Jeeves-Small-95M__attn_v.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\Jeeves-Small-95M__attn_v.f32] N=110592 | Parity=TRUE | Top7-3Bit=78.76% | Shannon-Bound=66.42% | exc=3690 (3.34%)
[VERDICT] PASS
### Jeeves-Small-95M__embed.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\Jeeves-Small-95M__embed.f32] N=18432000 | Parity=TRUE | Top7-3Bit=75.94% | Shannon-Bound=66.04% | exc=441599 (2.40%)
[VERDICT] PASS
### Jeeves-Small-95M__lm_head.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\Jeeves-Small-95M__lm_head.f32] N=18432000 | Parity=TRUE | Top7-3Bit=75.94% | Shannon-Bound=66.04% | exc=441599 (2.40%)
[VERDICT] PASS
### Jeeves-Small-95M__mlp_down.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\Jeeves-Small-95M__mlp_down.f32] N=884736 | Parity=TRUE | Top7-3Bit=77.13% | Shannon-Bound=66.04% | exc=24723 (2.79%)
[VERDICT] PASS
### Jeeves-Small-95M__mlp_up.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\Jeeves-Small-95M__mlp_up.f32] N=884736 | Parity=TRUE | Top7-3Bit=76.32% | Shannon-Bound=65.89% | exc=22324 (2.52%)
[VERDICT] PASS
### Jeeves-Small-95M__norm.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\Jeeves-Small-95M__norm.f32] N=576 | Parity=TRUE | Top7-3Bit=69.44% | Shannon-Bound=57.72% | exc=0 (0.00%)
[VERDICT] PASS
### opt-125m__attn_k.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\opt-125m__attn_k.f32] N=589824 | Parity=TRUE | Top7-3Bit=79.78% | Shannon-Bound=66.97% | exc=21685 (3.68%)
[VERDICT] PASS
### opt-125m__attn_o.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\opt-125m__attn_o.f32] N=589824 | Parity=TRUE | Top7-3Bit=79.32% | Shannon-Bound=66.65% | exc=20783 (3.52%)
[VERDICT] PASS
### opt-125m__attn_q.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\opt-125m__attn_q.f32] N=589824 | Parity=TRUE | Top7-3Bit=79.95% | Shannon-Bound=67.21% | exc=22022 (3.73%)
[VERDICT] PASS
### opt-125m__attn_v.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\opt-125m__attn_v.f32] N=589824 | Parity=TRUE | Top7-3Bit=79.26% | Shannon-Bound=66.40% | exc=20670 (3.50%)
[VERDICT] PASS
### opt-125m__embed.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\opt-125m__embed.f32] N=38608896 | Parity=TRUE | Top7-3Bit=76.39% | Shannon-Bound=65.87% | exc=983369 (2.55%)
[VERDICT] PASS
### opt-125m__lm_head.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\opt-125m__lm_head.f32] N=38608896 | Parity=TRUE | Top7-3Bit=76.39% | Shannon-Bound=65.87% | exc=983369 (2.55%)
[VERDICT] PASS
### opt-125m__mlp_down.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\opt-125m__mlp_down.f32] N=2359296 | Parity=TRUE | Top7-3Bit=80.03% | Shannon-Bound=66.67% | exc=88709 (3.76%)
[VERDICT] PASS
### opt-125m__mlp_up.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\opt-125m__mlp_up.f32] N=2359296 | Parity=TRUE | Top7-3Bit=79.22% | Shannon-Bound=66.25% | exc=82328 (3.49%)
[VERDICT] PASS
### opt-125m__norm.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\opt-125m__norm.f32] N=768 | Parity=TRUE | Top7-3Bit=69.27% | Shannon-Bound=53.15% | exc=0 (0.00%)
[VERDICT] PASS
### Qwen2.5-0.5B__attn_k.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\Qwen2.5-0.5B__attn_k.f32] N=114688 | Parity=TRUE | Top7-3Bit=86.50% | Shannon-Bound=68.12% | exc=6784 (5.92%)
[VERDICT] PASS
### Qwen2.5-0.5B__attn_o.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\Qwen2.5-0.5B__attn_o.f32] N=802816 | Parity=TRUE | Top7-3Bit=80.52% | Shannon-Bound=66.85% | exc=31483 (3.92%)
[VERDICT] PASS
### Qwen2.5-0.5B__attn_q.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\Qwen2.5-0.5B__attn_q.f32] N=802816 | Parity=TRUE | Top7-3Bit=84.88% | Shannon-Bound=67.91% | exc=43151 (5.37%)
[VERDICT] PASS
### Qwen2.5-0.5B__attn_v.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\Qwen2.5-0.5B__attn_v.f32] N=114688 | Parity=TRUE | Top7-3Bit=79.33% | Shannon-Bound=66.57% | exc=4042 (3.52%)
[VERDICT] PASS
### Qwen2.5-0.5B__embed.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\Qwen2.5-0.5B__embed.f32] N=136134656 | Parity=TRUE | Top7-3Bit=76.74% | Shannon-Bound=66.12% | exc=3625184 (2.66%)
[VERDICT] PASS
### Qwen2.5-0.5B__mlp_down.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\Qwen2.5-0.5B__mlp_down.f32] N=4358144 | Parity=TRUE | Top7-3Bit=76.52% | Shannon-Bound=66.25% | exc=112924 (2.59%)
[VERDICT] PASS
### Qwen2.5-0.5B__mlp_up.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\Qwen2.5-0.5B__mlp_up.f32] N=4358144 | Parity=TRUE | Top7-3Bit=78.20% | Shannon-Bound=66.26% | exc=137231 (3.15%)
[VERDICT] PASS
### Qwen2.5-0.5B__norm.f32
[XENO-VERIFY --weights C:\Users\Yuri\AppData\Local\Temp\opencode\codecmatrix\Qwen2.5-0.5B__norm.f32] N=896 | Parity=TRUE | Top7-3Bit=69.20% | Shannon-Bound=60.33% | exc=0 (0.00%)
[VERDICT] PASS
```

Cross-check: the Qwen `embed` line is **identical** to `docs/VERIFIED.md` §1b
(`N=136134656 | Parity=TRUE | Top7-3Bit=76.74% | Shannon-Bound=66.12% | exc=3625184 (2.66%)`),
which that section attributed to `lm_head`; the tensor is actually `model.embed_tokens.weight`
(Qwen2.5-0.5B has no separate `lm_head`). Same data, same numbers; only the tensor name differs.

Freivalds: the `--weights` path does not run it (`xeno_verify.c:284` dispatches to `run_weights`,
which prints no Freivalds line). The only Freivalds output available is the synthetic self-test,
re-run here:

```
[XENO-VERIFY] N=1048581 | Parity=TRUE | Top7-3Bit=74.60% | Shannon=65.78% | exc=20461 | Freivalds=(1,0)
[VERDICT] PASS
```

So **Freivalds on real weight matrices is NOT verified by this matrix** (no CLI path exposes it
with `--weights`).

## 5. Verdict

**Parity holds everywhere**: 32/32 tensors, `Parity=TRUE`, `[VERDICT] PASS` in every run.
The codec is lossless on all four architectures, all dtypes, embeddings, attention, MLP and norms.

**Compresses best** (lowest ratio): embeddings / lm_head (75.94–76.74 %, mean 76.3 %) and the
MLP projections (76.3–80.0 %, mean 77.9 %). They are large, dense, near-Gaussian matrices, and
their exception rate is the lowest (2.4–3.8 %). Norms have the lowest absolute ratio
(69.2–69.4 %) but see the caveat below.

**Compresses worst**: attention projections, in particular
- `distilgpt2 h.0.attn.c_proj` = **106.54 %** (larger than raw BF16), exc 12.60 %, gap +36.46 pts;
- `distilgpt2 h.0.attn.c_attn` (fused QKV) = 87.98 %, exc 6.41 %, gap +19.66;
- `Qwen2.5-0.5B` k_proj = 86.50 % and q_proj = 84.88 %, exc 5.92 / 5.37 %, gaps +18.4 / +17.0.

**Flagged tensors** (ratio far above the bound): the three above plus every norm
(gap +8.9 to +16.1 with exc = 0). The distilgpt2 `c_proj` is the only tensor where the codec is
a net loss against plain BF16, so it must be excluded / stored raw in any real deployment.

Why the gaps: the ratio is dominated by the exception rate, the bound only by exponent entropy.
From the size formula (`xeno_verify.c:80`, `comp = 3N/8 + N + 6·n_exc + 8`) each value costs
1.375 B and each exception 6 B more, so `ratio ≈ (1.375 + 6·exc_rate)/2`:
2.66 % exc → 76.7 % (measured 76.74), 12.60 % exc → 106.5 % (measured 106.54). The bound has no
exception term, hence the gap grows with the exception rate. Norms are the opposite case:
exc = 0 (the top-7 exponents cover the whole vector), the codec still pays 11 bits/value, while
the bound is low (53–60 %) because the exponent distribution is narrow.

Architecture ranking by mean gap: Jeeves +11.21 < opt-125m +12.73 < Qwen +12.93 < distilgpt2 +17.29.
The GPT-2 family is the hardest; the Llama-like ones are the easiest.

## 6. Limits (what this does NOT show)

- **One tensor per type, layer 0 only.** No per-layer variance, no statistical spread. A single
  small tensor (norm, 576–896 values) is decided by one or two 8-blocks.
- **The tool rounds f32 → BF16 first** (`f32_to_bf16_rne`, `xeno_verify.c:233`). For Qwen (bf16
  source) the conversion is exact; for Jeeves and distilgpt2 (fp32) and opt-125m (fp16) 8–16
  mantissa bits are discarded before coding. `Parity=TRUE` means "lossless round-trip of the
  BF16-rounded tensor", **not** of the original fp32/fp16 weights.
- The ratio denominator is `N * 2` bytes (BF16), not the f32 file size.
- `Shannon-Bound` is the **split-plane** bound `H(E)+8`; `docs/VERIFIED.md` §2 shows the joint
  bound is 0.088 b/w lower on synthetic Gaussian, so the real headroom is slightly larger than
  the gap column.
- **Tail path not exercised**: every tensor here has N a multiple of 8. The N % 8 tail is covered
  by the self-test (N=1048581), not by this matrix.
- `enc/dec GB/s` lines are timing noise on a loaded 2-core laptop and were not interpreted.
- Freivalds on real weights: not available in `--weights` mode (see §4).
