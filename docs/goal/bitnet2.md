# BitNet round 2: second ternary source, combined codec, ternary pruning verdict

Machine: i7-7660U (2C/4T), 16 GB, Windows, MinGW GCC 15.2.0. Every number below was produced by
a command pasted in this file; the outputs are saved under
`C:\Users\Yuri\AppData\Local\Temp\opencode\bitnet2\` (scripts + raw `.out` files). No download was
made: both models were already in the HF cache. No repo file was modified.

Notation: percentages are of the BF16 size unless stated. `b/w` = bits per weight.
`xeno_verify.exe` was not in the repo root, so the temp copy
`C:\Users\Yuri\AppData\Local\Temp\opencode\bitnet\xeno_verify.exe` (built earlier from
`xeno_verify.c`) was copied into `bitnet2\` and run from there.

## 1. Bitnet-Llama-105M, the second ternary source

Source: `C:\Users\Yuri\.cache\huggingface\hub\models--orderondemand--Bitnet-Llama-105M\snapshots\d7b387e0bbf655b96f1045ac847f444dad3c285a\model.safetensors`
(`inv105.py`, `zeros105.py`).

```
files: ['...\models--orderondemand--Bitnet-Llama-105M\snapshots\d7b387e0bbf655b96f1045ac847f444dad3c285a\model.safetensors']
num tensors: 57
dtypes: {'F32': 57}
total elements: 105785088
lm_head.weight                                               F32    [32000, 768]
model.embed_tokens.weight                                    F32    [32000, 768]
model.layers.0.input_layernorm.weight                        F32    [768]
model.layers.0.mlp.down_proj.weight                          F32    [768, 2048]
model.layers.0.mlp.gate_proj.weight                          F32    [2048, 768]
model.layers.0.mlp.up_proj.weight                            F32    [2048, 768]
model.layers.0.post_attention_layernorm.weight               F32    [768]
model.layers.0.self_attn.k_proj.weight                       F32    [1536, 768]
model.layers.0.self_attn.o_proj.weight                       F32    [768, 1536]
model.layers.0.self_attn.q_proj.weight                       F32    [1536, 768]
model.layers.0.self_attn.v_proj.weight                       F32    [1536, 768]
... (6 layers, same 7 linears each) ...
model.norm.weight                                           F32    [768]
```

Zero census over the whole file (`zeros105.py`, exact `t == 0` count):

```
total elements: 105785088
zeros: 768 (0.0007%)
lm_head.weight                                          n= 24576000 zeros=        0 (  0.000%) uniq=1972801 first=[-0.12887683510780334, -0.12768809497356415, ...]
model.embed_tokens.weight                               n= 24576000 zeros=      768 (  0.003%) uniq=1972409 first=[-0.11413712054491043, -0.10751320421695709, ...]
model.layers.0.input_layernorm.weight                    n=      768 zeros=        0 (  0.000%) uniq=768 first=[0.9742717742919922, ...]
model.layers.0.mlp.down_proj.weight                      n=  1572864 zeros=        0 (  0.000%) uniq=1557108 first=[-0.038837745785713196, ...]
model.layers.0.mlp.gate_proj.weight                      n=  1572864 zeros=        0 (  0.000%) uniq=1557869 first=[-0.06356281787157059, ...]
...
model.norm.weight                                       n=      768 zeros=        0 (  0.000%) uniq=768 first=[1.0152664184570312, ...]
```

Two linear tensors dumped as raw f32 (`dump105.py`, row-major) and run through the codec:

```
model.layers.0.mlp.gate_proj.weight shape=(2048, 768) n=1572864 -> ...\bitnet2\model_layers_0_mlp_gate_proj_weight.f32
model.layers.0.self_attn.q_proj.weight shape=(1536, 768) n=1179648 -> ...\bitnet2\model_layers_0_self_attn_q_proj_weight.f32

[XENO-VERIFY --weights ...\model_layers_0_mlp_gate_proj_weight.f32] N=1572864 | Parity=TRUE | Top7-3Bit=80.16% | Shannon-Bound=66.69% | exc=59845 (3.80%)
[CODEC] enc=0.06 GB/s | dec=1.05 GB/s (single thread, CPU time)
[VERDICT] PASS

[XENO-VERIFY --weights ...\model_layers_0_self_attn_q_proj_weight.f32] N=1179648 | Parity=TRUE | Top7-3Bit=76.39% | Shannon-Bound=66.27% | exc=30049 (2.55%)
[CODEC] enc=0.21 GB/s | dec=0.79 GB/s (single thread, CPU time)
[VERDICT] PASS
```

Comparison with BitNet-2B (`docs/goal/bitnet.md`):

| | BitNet-b1.58-2B-4T | Bitnet-Llama-105M |
|---|---|---|
| Storage dtype | U8 packed 2-bit + BF16 scales, BF16 embed | F32 all |
| Zero fraction | **42.2109%** (exact ternary decode) | **0.0007%** (768/105 785 088) |
| Distinct values in a linear | 3 ({-1,0,+1}) | ~1.56M of 1.57M (dense f32) |
| Top7-3Bit | **68.75%**, 0 exceptions | **76.39-80.16%**, exc 2.55-3.80% |
| Shannon bound | 56.00-56.25% | 66.27-66.69% |

- Verdict: this checkpoint is **not** ternary, despite the name. Its weights are dense f32
  (nearly every value distinct, essentially no zeros), and the codec behaves like on any dense
  model (76-80%, same band as Qwen/Jeeves), not like on BitNet-2B (68.75% flat).
- 105M params x 4 bytes = 423 MB of f32 that a 2-bit ternary format would hold in ~26 MB, but
  there is nothing ternary to pack here.

## 2. Combined codec on BitNet-2B (Base-243 vs Top7-3Bit)

One packed U8 tensor, `model.layers.0.self_attn.q_proj.weight` (640 x 2560 U8 = 1 638 400 bytes,
unpacked to 6 553 600 ternary weights, `codec_combined.py`, exact inverse of `pack_weights`):

```
tensor model.layers.0.self_attn.q_proj.weight: packed U8 (640, 2560) = 1638400 bytes -> 6553600 ternary weights
code hist [-]=1649645 [0]=3251715 [+]=1652240 [3]=0
zero fraction = 3251715/6553600 = 49.6172%
64-blocks = 102400  all-zero = 1059 (1.0342%)

codec                                     bytes    %BF16  vs packed2bit  b/w
raw BF16                               13107200 100.000%        0.1250x  16.0000 b/w
native 2-bit U8 packed                  1638400  12.500%        1.0000x  2.0000 b/w
Top7-3Bit (measured 68.75%)             9011200  68.750%        0.1818x  11.0000 b/w
Base-243 dense 14B/64                   1433600  10.938%        1.1429x  1.7500 b/w
Base-243 zero blocks skipped            1418774  10.824%        1.1548x  1.7319 b/w
Base-243 zero block = 1B hdr            1419833  10.832%        1.1539x  1.7332 b/w
iid ternary entropy H(z)+(1-z)          1231901   9.399%        1.3300x  1.5038 b/w
```

- Top7-3Bit is the *same* 68.75% measured before (`docs/goal/bitnet.md` section 3): ternary has
  only two exponents, so the exponent plane drops to 3 bits while the 8-bit sign+mantissa plane
  stays raw -> 11 bits/weight, 0 exceptions. The byte count below applies that measured 11 b/w
  to this tensor; the codec itself was not re-run on this dump. It is 5.5x **larger** than the
  model's own packed 2-bit storage.
- Base-243 (14 B per 64 weights) is **1.1429x smaller than the packed 2-bit storage** and
  6.4x smaller than Top7-3Bit. Skipping the measured 1.03% all-zero blocks buys only 0.8%
  more (1.1548x vs 1.1429x).
- **Winner for ternary: Base-243** (1.73-1.75 b/w vs 2 b/w packed vs 11 b/w Top7). Top7-3Bit is
  a general BF16 codec, not a ternary codec: it keeps 11 bits where 1.58 bits suffice.

## 3. BitNet embedding (lm_head-equivalent) through the spectral tool

`embed_tokens.f32` = `model.embed_tokens.weight` (128256 x 2560, the output projection is tied
in this model), dumped earlier:

```
& C:\Users\Yuri\AppData\Local\Temp\sl_fix.exe --weights ...\bitnet\embed_tokens.f32 128256 2560

=== Real LM-head: ...\embed_tokens.f32 (V=128256, D=2560) ===
  Build (SVD32 + Cluster + DualBounds): 85258.0 ms (SpecIdx=4.69 MiB vs Dense=313.12 MiB)
  Dense INT8 B=1       : 158.750 ms/tok (    6.3 tok/s) [baseline 1.00x]
  NEW Spectral-32D BVH : 203.875 ms/tok (    4.9 tok/s) |  0.78x | eval=52.713% | misses=0/16
```

- `eval=52.713%`, `misses=0/16` (parity exact: every argmax matches the dense result).
- 52.713% matches the 52.7% already recorded for this embedding (`docs/goal/PLAN.md` item 6):
  the number reproduces.
- It still **loses** on speed (0.78x): only ~47% of rows are pruned, and the BVH traversal plus
  bound tests cost more than the rows saved. Same verdict as the Qwen lm_head (0.27-0.85x).

Extra spot check on a ternary linear (`model_layers_0_self_attn_q_proj_weight.f32`, 640 x 2560):

```
=== Real LM-head: ...\model_layers_0_self_attn_q_proj_weight.f32 (V=640, D=2560) ===
  Build (SVD32 + Cluster + DualBounds): 824.0 ms (SpecIdx=0.02 MiB vs Dense=1.56 MiB)
  Dense INT8 B=1       : 18.562 ms/tok (   53.9 tok/s) [baseline 1.00x]
  NEW Spectral-32D BVH :  9.938 ms/tok (  100.6 tok/s) |  1.87x | eval=75.459% | misses=0/16
```

## 4. Verdict: does the ternary zero structure help pruning?

- **No, not measurably.** The embedding of BitNet-2B is BF16 dense (0 exact zeros measured,
  `docs/goal/bitnet.md` section 2) and evaluates at 52.713%, exactly like the dense Qwen
  lm_head family. The ternary zero structure of the BitNet *linears* does not reach the
  embedding, and even on a ternary linear (49.62% zeros) the evaluation is 75.459%, i.e. the
  bounds prune ~a quarter of the rows, and speed is a small-matrix artifact (1.87x at V=640,
  0.78x at V=128256).
- Evaluation is driven by the geometry of the rows (how well 32 spectral dimensions bound
  them), not by the fraction of zero weights: a zero weight is just a small coordinate, and
  the ternary linears are not sparser in the sense the bounds exploit.
- Parity is exact in all runs (`misses=0/16`), so this is a speed/size statement, not a
  correctness one: the lower bound is valid, it is simply not tight enough to win.

## Verdict table

| Claim | Verdict |
|---|---|
| Bitnet-Llama-105M is a ternary source | **FALSE**: 0.0007% zeros, dense f32, ~1.56M distinct values per linear |
| Second ternary source confirms the Top7 68.75% flat result | **FALSE**: 76.39-80.16% with exceptions (dense behaviour) |
| Top7-3Bit on BitNet q_proj = 68.75% | MIXED: 68.75% comes from `bitnet.md` (three tensors, 0 exceptions); not re-run on this q_proj dump here. The zero fraction (49.6172%) and zero blocks (1.0342%) of this tensor are re-measured |
| Base-243 beats packed 2-bit on ternary | TRUE: 1.1429x (1.1548x with zero blocks skipped) |
| Base-243 beats Top7-3Bit on ternary | TRUE: 6.4x smaller (1 418 774 vs 9 011 200 bytes) |
| BitNet embed spectral eval = 52.713% | TRUE (reproduces 52.7%) |
| Spectral pruning speeds up the BitNet embed | **FALSE**: 0.78x (Dense 158.75 ms vs 203.875 ms) |
| Ternary zero structure helps pruning | **FALSE** (eval 52.713% on the dense embed, 75.459% on a ternary linear; 0.78x / small-V only) |

Not measured / limits: the actual Base-243 encoder byte count is a cost model (no encoder binary
was run here, as in `bitnet.md`); Top7-3Bit for the combined test reuses the structure measured on
three tensors (11 bits/weight, 0 exceptions), it was not re-run on the q_proj dump; the 1.87x on
the 640-row q_proj is a small-matrix timing and does not generalize.
