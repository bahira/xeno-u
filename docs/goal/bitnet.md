# BitNet b1.58 2B4T: real ternary measurement + codec audit

Machine: i7-7660U (2C/4T), 16 GB, Windows, MinGW GCC 15.2.0. All numbers below come from the
commands pasted in this file (outputs saved under
`C:\Users\Yuri\AppData\Local\Temp\opencode\bitnet\`). A claim without a run is marked UNVERIFIED.

Source: `C:\Users\Yuri\.cache\huggingface\hub\models--microsoft--bitnet-b1.58-2B-4T\snapshots\04c3b9ad9361b824064a1f25ea60a8be9599b127\model.safetensors`
(blob `8143ae115ed6babe5e5ada8fb8c5b769d8f417802b2db042ad98b4f7ed73975b`, 1 178 623 988 bytes).

Note: `xeno_verify.exe` was **not** present in the repo root, so it was rebuilt from
`xeno_verify.c` into the temp dir with the documented command (BUILD OK, GCC 15.2.0).
The repo was not modified.

## 1. Tensor inventory

`safetensors.numpy`/torch over the snapshot (`inventory.py`):

```
num tensors: 542
dtypes: {'BF16': 332, 'U8': 210}
total elements: 849787090
model.embed_tokens.weight             BF16 [128256, 2560]
model.layers.0.input_layernorm.weight BF16 [2560]
model.layers.0.mlp.down_proj.weight   U8   [640, 6912]   + weight_scale BF16 [1]
model.layers.0.mlp.gate_proj.weight   U8   [1728, 2560]  + weight_scale BF16 [1]
model.layers.0.mlp.up_proj.weight     U8   [1728, 2560]  + weight_scale BF16 [1]
model.layers.0.self_attn.q_proj.weight U8  [640, 2560]   + weight_scale BF16 [1]
model.layers.0.self_attn.k_proj.weight U8  [160, 2560]   + weight_scale BF16 [1]
model.layers.0.self_attn.v_proj.weight U8  [160, 2560]   + weight_scale BF16 [1]
model.layers.0.self_attn.o_proj.weight U8  [640, 2560]   + weight_scale BF16 [1]
... (30 layers, 7 linears each = 210 packed U8 tensors, 210 BF16 scales)
model.norm.weight                    BF16 [2560]
```

- 210 ternary linears are stored as `U8`, 4 weights per byte (2-bit codes), packed along dim 0,
  plus one BF16 scalar `weight_scale` each. Logical ternary weights: **2 084 044 800**.
- BF16 tensors: 328 775 890 elements (embedding 128256x2560 + norms + scales).
- The format is documented in the installed `transformers\integrations\bitnet.py`:
  `pack_weights` stores `w+1` in 2 bits, four rows per byte (`packed[r]` holds rows `4r..4r+3`
  in bits `2i`); `unpack_weights` returns codes minus 1. Code 0 = -1, code 1 = 0, code 2 = +1.

## 2. Zero fraction and zero-block census

Exact decode of every packed byte (`measure2.py`, true row-major logical order, 64-element
blocks, no block crossing a tensor boundary):

```
unpack_rows: reference check OK
SUMMARY2 {"code_hist": [602163685, 879693294, 602187821, 0], "n_ternary": 2084044800,
          "n_blocks": 32563200, "block_all_code": [0, 797132, 0, 0], "elapsed_s": 527.6}
code 0 (-1): 602163685 (28.8940%) | constant-64-blocks 0 (0.0000%)
code 1 ( 0): 879693294 (42.2109%) | constant-64-blocks 797132 (2.4480%)
code 2 (+1): 602187821 (28.8951%) | constant-64-blocks 0 (0.0000%)
code 3:      0            (0.0000%) | never occurs
```

- **Zero fraction over the whole model: 42.2109%** (879 693 294 / 2 084 044 800). +1 and -1 are
  equal to 0.004%, which is what identifies code 1 as the zero.
- **Zero-block census: 797 132 / 32 563 200 blocks = 2.4480%** of 64-weight blocks are all zero.
- BF16 tensors (embedding, norms): 0 exact zeros out of 328 775 890 elements.
- Distribution (from `calc.py`): q_proj 46.751% zeros, k_proj 44.654%, gate_proj 42.363%,
  o_proj 41.840%, up_proj 41.611%, down_proj 41.311%, v_proj 37.641%. All-zero blocks are
  concentrated: gate_proj and up_proj each 4.760%, v_proj 0.536%, q_proj 0.084%, k_proj 0.035%,
  o_proj 0.018%, **down_proj 0.000%**. Top tensors: `layers.1.mlp.gate_proj` 43.591% of its blocks
  (60.080% zeros), `layers.1.mlp.up_proj` 43.591%, then layers 2 and 3 decreasing.

## 3. Per-tensor codec runs (`xeno_verify --weights`, rebuilt binary)

Dumps are raw little-endian f32, row-major logical order, values {-1,0,+1} (the per-tensor BF16
scale is a single constant; applying it would only rename the non-zero exponent, so the codec
sees the same two exponents either way).

Three representative tensors (`layers.0`):

```
[XENO-VERIFY --weights model_layers_0_self_attn_q_proj_weight.f32] N=6553600 | Parity=TRUE | Top7-3Bit=68.75% | Shannon-Bound=56.25% | exc=0 (0.00%)
[CODEC] enc=0.10 GB/s | dec=0.14 GB/s (single thread, CPU time)
[VERDICT] PASS

[XENO-VERIFY --weights model_layers_0_mlp_gate_proj_weight.f32] N=17694720 | Parity=TRUE | Top7-3Bit=68.75% | Shannon-Bound=56.04% | exc=0 (0.00%)
[CODEC] enc=0.11 GB/s | dec=0.67 GB/s (single thread, CPU time)
[VERDICT] PASS

[XENO-VERIFY --weights model_layers_0_mlp_down_proj_weight.f32] N=17694720 | Parity=TRUE | Top7-3Bit=68.75% | Shannon-Bound=56.00% | exc=0 (0.00%)
[CODEC] enc=0.05 GB/s | dec=0.16 GB/s (single thread, CPU time)
[VERDICT] PASS
```

The expectation "Top7-3Bit near 100% because ternary is nearly incompressible" is **not** what
happens: Top7-3Bit = exactly 11/16 = **68.75%** on ternary data, with **0 exceptions**. The
exponent plane collapses from 8 bits to 3 (only two exponents exist: zero and 0x7F), while the
sign+mantissa plane is kept raw at 8 bits. So the codec does compress ternary (by 31.25% of
BF16), but to 11 bits/weight, which is still ~7x above Base-243.

## 4. Base-243 expected cost

From `calc.py` (z = 0.422109 measured, zero-block fraction zb = 0.024480 measured):

```
log2(3) entropy floor            = 1.584963 b/w  -> 10.0949x vs BF16
5 trits/byte (243 = 2^7.9248)     = 1.6000 b/w    -> 10.0000x vs BF16
FOULEK-243 14 B / 64 weights      = 1.7500 b/w    -> 9.1429x vs BF16
with zero blocks skipped         = 1.707161 b/w  -> 9.3723x vs BF16
zero block = 1-byte header only   = 1.710221 b/w  -> 9.3555x vs BF16
iid ternary entropy H(z)+(1-z)    = 1.560314 b/w  -> 10.2543x vs BF16
native 2-bit U8 storage           = 2.0 b/w       -> 8.0000x vs BF16
```

- Dense ternary: 1 byte holds 5 trits = 7.9248 payload bits, so 8/5 = **1.6 bits/weight**
  (10.0x vs BF16); the FOULEK-243 block format (14 bytes per 64 weights, 1-byte header) is
  **1.75 bits/weight** (9.14x). The task's "5 trits/byte = 1.75 bits/weight" mixes the two:
  1.75 comes from the 14-byte block, not from 5 trits/byte.
- Measured 42.21% zeros and 2.448% zero blocks lower the real cost only slightly:
  (1-zb)*1.75 = **1.707 b/w** (9.37x) if zero blocks are free, 1.710 b/w if they cost a 1-byte
  header. The iid entropy given the measured zero fraction is 1.560 b/w (10.25x).
- The "30.1x" figure of `VERIFIED.md` section 2 is **not reproduced on real BitNet weights**: it
  needs ~75% zero blocks; the real model has 2.448%, so skipping buys ~2.5% of size, not 3.3x.

## 5. Largest tensor: Top7-3Bit vs Shannon bound

`model.embed_tokens.weight` (128256x2560 BF16, 328 335 360 elements) dumped to f32 and run:

```
[XENO-VERIFY --weights embed_tokens.f32] N=328335360 | Parity=TRUE | Top7-3Bit=79.49% | Shannon-Bound=66.58% | exc=11752623 (3.58%)
[CODEC] enc=0.05 GB/s | dec=0.29 GB/s (single thread, CPU time)
[VERDICT] PASS
```

Top7-3Bit is 12.91 points above the Shannon split-plane bound (79.49% vs 66.58%), i.e. the
codec leaves that much headroom on dense BF16 embeddings - the same order as the Qwen lm_head
result (76.74% vs 66.12%, `VERIFIED.md` 1b). On ternary weights the gap is 68.75% vs 56.00-56.25%.

## Verdict

| Claim | Verdict |
|---|---|
| Ternary weights: 2 084 044 800, zero fraction **42.2109%** | TRUE (exact decode, whole model) |
| 64-block census: **2.4480%** all-zero blocks (true logical order) | TRUE (data-dependent) |
| Base-243 dense ternary = 1.75 b/w = **9.14x** vs BF16 (1.6 b/w = 10.0x pure packing) | TRUE (arithmetic) |
| Zero-block skipping gives 9.37x, not 30x | TRUE (measured zb) |
| Top7-3Bit on ternary = **68.75%**, 0 exceptions, parity TRUE | TRUE (3 tensors + structure) |
| Top7-3Bit on the largest tensor = 79.49%, Shannon 66.58% | TRUE (one tensor) |
| "Top7-3Bit near 100% on ternary" | FALSE (it is 68.75%) |
| Zero fraction / zero blocks per tensor | Data-dependent: 37.6-49.6% zeros; 0% (down_proj) to 43.6% (layer-1 gate) zero blocks |
| Real Base-243 encoder/decoder byte count and speed | NOT MEASURED (no encoder run here; only the exact cost model) |

What could not be measured: an actual Base-243 encode/decode pass (its real header overhead and
throughput), and kernel speed of ternary decoding. What is data-dependent: everything about
sparsity - the 42.21% zero fraction and 2.448% zero blocks are properties of these trained
weights, not of 1.58-bit formats in general.
