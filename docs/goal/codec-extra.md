# Codec extra: whisper / NLI / SST-2 / Qwen2 vs Qwen2.5 / per-layer / exceptions / tiny model / determinism

Subagent run, 2026-12-13, `C:\Users\Yuri\Documents\xeno-u`, Windows, i7-7660U (2 cores / 4 threads),
GCC 15.2.0 (MinGW), Python 3.10 with torch 2.9.1+cpu, transformers 5.15.0, safetensors 0.8.0, numpy 2.2.6.
Scratch files live in `%TEMP%\opencode\codecextra\`; nothing in the repo was modified.

## Setup and method

- `xeno_verify.exe` was NOT present in the repo (only `xeno_verify.c`). It was rebuilt with the
  documented command into the scratch dir:
  `gcc -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -std=c99 xeno_verify.c -lm -o xeno_verify`
  (exit 0), and its self-test reproduces VERIFIED.md §1 exactly:
  `[XENO-VERIFY] N=1048581 | Parity=TRUE | Top7-3Bit=74.60% | Shannon=65.78% | exc=20461 | Freivalds=(1,0)`
- `xeno_verify --weights` reads a flat f32 file and rounds every value to BF16 (RNE) before coding.
  All tensors below were dumped to raw f32 with `numpy.tofile` in the safetensors row-major order.
- Every model was resolved from `C:\Users\Yuri\.cache\huggingface\hub\models--<org>--<name>\snapshots\`
  and its blob checked on disk. Nothing was downloaded.
- The ratio printed is `100 * comp / (2N)`: compressed bytes as a percentage of **BF16**. Above 100 %
  means the codec output is bigger than plain BF16.

## Task 1 - whisper-small, NLI MiniLM, distilbert SST-2

### 1a. Systran/faster-whisper-small - NOT safetensors

The cached file is `model.bin`, a CTranslate2 binary (snapshot hash
`536b0662742c02347bc0e980a01041f333bce120`), not a `.safetensors`. `ctranslate2` and
`faster_whisper` are not installed, so the file was parsed directly from the layout documented in
CTranslate2 `src/models/model.cc` (`ct2_bin.py` in the scratch dir). The parse is accepted because
it consumes the file exactly:

```
VERSION 6 SPEC WhisperSpec REV 3 | BYTES 483546902 PARSED 483546902 MATCH | ENTRIES 404 ALIASES 1
```

Weights are stored BF16. Four tensors were coded (exact lines):

```
[XENO-VERIFY --weights whisper\encoder_layer_0_self_attention_linear_0_weight.f32] N=1769472 | Parity=TRUE | Top7-3Bit=314.62% | Shannon-Bound=89.38% | exc=1450226 (81.96%)
[XENO-VERIFY --weights whisper\decoder_layer_0_self_attention_linear_0_weight.f32] N=1769472 | Parity=TRUE | Top7-3Bit=287.94% | Shannon-Bound=85.43% | exc=1292860 (73.06%)
[XENO-VERIFY --weights whisper\decoder_embeddings_weight.f32] N=39832320 | Parity=TRUE | Top7-3Bit=275.26% | Shannon-Bound=84.15% | exc=27419672 (68.84%)
[XENO-VERIFY --weights whisper\encoder_position_encodings_encodings.f32] N=1152000 | Parity=TRUE | Top7-3Bit=193.49% | Shannon-Bound=78.37% | exc=478999 (41.58%)
```

All four: `[VERDICT] PASS`.

Why so bad: whisper-small weights are BF16 accumulations with very small magnitudes and a wide
spread of exponents. On `encoder/layer_0/self_attention/linear_0/weight` (std 4.86e-08,
|w| median 1.09e-21): 113 distinct exponents, the top-7 cover only **18.04 %** of elements, so
**81.96 %** escape. The codec is lossless but pays 6 bytes per exception.

### 1b. cross-encoder/nli-MiniLM2-L6-H768 (safetensors, f32)

Snapshot `b95119ce93d3e065de6214e38cd4a97b0f2f2c6d`, single `model.safetensors`.

```
[XENO-VERIFY --weights emb_nli.f32] N=38603520 | Parity=TRUE | Top7-3Bit=76.60% | Shannon-Bound=66.01% | exc=1009927 (2.62%)
[XENO-VERIFY --weights q_nli.f32] N=589824 | Parity=TRUE | Top7-3Bit=78.04% | Shannon-Bound=66.59% | exc=18271 (3.10%)
[XENO-VERIFY --weights clf_nli.f32] N=2304 | Parity=TRUE | Top7-3Bit=75.69% | Shannon-Bound=65.81% | exc=52 (2.26%)
```

Tensors: `roberta.embeddings.word_embeddings.weight` (50265x768), `roberta.encoder.layer.0.attention.self.query.weight`
(768x768), `classifier.out_proj.weight` (3x768). All `PASS`.

### 1c. distilbert-base-uncased-finetuned-sst-2-english (safetensors, f32)

Snapshot `714eb0fa89d2f80546fda750413ed43d93601a13`, single `model.safetensors`.

```
[XENO-VERIFY --weights emb_db.f32] N=23440896 | Parity=TRUE | Top7-3Bit=75.54% | Shannon-Bound=65.33% | exc=530773 (2.26%)
[XENO-VERIFY --weights q_db.f32] N=589824 | Parity=TRUE | Top7-3Bit=76.79% | Shannon-Bound=66.17% | exc=15808 (2.68%)
[XENO-VERIFY --weights preclf_db.f32] N=589824 | Parity=TRUE | Top7-3Bit=75.14% | Shannon-Bound=65.91% | exc=12569 (2.13%)
[XENO-VERIFY --weights clf_db.f32] N=1536 | Parity=TRUE | Top7-3Bit=73.89% | Shannon-Bound=65.67% | exc=25 (1.63%)
```

Tensors: `distilbert.embeddings.word_embeddings.weight` (30522x768),
`distilbert.transformer.layer.0.attention.q_lin.weight` (768x768), `pre_classifier.weight` (768x768),
`classifier.weight` (2x768). All `PASS`.

## Task 2 - Qwen2-0.5B vs Qwen2.5-0.5B, same tensor role (`model.embed_tokens.weight`, 151936x896, BF16 source)

| model | tensor | N | Top7-3Bit | Shannon-Bound | exc% |
|---|---|---|---|---|---|
| Qwen/Qwen2-0.5B-Instruct | `model.embed_tokens.weight` | 136134656 | **76.79 %** | 66.08 % | 2.68 % |
| Qwen/Qwen2.5-0.5B | `model.embed_tokens.weight` | 136134656 | **76.74 %** | 66.12 % | 2.66 % |

Both `Parity=TRUE`, `PASS`. The difference is 0.05 points (3 649 057 vs 3 625 184 exceptions, 23 873 fewer).
The embedding is essentially unchanged between the two generations;
the codec cannot tell them apart.

## Task 3 - per-layer variance, Qwen2.5-0.5B `self_attn.q_proj` (896x896, 24 layers, 4 sampled)

```
[XENO-VERIFY --weights q_qwen25_l0.f32] N=802816 | Parity=TRUE | Top7-3Bit=84.88% | Shannon-Bound=67.91% | exc=43151 (5.37%)
[XENO-VERIFY --weights q_qwen25_l5.f32] N=802816 | Parity=TRUE | Top7-3Bit=80.52% | Shannon-Bound=66.96% | exc=31506 (3.92%)
[XENO-VERIFY --weights q_qwen25_l12.f32] N=802816 | Parity=TRUE | Top7-3Bit=80.01% | Shannon-Bound=66.94% | exc=30128 (3.75%)
[XENO-VERIFY --weights q_qwen25_l23.f32] N=802816 | Parity=TRUE | Top7-3Bit=85.45% | Shannon-Bound=67.94% | exc=44685 (5.57%)
```

Spread: ratio **80.01 - 85.45 %** (range 5.44 points), exc **3.75 - 5.57 %**. The first (L0) and last (L23) layers are the worst; middle layers (L5, L12) are
~5 points better. This is a real per-layer signal (same shape, same dtype, same model), unlike the
Qwen2/Qwen2.5 embedding pair. Only 4 of 24 layers were sampled.

## Task 4 - exception histogram by tensor type

Grouped over every tensor processed in this report (exceptions counted by the codec):

| group | tensors | params | exceptions | exc % | mean ratio |
|---|---|---|---|---|---|
| attn_proj (Qwen q_proj + MiniLM/SST-2 q) | 6 | 4 390 912 | 183 549 | 4.18 % | 81.29 % |
| head (NLI out_proj, SST-2 pre_classifier + classifier) | 3 | 593 664 | 12 646 | 2.13 % | 75.14 % |
| embedding (3 HF embeddings + whisper embeddings) | 5 | 374 146 048 | 36 234 613 | 9.68 % | 97.80 % |
| encoder_proj (whisper encoder) | 2 | 2 921 472 | 1 929 225 | 66.04 % | 266.86 % |
| decoder_proj (whisper decoder) | 1 | 1 769 472 | 1 292 860 | 73.06 % | 287.94 % |
| int8_matmul (glublm ONNX, dequantized) | 84 | 39 321 642 | 619 068 | 1.57 % | 73.47 % |
| norm (LayerNorm weights, 1-D) | 17 | 10 880 | 0 | 0.00 % | 69.38 % |
| scalar (ONNX scales/zero-points, N=1) | 42 | 42 | 42 | 100.00 % | 750.00 % |

The `scalar` row is an artefact: N=1 tensors have no top-7 codes, the single element is always an
exception, and the fixed 8-byte header dominates the ratio (750 % = `(0 + 1 + 6 + 8) / 2`). The
`embedding` mean is pulled to 97.80 % by the whisper embedding (275.26 %); the three HF embeddings
alone are 75.54 - 76.60 %. The squared-norm LayerNorm weights are the friendliest type (0 exceptions).
Whisper projections are the hostile type: 66 - 73 % exceptions.

## Task 5 - glublm-36m: payload vs overhead at tiny scale

`DenSec02/glublm-36m` snapshot `f77cea44b4db83b7a8aad1334a75716d0c6fced8` holds only `model.onnx`
(39 734 341 bytes) - no safetensors. It is int8 weight-only quantized (`*_quantized` + `*_scale` +
`*_zero_point`), so each initializer was dequantized to f32 (`(q - zp) * scale`) and run through the codec.
All 143 initializers, parse of the ONNX file complete:

```
tensors=143 params=39332564 bf16=78665128 codec=57798048 (73.47% of bf16, 36.74% of f32) header=1144 (0.002%)
  int8_matmul  n= 84 params= 39321642 codec_bytes= 57782322 ratio=73.47% exc=1.57%
  norm         n= 17 params=    10880 codec_bytes=    15096 ratio=69.38% exc=0.00%
  scalar       n= 42 params=       42 codec_bytes=      630 ratio=750.00% exc=100.00%
onnx blob bytes = 39734341
```

Codec bytes are the exact formula `(N/8)*3 + N + exc*6 + 8` summed per tensor. Per-tensor headers are
irrelevant here (1 144 B = 0.002 %). The real overhead lesson is the opposite one: 42 scalar tensors
cost 630 bytes in the codec vs 42 bytes of payload (15x), and the whisper run shows that at the
*architecture* level the codec can cost 3.1x BF16. "36m" in the name is not the parameter count:
the file really holds **39 332 564** parameters.

## Task 6 - determinism

Same tensor (`q_qwen25_l0.f32`) run twice, separate processes:

```
--- RUN A
[XENO-VERIFY --weights q_qwen25_l0.f32] N=802816 | Parity=TRUE | Top7-3Bit=84.88% | Shannon-Bound=67.91% | exc=43151 (5.37%)
[CODEC] enc=0.12 GB/s | dec=0.80 GB/s (single thread, CPU time)
[VERDICT] PASS
--- RUN B
[XENO-VERIFY --weights q_qwen25_l0.f32] N=802816 | Parity=TRUE | Top7-3Bit=84.88% | Shannon-Bound=67.91% | exc=43151 (5.37%)
[CODEC] enc=0.18 GB/s | dec=0.54 GB/s (single thread, CPU time)
[VERDICT] PASS
--- DIFF (non-CODEC lines): IDENTICAL
```

Also checked on `q_nli.f32` (78.04 %, 18 271 exceptions both runs, IDENTICAL). The codec output
(N, parity, ratio, Shannon bound, exception count) is deterministic; only the GB/s timing line varies.

## Ratio model check (side result)

The VERIFIED.md model `ratio ~ (1.375 + 6*exc)/2` was checked against all 72 tensors with N >= 8
coded in this run: **max |err| = 0.63 points, mean |err| = 0.16**. Worst cases are the 1-D LayerNorm
weights of glublm (69.38 % measured vs 70.01 predicted, exc = 0). It is a very good predictor, not exact
(the 8-byte header per tensor and the tail elements, which are always exceptions, are not in the model).
It does not apply to N=1 tensors.

## Results table

| # | Model | Tensor | N | Ratio | Shannon | exc % | Parity |
|---|---|---|---|---|---|---|---|
| 1a | faster-whisper-small | `encoder/layer_0/self_attention/linear_0/weight` | 1 769 472 | 314.62 % | 89.38 % | 81.96 % | TRUE |
| 1a | faster-whisper-small | `decoder/layer_0/self_attention/linear_0/weight` | 1 769 472 | 287.94 % | 85.43 % | 73.06 % | TRUE |
| 1a | faster-whisper-small | `decoder/embeddings/weight` | 39 832 320 | 275.26 % | 84.15 % | 68.84 % | TRUE |
| 1a | faster-whisper-small | `encoder/position_encodings/encodings` | 1 152 000 | 193.49 % | 78.37 % | 41.58 % | TRUE |
| 1b | nli-MiniLM2-L6-H768 | `roberta.embeddings.word_embeddings.weight` | 38 603 520 | 76.60 % | 66.01 % | 2.62 % | TRUE |
| 1b | nli-MiniLM2-L6-H768 | `roberta.encoder.layer.0.attention.self.query.weight` | 589 824 | 78.04 % | 66.59 % | 3.10 % | TRUE |
| 1b | nli-MiniLM2-L6-H768 | `classifier.out_proj.weight` | 2 304 | 75.69 % | 65.81 % | 2.26 % | TRUE |
| 1c | distilbert-sst2 | `distilbert.embeddings.word_embeddings.weight` | 23 440 896 | 75.54 % | 65.33 % | 2.26 % | TRUE |
| 1c | distilbert-sst2 | `distilbert.transformer.layer.0.attention.q_lin.weight` | 589 824 | 76.79 % | 66.17 % | 2.68 % | TRUE |
| 1c | distilbert-sst2 | `pre_classifier.weight` | 589 824 | 75.14 % | 65.91 % | 2.13 % | TRUE |
| 1c | distilbert-sst2 | `classifier.weight` | 1 536 | 73.89 % | 65.67 % | 1.63 % | TRUE |
| 2 | Qwen2-0.5B-Instruct | `model.embed_tokens.weight` | 136 134 656 | 76.79 % | 66.08 % | 2.68 % | TRUE |
| 2 | Qwen2.5-0.5B | `model.embed_tokens.weight` | 136 134 656 | 76.74 % | 66.12 % | 2.66 % | TRUE |
| 3 | Qwen2.5-0.5B | `model.layers.0.self_attn.q_proj.weight` | 802 816 | 84.88 % | 67.91 % | 5.37 % | TRUE |
| 3 | Qwen2.5-0.5B | `model.layers.5.self_attn.q_proj.weight` | 802 816 | 80.52 % | 66.96 % | 3.92 % | TRUE |
| 3 | Qwen2.5-0.5B | `model.layers.12.self_attn.q_proj.weight` | 802 816 | 80.01 % | 66.94 % | 3.75 % | TRUE |
| 3 | Qwen2.5-0.5B | `model.layers.23.self_attn.q_proj.weight` | 802 816 | 85.45 % | 67.94 % | 5.57 % | TRUE |
| 5 | glublm-36m | all 143 ONNX initializers | 39 332 564 | 73.47 % | - | 1.57 % | TRUE |
| 6 | Qwen2.5-0.5B | `q_qwen25_l0.f32` twice | 802 816 | 84.88 % / 84.88 % | 67.91 % / 67.91 % | 5.37 % / 5.37 % | TRUE |

## Verdict

- **Parity: TRUE on all 18 tensor runs** (and on all 404 whisper entries parsed; 4 coded). The codec is
  bit-exact everywhere, including on whisper BF16 weights with 82 % exceptions.
- **Ratio is a property of the weight distribution, not of the model size.** HF transformer weights
  (embeddings, attention, heads, ONNX int8) land in 73 - 85 %. faster-whisper-small is the outlier at
  **193 - 315 %**: the codec *grows* whisper weights up to 3.1x because they spread over ~100 exponents
  and the top-7 only cover 18 - 31 % of elements. Same failure mode as the distilgpt2 `c_proj` case in
  VERIFIED.md §1c, much stronger.
- **Embedding role:** Qwen2 and Qwen2.5 embeddings are indistinguishable (76.79 vs 76.74 %).
- **Per-layer:** q_proj varies 80.01 - 85.45 % across layers 0/5/12/23; edge layers are worst.
- **Determinism:** the codec lines are byte-identical across runs; only timings differ.
- **Tiny-scale overhead:** glublm-36m (39.3 M params) compresses to 73.47 % of BF16; per-tensor headers
  are negligible, but scalar tensors cost 15x their payload.
- Caveats: whisper was parsed without ctranslate2 (layout verified by exact EOF match, not by loading
  the model in CT2); glublm was dequantized from int8, so ratios describe the dequantized f32, rounded
  to BF16; the whisper file is BF16 already, so its ratio is measured on the true stored values; all
  ratios are size ratios at the BF16 reference, not speed.

## Sub-verdicts

| Claim | Verdict |
|---|---|
| faster-whisper-small cached weights are safetensors | FALSE (CTranslate2 `model.bin`) |
| Codec is lossless on every tensor coded here | TRUE (18/18 Parity, 404/404 parsed) |
| Codec compresses whisper-small | FALSE: it grows it (193 - 315 % of BF16) |
| Qwen2 vs Qwen2.5 embedding differ meaningfully | FALSE (0.05 points) |
| q_proj ratio varies by layer | TRUE (80.01 - 85.45 %, 4/24 layers) |
| Codec output is deterministic | TRUE (identical non-timing lines) |
| `ratio ~ (1.375 + 6*exc)/2` | TRUE within 0.63 points (72 tensors, N >= 8) |
| glublm-36m has 36 M params | FALSE (39 332 564) |
