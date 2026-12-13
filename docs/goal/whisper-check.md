# Whisper-small codec check: re-verify the "193-315 %" claim

Scope: `C:\Users\Yuri\AppData\Local\Temp\opencode\whispercheck\` (scripts and dumps), report here.
No repo file changed, nothing downloaded. Source: the cached `Systran/faster-whisper-small`
blob `3e305921…70d671` (483 546 902 B, CTranslate2, no safetensors).

## What was done

1. **Parsing model.bin (no ctranslate2, no faster_whisper installed).** The file is a
   CTranslate2 binary without magic number. Layout recovered by walking it:
   `u32 version(6)`, `u16 len + "WhisperSpec\0"`, `u32 revision(3)`, `u32 nvar(404)`, then per
   variable `u16 len + name\0`, `u8 rank`, `rank × u32 dims`, `u8 dtype`, `u8 device`,
   4 B alignment padding, payload, trailing 4 B alignment.
   dtype is a CTranslate2 enum: 1 = FLOAT32 (5 tiny scalars), 2 = INT32 (4 tiny
   scalars), 4 = FLOAT16 (395 tensors). The file is **fp16**, not BF16.
2. Payload start of `decoder/embeddings/weight` = `0xbd`; the 1 000 000 samples from
   there decode as clean fp16 (0 non-finite, mean|v| 0.0139), which validates the parse.
   All 395 fp16 tensors decode to finite values (sample check, no NaN/inf).
3. Each tensor was converted to raw f32 and fed to `xeno_verify --weights`
   (rebuilt locally from `xeno_verify.c` with the documented gcc line, into the temp dir).

## Exact lines from `xeno_verify --weights` (temp dir)

```
[XENO-VERIFY --weights ...\decoder_embeddings_weight.f32] N=39832320 | Parity=TRUE | Top7-3Bit=76.40% | Shannon-Bound=65.94% | exc=1016097 (2.55%)
[XENO-VERIFY --weights ...\decoder_layer_0_attention_linear_0_weight.f32] N=589824 | Parity=TRUE | Top7-3Bit=89.94% | Shannon-Bound=68.21% | exc=41654 (7.06%)
[XENO-VERIFY --weights ...\decoder_layer_0_attention_linear_1_weight.f32] N=1179648 | Parity=TRUE | Top7-3Bit=77.79% | Shannon-Bound=66.47% | exc=35537 (3.01%)
[XENO-VERIFY --weights ...\decoder_layer_0_ffn_linear_0_weight.f32] N=2359296 | Parity=TRUE | Top7-3Bit=76.92% | Shannon-Bound=66.46% | exc=64230 (2.72%)
[XENO-VERIFY --weights ...\decoder_layer_0_ffn_linear_1_weight.f32] N=2359296 | Parity=TRUE | Top7-3Bit=77.13% | Shannon-Bound=66.30% | exc=65921 (2.79%)
[XENO-VERIFY --weights ...\encoder_conv1_weight.f32] N=184320 | Parity=TRUE | Top7-3Bit=95.70% | Shannon-Bound=69.35% | exc=16558 (8.98%)
[XENO-VERIFY --weights ...\encoder_conv2_weight.f32] N=1769472 | Parity=TRUE | Top7-3Bit=85.17% | Shannon-Bound=67.58% | exc=96843 (5.47%)
[XENO-VERIFY --weights ...\decoder_layer_2_self_attention_layer_norm_beta.f32] N=768 | Parity=TRUE | Top7-3Bit=167.32% | Shannon-Bound=74.63% | exc=251 (32.68%)
[XENO-VERIFY --weights ...\encoder_layer_0_self_attention_linear_0_weight.f32] N=1769472 | Parity=TRUE | Top7-3Bit=135.02% | Shannon-Bound=71.91% | exc=390888 (22.09%)
```

Full sweep of all 395 fp16 tensors. The exact C byte count
`n8*3 + N + exc_c*6 + 8` (with the tail path: every element past `8*(N/8)` is an exception)
was replayed in numpy; it reproduces every line above exactly (e.g. 167.32 % on the worst
tensor, 167.32 % vs 166.80 % when the 8 B header is dropped):

- ratio range **68.88 % .. 167.32 %**, exceptions **0.00 % .. 32.68 %**;
- **33 of 395 tensors exceed 100 %** of BF16;
- worst: `decoder/layer_2/self_attention/layer_norm/beta` 167.32 % (exc 32.68 %);
- best: 68.88 % with 0 exception (`encoder/layer_* /ffn/linear_0/bias`, etc.).

## Mechanism (task 3)

Top7-3Bit stores 3 bits per element (top-7 exponent codes + escape) + 1 byte of
sign+mantissa per element + 6 bytes per exception (4 B index + 2 B original BF16) + 8 B header.
So bytes/element = 1.375 + 6·exc_frac, i.e. ratio = (1.375 + 6·exc_frac)/2 of BF16.

- The exception is the whole cost: it costs 6 B but only saves a 0.375 B code, net +5.625 B.
- On the worst tensor, top-7 covers only **67.32 %** of exponents (251/768 outside), and the
  exponent histogram is flat (top exponent 14.32 %, 15+ distinct exponents above 1.5 %).
  So the "42-82 % of elements outside top-7" figure is in the right ballpark
  (measured 0-33 % exceptions; the coverage fraction = 100 − exc is 67-100 %).
  For the embeddings: top-7 = exponents 116-122 covers 97.45 % (exceptions 2.55 %).

## Verdict

**CONFIRMED** for the direction (the codec can and does grow whisper-small tensors well above
100 % of BF16, worst 167.32 %, 33/395 tensors over 100 %, driven by exceptions).

**REFUTED in the details:**
- The claimed range "193-315 % of BF16, 42-82 % exceptions" is NOT reproduced: the measured
  maximum over all 395 tensors is 167.32 % with 32.68 % exceptions.
- The previous agent called the weights "BF16". They are **fp16** (CTranslate2 FLOAT16,
  dtype 4); the codec path rounds them to BF16 before coding (`f32_to_bf16_rne`).
- "top-7 covers only 18-31 % of exponents" is not reproduced: coverage is 67-100 %
  (exceptions 0-33 %).

Parity is TRUE on every tensor run, so the codec is lossless here; it is only the size ratio
that is bad, and it is bad exactly when the exponent histogram is flat (norms, biases,
attention projections).
