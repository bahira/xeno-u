# FOULEK H(E,M) split-plane audit on real text tokens (TOP-25 #19)

Offline run, no downloads. Script: `C:\Users\Yuri\AppData\Local\Temp\opencode\foulektext\text_entropy.py`
(output kept in `run.out` / `run.err` next to it). Every number below is copied from that run.

## Setup

- Dataset: `wikitext-2-raw-v1/test` read directly from the cached parquet
  (`C:\Users\Yuri\.cache\huggingface\hub\datasets--Salesforce--wikitext\snapshots\...\test-00000-of-00001.parquet`):
  1 289 979 chars, 7 248 lines.
  `load_dataset('wikitext', ...)` fails offline (`ConnectionError: Couldn't reach 'wikitext' on the Hub
  (OfflineModeIsEnabled)`) because it needs the Hub to resolve the dataset even with files cached.
  The `datasets--wikitext` cache itself holds only a README; the real data lives under `Salesforce/wikitext`.
  Reading the parquet with pandas bypasses the resolver and stays offline.
- Tokenizers (cached, `local_files_only=True`): `Qwen/Qwen2.5-0.5B` (vocab 151643) and `distilgpt2` (vocab 50257).
- Token counts: Qwen 298 939 ids (min 6, max 150 328, **3.000 % above 65535**),
  distilgpt2 284 614 ids (min 6, max 50 252, 0 % above 65535).

## Method

For a block of k tokens `B = (X_1..X_k)`, each `X_i` a token id and `(E_i, M_i) = (high byte, low byte)`:

- joint = `H(B)`: one model over the whole block.
- split = `H(E-block) + H(M-block)`: two independent plane models.
- `H(E)+H(M|E) = H(B)` always, since `B <-> (E-block, M-block)` is a bijection.
  So `split - joint = I(E-block ; M-block)`: the gap is exactly the mutual information the split model throws away.

Entropies are plug-in estimates on overlapping k-grams, plus the Miller-Madow correction for the sampling bias.

## 1. Block entropy of the token stream (bits/token)

| k | Qwen2.5 H | Qwen2.5 H+MM | distilgpt2 H | distilgpt2 H+MM |
|---|---|---|---|---|
| 1 | 10.106207 | 10.151384 | 10.401695 | 10.449941 |
| 2 | 7.440614 | 7.586745 | 7.640837 | 7.801675 |
| 4 | 4.393131 | 4.543598 | 4.413570 | 4.571322 |

Distinct grams: Qwen 18 723 / 121 119 / 249 422 for k=1/2/4 (out of 298 939 blocks);
distilgpt2 19 037 / 126 921 / 248 968 (out of 284 614). Redundancy 1->4 for Qwen: 5.713 b/tok.

## 2. Split-plane vs joint (bits/token)

| tok | k | H(E) | H(M) | split | joint | gap = I(E;M) |
|---|---|---|---|---|---|---|
| Qwen2.5 | 1 | 5.260944 | 7.269375 | 12.530319 | 10.106207 | +2.424112 |
| Qwen2.5 | 2 | 5.031818 | 6.713887 | 11.745705 | 7.440614 | +4.305091 |
| Qwen2.5 | 4 | 4.042563 | 4.381327 | 8.423891 | 4.393131 | +4.030759 |
| distilgpt2 | 1 | 4.948111 | 7.315057 | 12.263168 | 10.401695 | +1.861474 |
| distilgpt2 | 2 | 4.812200 | 6.828583 | 11.640784 | 7.640837 | +3.999947 |
| distilgpt2 | 4 | 4.039455 | 4.397711 | 8.437166 | 4.413570 | +4.023596 |

## 3. xeno_foulek.exe reference (synthetic Gaussian), rebuilt from source

`xeno_foulek.exe` was absent from the working directory, so it was rebuilt with the documented command
(`gcc -O3 -march=native -ffp-contract=off -std=c99 xeno_foulek.c -lm`) into the temp dir and run:

```
[CTX-BF16 N(0,0.02^2)] SplitBound=65.78% (10.525 b/w) | JointCtxBound=65.23% (10.437 b/w, gain=-0.088 b/w)
```

Identical to the line registered in `docs/VERIFIED.md` section 2. On Gaussian BF16 weights the joint bound
beats the split bound by 0.088 b/w (the mantissa depends on the exponent).

## 4. Verdict

- **Real text: the split bound is LOOSE, by a lot.** Gap (split - joint) is +1.86 to +2.42 b/tok at k=1 and
  ~+4.0 b/tok at k=2 and k=4, on both tokenizers. On Gaussian BF16 the same kind of gap is only 0.088 b/w.
  The high byte and the low byte of a token id are strongly dependent, because ids are structured by vocabulary,
  not random.
- **The sign flips vs the Gaussian case.** Gaussian: joint is the tighter bound (gain < 0 for split). Text:
  split is far worse than joint (gain > 0 by ~4 b/tok).
- **What it means for the codec:** modelling the exponent and mantissa as independent planes is a bad
  assumption for token streams. A codec for text should model the joint 16-bit symbol (or the token as a whole),
  not `H(E) + H(M)`. Conversely the split-plane idea is best validated on float weights, its original target,
  where the gap is small.
- **Caveats:** (a) Qwen ids reach 150 328, so 3.000 % do not fit in 16 bits. The high/low-byte split on those
  is not a true field decomposition, though the gap result holds on distilgpt2 too (all ids < 65536).
  (b) k=4 has ~250k distinct grams over ~299k blocks: the plug-in H is biased low (MM correction ~+0.15 b/tok),
  so use the trend, not the exact k=4 value. (c) This is a zero-context order-k model, not a language model,
  so the absolute entropy is far above what an LM would predict. The comparison split vs joint is exact
  regardless (identity `split - joint = I(E;M)`).

## Reproduction

```
gcc -O3 -march=native -ffp-contract=off -std=c99 xeno_foulek.c -lm -o <tmp>\xeno_foulek.exe
<tmp>\xeno_foulek.exe
python <tmp>\foulektext\text_entropy.py
```
