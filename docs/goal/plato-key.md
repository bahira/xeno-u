# Plato's Key on real hidden states (xeno-2765 `benchmarks/plato_key_quant.py`)

Question: does the full orthogonal key `(R, s)` explain more of the quantization gap
than the scale alone? Teacher = Qwen2.5-0.5B-Instruct fp32; student = same model with
every Linear quantized per output row (2-bit = 4 levels, 4-bit = 16 levels); 16 texts,
fit on 8 / eval on 8; metric = held-out relative error `||B - pred|| / ||B||` per
hidden-state index (an error > 1 means the prediction is worse than predicting 0).

Two real shape bugs in the script were fixed (local clone only, nothing pushed):
`quant_levels` returned `[out, 1, n]` instead of `[out, n]`, and `torch.gather(levels, 1, idx)`
did not match the shapes (replaced by `take_along_dim` on an expanded view).

## Measured (summary, mean over layers 1..24)

```
| student | none    | scale   | key     | key vs none |
|---------|---------|---------|---------|-------------|
| 2-bit   | 1.12669 | 0.99730 | 1.00496 | +10.8%      |
| 4-bit   | 0.27872 | 0.25328 | 0.24559 | +11.9%      |
```

## Verdict

- The scale alone explains most of the gap: 1.127 -> 0.997 (2-bit), 0.279 -> 0.253 (4-bit).
- The rotation adds nothing at 2-bit: key 1.00496 is *worse* than scale-only 0.99730,
  and for 21 of the 25 hidden states the key prediction has error > 1 (worse than zero).
- At 4-bit the rotation helps marginally: 0.24559 vs 0.25328 (-3.0% relative).
- `orth(R) ~ 6e-14` confirms R is orthogonal as designed, so the poor result is not a
  fitting bug: the per-layer Procrustes rotation simply does not capture the gap.

VERDICT: the "full key beats scale-only" claim is FALSE at 2-bit and only marginally
TRUE at 4-bit. Scope: per-layer hidden-state error, not end-to-end logits or PPL.

Residual risk: the naive symmetric per-row grid is not a real IQ2_XXS, and the fit
uses 8 short texts only.
