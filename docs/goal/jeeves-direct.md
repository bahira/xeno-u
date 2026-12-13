# Jeeves-Small-95M: direct codec run (cross-architecture)

Model: Anurich/Jeeves-Small-95M, 223 tensors, D=576, GQA (k/v 192x576), vocab 32000.
Raw f32 dumps passed to `xeno_verify --weights` (GCC 15.2.0, i7-7660U).

```
early_layers_0_attention_q_proj_weight.f32  N=331776   Parity=TRUE | Top7-3Bit=78.23% | Shannon-Bound=66.60% | exc=10480 (3.16%)
early_layers_0_ffn_down_proj_weight.f32     N=884736   Parity=TRUE | Top7-3Bit=77.13% | Shannon-Bound=66.04% | exc=24723 (2.79%)
lm_head_weight.f32                          N=18432000 Parity=TRUE | Top7-3Bit=75.94% | Shannon-Bound=66.04% | exc=441599 (2.40%)
[VERDICT] PASS on all three
```

Verdict: TRUE (bit-exact parity) on a real model with a different dimension (576) and a
different architecture family than Qwen (896). Ratios 75.9-78.2% are in the same band as
the Qwen lm_head (76.74%) and the Shannon bound (~66%) is 10-12 points lower on both:
the codec gap to a perfect coder is a property of the weights, not of one model.
Size ratios are data-dependent; parity is not.
