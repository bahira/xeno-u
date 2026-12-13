# TOP 50 round (GOAL mode, next steps)

Every number below comes from a run on this node (i7-7660U, 2 cores / 4 threads, no GPU).
Raw logs/scripts: `%TEMP%\opencode\{qpar2,codec-determinism,tied-untied,algebra}`.
Verdicts: TRUE / FALSE / UNVERIFIABLE.

## #30 Query-parallel on a second model's output projection - DONE

`sl_qpar.exe` on the real lm_head weights, 16 queries, same binary for both models
(`qpar2/*.log`, 3 runs each; timings are noisy, argmax mismatches are deterministic).

| model | head | qpar vs dense B=1 | argmax mismatches |
|---|---|---|---|
| Qwen2.5-0.5B | 151936 x 896 | 1.65x / 1.79x / 2.80x (median 1.79x) | 0/16 every run |
| BitNet-1.58-2B | 128256 x 2560 | 1.17x / 1.52x / 1.14x (median 1.17x) | 0/16 every run |

VERDICT TRUE: query-parallel pruning is exact (0/16 argmax mismatches in 6 runs) and beats
dense at B=1 on both heads. Caveat: it still loses to the dense batch-16 GEMM (0.31-0.77x).

## #38 Codec determinism - DONE

16,777,216 Qwen bf16 weights compressed twice with the XENO codec:
payload 22,258,154 B identical both times, exception stream 8192 B identical both times,
roundtrip exact (memcmp == 0). VERDICT TRUE: the codec is deterministic.

## #39 Tied vs untied output projection - DONE

- Qwen2.5-0.5B-Instruct: `tie_word_embeddings = True`, and no `lm_head` tensor exists in the
  checkpoint - the 544 MB embed tensor is both input embedding and output projection.
- Jeeves-Small-95M: `tie_word_embeddings = False`, an explicit `lm_head.weight` (32000, 576)
  is stored, and `modeling_jeeves.py` keeps `tok_emb` and `lm_head` separate
  (`_tied_weights_keys = []  # Both weights saved separately`).

VERDICT TRUE. Consequence for the codec: on Qwen one compressed stream covers two roles;
on Jeeves the output projection must be compressed (and pruned) as its own tensor.

## #42 Largest tensor full audit - DONE

The whole Qwen2.5 embed_tokens/lm_head tensor (136,134,656 weights, 259.7 MiB bf16 - the
file is 544,538,624 B of f32): payload 180,757,976 B + 66,472 B exceptions =
66.41% of bf16, roundtrip exact. Enc 28.6 MB/s, dec 57.7 MB/s (noisy). VERDICT TRUE.

## #50 Needs-GPU / bigger-machine list - DONE

Written to `docs/goal/blocked.md` ("Needs a GPU / a bigger machine" table).

## #36 Freivalds on every layer of one model - DONE

`freivalds_layers.py` (same field embedding and kernel as the verified layer-0 run):
q_proj of all 24 layers of Qwen2.5-0.5B, 64 trials per layer (1,536 trials total).
Every layer: honest 64/64 accepted, forged 0/64 accepted (one element of Wx changed,
+1 mod p). 520 s on 2 cores. VERDICT TRUE: the identity holds on every layer and every
forgery is caught. Scope: q_proj only (not the other projections); 64 trials per layer,
not 1000. Theoretical false-accept bound per trial is 1/p = 4.34e-19.
