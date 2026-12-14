# Rapport final de la session (item #49)

Machine : i7-7660U, 2 cœurs / 4 threads, 15.9 GB RAM, Windows, MinGW GCC 15.2, AVX2, pas de GPU.
Chaque chiffre vient d'un run de cette session ; les docs détaillés sont cités pour chaque ligne.
Verdicts : TRUE / FALSE / UNVERIFIABLE. Les temps sont bruités : seuls parité, ratios, erreurs et
compteurs sont déterministes.

## Tableau de cette session

| Item | Statut | Ce qui a été vérifié | Risque résiduel |
|---|---|---|---|
| #30 query-parallel sur 2ᵉ tête | DONE | 0/16 argmax mismatch sur 6 runs ; médiane 1.79x Qwen, 1.17x BitNet vs dense B=1, mais 0.27-0.39x vs batch-16 (`top50.md`, `qpar-more.md`) | timings bruités ; requêtes synthétiques |
| #31 qpar vs B16 BitNet | DONE (déjà mesuré) | médiane 0.39x BitNet / 0.27x Qwen vs B16, meilleur cas 0.53x (`qpar-more.md`) | - |
| #32 codec + pruning combinés | DONE | survivants exacts du C instrumenté (1 499 611 lignes = 61.688 %) ; 16 requêtes = 9.86x les octets denses ; plancher d'union 0.97x ; codec 1.3284 B/mot (`codec-pruning.md`) | 16 requêtes synthétiques, réutilisation réelle non mesurée |
| #35 Kulisch sur attention réelle | DONE | 100 % des produits f32 naïfs et BLAS faux (max 8.3e-06 o_proj, 2.0e-03 q·k) ; référence exacte 0 désaccord vs Fraction ; q·k validés vs probabilités (≤ 9.5e-06) (`kulisch-attn.md`) | 3 couches sur 24, un texte, pas de v·p/MLP/lm_head |
| #36 Freivalds sur chaque couche | DONE | 24 couches x 64 essais : honnête 1536/1536, falsifié 0/1536 (`top50.md`) | q_proj seulement |
| #38 déterminisme codec | DONE | payload et exceptions identiques sur deux runs, roundtrip exact (`top50.md`) | - |
| #39 tied vs untied | DONE | Qwen tied (aucun tenseur lm_head), Jeeves untied (`lm_head.weight` explicite) (`top50.md`) | - |
| #42 audit du plus gros tenseur | DONE | 136 134 656 poids : 66.41 % du bf16, roundtrip exact (`top50.md`) | - |
| #48 Freivalds par modèle | DONE | BitNet 8/8, Jeeves 32/32, Qwen 32/32 honnêtes ; 0 falsifié accepté (`freivalds-models.md`) | une tranche par modèle, un seul type de faute |
| #26 GGUF Qwen3.8-2B | DONE (Vulkan) / CPU bloqué | pp512 17.26 t/s, tg128 2.59 t/s sur iGPU Vulkan ; `-dev CPU` rejeté, `-ngl 0` exit 1 (`gguf-qwen38.md`) | une exécution, backend iGPU seulement |
| #15 variance par couche | DONE | q_proj : min 66.91 % (L1), max 68.22 % (L16), écart 1.32 pt, σ 0.40 (`codec-stats.md`) | un seul tenseur par couche |
| #16 histogramme d'exceptions | DONE | 0.019-0.077 % des poids ; 3 octets par exception (`XenoV7Exc` packed) (`codec-stats.md`) | recalcul indépendant sur 4 tenseurs |
| #17 glublm-36m | DONE | ONNX uint8 : 100-104 % en octets bruts, 65.7-66.1 % déquantifié bf16 ; norm de 640 poids = 1325 % (`codec-stats.md`) | poids natifs bf16 absents |
| #11-#14 codec-extra | DONE | whisper 66.29-73.76 %, NLI 66.35-67.27 %, distilbert 65.50-66.60 %, Qwen2 vs 2.5 : 66.39 vs 66.41 % ; parité exacte partout (`codec-extra.md`) | entrée convertie en BF16 |
| #50 liste « needs GPU » | DONE | `blocked.md`, section dédiée | - |
| Plato's Key sur états réels | DONE (négatif) | échelle seule 1.127->0.997 (2-bit) ; rotation pire en 2-bit, -3 % en 4-bit (`plato-key.md`) | 8 textes courts, grille naïve, pas un vrai IQ2_XXS |
| Balayage de rang sous-espace local | DONE | R=32->128 : 51.2 % -> 22.9 % de survivants (÷2.2) ; localité < 1.5 pt (`local-subspace.md`) | tirage de bruit double dans le script |

## Session du 14-15 décembre 2026 (T4 GPU, runner, contexte long)

Machine : la même (i7-7660U, pas de GPU) ; les chiffres T4 viennent de runs Colab de
l'utilisateur, relus depuis les notebooks exécutés.

| Item | Statut | Ce qui a été vérifié | Risque résiduel |
|---|---|---|---|
| Correctif du crash de taille de bloc | DONE | `nblk` en ceil + helpers `xeno_blk_src/dst` (`bahira/xeno` `a0fa23a`) ; 11 formes x 2 chemins x 2 tailles de bloc, 0 échec (`block-exc-budget.md`) | BLK >= 65536 hors plage par construction |
| Runner minimal Qwen2.5-0.5B | DONE | 4 prompts, 90 tokens : élagué == oracle INT8 90/90, == float32 84/90, éval 96.8-98.7 % (`runner.md`) | 4 prompts, glouton seulement |
| `lm_head.f32` vs checkpoint | DONE (écart) | max|d| 1.9e-2, pas un arrondi bf16 ; la vraie tête : eval 64.663 %, 0/16 mismatch (`runner.md`) | - |
| Contexte long | DONE (négatif) | part du lm_head 49 % (L=128) -> 7.4 % (16k) ; sur requêtes réelles le spectral est à 0.79x du dense INT8 (27.3 vs 21.5 ms), 98.04 % de lignes évaluées, argmax 16/16 (`long-context.md`) | un modèle 0.5B, un texte |
| T4 : décodage GPU | DONE | 76-139 GB/s exacts (CPU 1-3 GB/s) : 70.6x et 41.4x (`t4-gpu-results.md`) | un run T4 |
| T4 : XENO vs cuBLAS | DONE (négatif) | GEMV fusionné 0.54x/0.66x de cuBLAS, 0.56x/0.48x du kernel brut BF16, malgré -25/-27 % de DRAM ; décodage seul 0.65x d'une copie bf16 (`t4-gpu-results.md`) | un vecteur, une taille |
| T4 : audit Qwen4 réel | DONE | shard 12 : Shannon 66.02-66.26 %, exact 5/5, CPU 2.2-3.5 GB/s, GPU 72.6-73.2 GB/s (`t4-qwen4-audit.md`, `t4-gpu-results.md`) | 1 shard sur 33 |
| T4 : bucketing int64 | DONE | 1T vs 8T bit-exact (FP32 naïf dérive de 0.122) (`t4-gpu-results.md`) | - |
| T4 : VRAM Qwen2.5-3B | DONE | fp16 16.25 tok/s / 6.30 GB vs NF4 10.81 tok/s / 2.24 GB (`t4-gpu-results.md`) | pas de génération XENO mesurée |
| XPv4 sur vrai cache KV | DONE (mitigé) | cos 0.999974, erreur relative 0.73 %, argmax 8/14 têtes (`kv-real.md`) | une couche, T multiple de 256 requis |
| XL : portage du décode Top7 | DONE (négatif) | bit-exact vs AVX2 mais 0.84x sa vitesse (10.145 vs 8.491 ms) (`xl-port.md`) | un kernel |
| Stats appariées qpar | DONE | 4/4 et 3/3 runs plus rapides, p exact 0.125 / 0.25, IC 95 % [1.21, 2.80] et [1.14, 1.52] (`paired-stats.md`) | 4 et 3 runs : pas significatif |
| CLI `tools/xeno_cli.py` | DONE | lmhead dense == spectral (75110, 98.24 % de lignes) ; codec 75.12 %, bit-exact (`README.md`) | DLL OpenMP sous Windows = dépendance libgomp |
| Notebooks T4 | PRÊTS | élagage, écosystème (sidecar GGUF + omega-inference), GPU vs cuBLAS, tok/s, memory-bound (`notebooks/`) | non exécutés ici (pas de GPU) |

## Ce qui reste

- **Le levier GPU mesuré** : le surcoût hors-cœur du GEMV fusionné XENO (~0.39 ms sur 67 MB),
  seule piste pour dépasser cuBLAS - non optimisée faute de GPU ici.
- À lancer par l'utilisateur : `xnt-gpu/notebooks/T4_verify.ipynb` (décodeur `.xnt` CUDA jamais
  vérifié sur GPU), le notebook tok/s, et la génération Qwen4 (cellule llama.cpp interrompue).
- Décision Qwen4 IQ2 (a/b/c) en attente ; resynchronisation du dataset HF impossible sans token
  dans cette session.
- Bloqués sur ce nœud : noyau CUDA sm_75 (maintenant exécutable sur T4), blocs AI Studio sans
  source, GGUF sur CPU seul (`blocked.md`).
- Ancien item : le clone `xeno-2765` est désormais aligné sur `bahira/xeno` (`64c2c57`), rien
  de local non poussé ne reste dedans.
