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

## Ce qui reste

- TOP 50 encore ouverts : #33, #34, #37, #43, #45, #46 (et #49 qui est ce fichier, #35/#36 faits).
  #45/#46 exigent une modification du codec ; #43 un bench GEMV ; #33/#34/#37 des balayages.
- Bloqués sur ce nœud : noyau CUDA sm_75, blocs AI Studio sans source, GGUF sur CPU seul,
  modèles dont les poids ne sont pas sur disque (`blocked.md`).
- Corrections locales non poussées dans le clone `xeno-2765` (`plato_key_quant.py` : deux bugs de
  formes). Rien n'a été poussé dans ce dépôt distant.
