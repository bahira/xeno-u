# Item #37 : cas de queue pour chaque forme de tenseur rencontrée

Machine : Windows, i7-7660U (2 cœurs), sans GPU. Script : `run.py` dans
`C:\Users\Yuri\AppData\Local\Temp\opencode\tail-shapes\` ; tout le tableau ci-dessous vient de
son run complet (18 formes, une seule exécution).

## Méthode

- Codec : binding Python `xeno_py` (`compress_bf16` / `decompress_bf16`). Il travaille par
  blocs de 16 384 poids et par groupes de 8 poids ; les cas de queue sont donc `N mod 8`
  (queue de groupe) et `N mod 16384` (dernier bloc partiel).
- Entrée : pour chaque N réellement rencontré dans la session, N mots bf16 issus d'une
  gaussienne (`standard_normal` f32 -> bf16, graine 37). Le but est la **parité** (le
  roundtrip doit redonner exactement les mêmes mots), pas le ratio sur ces données
  aléatoires.
- Parité = `np.array_equal(decompress_bf16(p, o, N), w)`.

## Résultats

| tenseur d'origine | N | N mod 8 | N mod 16384 | payload | exc | parité |
|---|---:|---:|---:|---:|---:|:--:|
| distilbert classifier.bias | 2 | 2 | 2 | 16 482 | 8 | exacte |
| Jeeves norm | 576 | 0 | 576 | 17 111 | 8 | exacte |
| glublm norm | 640 | 0 | 640 | 17 169 | 8 | exacte |
| RoBERTa LayerNorm | 768 | 0 | 768 | 17 286 | 8 | exacte |
| Qwen input_layernorm | 896 | 0 | 896 | 17 382 | 8 | exacte |
| Qwen q_proj.bias | 896 | 0 | 896 | 17 387 | 8 | exacte |
| Jeeves k_proj (192x576) | 110 592 | 0 | 12 288 | 152 317 | 56 | exacte |
| whisper conv1 (768x80x3) | 184 320 | 0 | 4 096 | 258 260 | 96 | exacte |
| Qwen k_proj (128x896) | 114 688 | 0 | 0 | 151 862 | 56 | exacte |
| RoBERTa query (768x768) | 589 824 | 0 | 0 | 781 226 | 288 | exacte |
| Qwen q_proj (896x896) | 802 816 | 0 | 0 | 1 063 493 | 392 | exacte |
| Jeeves gate_proj (1536x576) | 884 736 | 0 | 0 | 1 171 385 | 432 | exacte |
| RoBERTa intermediate (3072x768) | 2 359 296 | 0 | 0 | 3 124 587 | 1 152 | exacte |
| Qwen gate_proj (4864x896) | 4 358 144 | 0 | 0 | 5 771 551 | 2 128 | exacte |
| Jeeves lm_head (32000x576) | 18 432 000 | 0 | 0 | 24 410 577 | 9 000 | exacte |
| Qwen lm_head+embed (151936x896) | 136 134 656 | 0 | 0 | 180 288 977 | 66 472 | exacte |
| BitNet embed (128256x2560) | 328 335 360 | 0 | 0 | 434 823 768 | 160 320 | exacte |
| cas de queue de #20 | 331 773 | 5 | 4 093 | 466 902 | 168 | exacte |

**Verdict : 18 formes, 18 exactes, 0 échec.** Cela couvre les trois régimes : `N mod 8 != 0`
(2 et 331 773), `N multiple de 8 mais pas de 16 384` (normes, k_proj, conv1) et
`N multiple de 16 384` (9 formes, dont les deux plus gros tenseurs).

## Limites

- Un seul run, données aléatoires gaussiennes : la parité ne dépend pas des valeurs (elle a
  déjà été prouvée sur de vrais poids ailleurs), mais ce test ne dit rien sur le ratio réel.
- Les N sont ceux rencontrés dans cette session ; une forme jamais vue (par ex. N premier
  très grand) n'est pas couverte.
- Les ratios des petites formes (> 1000 %) sont dominés par le bourrage à 16 384, comme en
  #17 : ce ne sont pas des mesures de compression.
