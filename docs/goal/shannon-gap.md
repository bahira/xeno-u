# #33 - Classement de l'écart à Shannon entre modèles

Mesuré le 2026-12-13 sur cette machine (i7-7660U, 2 cœurs, sans GPU). Chaque chiffre vient
d'un run fait ici ; scripts, dumps f32, logs et `results.json` sont dans
`C:\Users\Yuri\AppData\Local\Temp\opencode\shannon-gap\`.

## Méthode

- **Modèles** (cache HF local, rien téléchargé) : Qwen2.5-0.5B-Instruct (BF16),
  Jeeves-Small-95M (F32), nli-MiniLM2-L6-H768 (F32), distilbert SST-2 (F32).
- **Tenseurs** : un embedding / tête de sortie et une projection 2-D par modèle
  (voir la colonne « tenseur » du tableau).
- **Découpe** : les embeddings sont coupés au **préfixe aplati de 16 Mi éléments**
  (16 777 216), identique pour les 4 modèles. Les projections 2-D sont petites
  (0,8 à 2,4 M éléments) et sont prises **entières**.
- **Même donnée pour les deux mesures** : les poids sont ramenés en mots BF16 (les
  sources F32 sont arrondies RNE exactement comme `f32_to_bf16_rne` de `xeno_verify.c`),
  puis
  - ratio codec : `xp.compress_bf16` (binding Python, codec v7 « best » par bloc),
    `100 * (len(payload) + len(offsets)) / (2 * N)` ;
  - borne de Shannon : binaire C `xeno_verify.exe --weights <dump f32>` sur le même
    tenseur ré-exprimé en f32 exact, qui affiche `Shannon-Bound` (H(exposant) + 8 bits) / 16.
- **Contrôle** : roundtrip Python bit-exact vérifié pour chaque tenseur (`roundtrip: true`),
  et `Parity=TRUE` dans chaque sortie C.
- **Écart** = ratio codec mesuré (%) - borne de Shannon (%).

## Tableau par tenseur

| modèle | tenseur | découpe | N | codec v7 % | Shannon % | écart pt |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | `model.embed_tokens.weight` [151936,896] BF16 | préfixe 0:16777216 | 16 777 216 | 66.36 | 66.02 | **0.34** |
| Qwen2.5-0.5B-Instruct | `layers.0.self_attn.q_proj` [896,896] BF16 | entier | 802 816 | 67.78 | 67.87 | **-0.09** |
| Jeeves-Small-95M | `lm_head.weight` [32000,576] F32 | préfixe 0:16777216 | 16 777 216 | 66.39 | 66.04 | **0.35** |
| Jeeves-Small-95M | `early_layers.0.ffn.gate_proj` [1536,576] F32 | entier | 884 736 | 66.22 | 65.89 | **0.33** |
| nli-MiniLM2-L6-H768 | `roberta.embeddings.word_embeddings` [50265,768] F32 | préfixe 0:16777216 | 16 777 216 | 66.31 | 65.98 | **0.33** |
| nli-MiniLM2-L6-H768 | `roberta.encoder.layer.0.intermediate.dense` [3072,768] F32 | entier | 2 359 296 | 67.19 | 66.86 | **0.33** |
| distilbert-SST2 | `distilbert.embeddings.word_embeddings` [30522,768] F32 | préfixe 0:16777216 | 16 777 216 | 65.60 | 65.45 | **0.15** |
| distilbert-SST2 | `distilbert.transformer.layer.0.ffn.lin1` [3072,768] F32 | entier | 2 359 296 | 66.44 | 66.11 | **0.33** |

Référence complémentaire, même run : le codec Top7-3Bit du binaire C, sur les mêmes mots,
donne 76.75 / 84.72 / 75.92 / 76.32 / 76.33 / 78.85 / 76.04 / 76.01 %, soit des écarts à
Shannon de 10.73 / 16.85 / 9.88 / 10.43 / 10.35 / 11.99 / 10.59 / 9.90 pt.

## Classement

Moyenne des deux tenseurs par modèle, écart le plus grand en premier :

| rang | modèle | écart moyen (codec v7) | écart moyen (Top7-3Bit C) |
|---|---|---|---|
| 1 | Jeeves-Small-95M | 0.34 | 10.16 |
| 2 | nli-MiniLM2-L6-H768 | 0.33 | 11.17 |
| 3 | distilbert-SST2 | 0.24 | 10.25 |
| 4 | Qwen2.5-0.5B-Instruct | 0.13 | 13.79 |

Le classement v7 est plat : 0.13 à 0.34 pt séparent les modèles, soit l'ordre de grandeur de
l'arrondi à 2 décimales et du surcoût d'en-tête par bloc. Avec le codec Top7-3Bit du C,
l'ordre s'inverse et les écarts sont 30 à 40 fois plus grands.

## Ce qui pilote l'écart

Les exceptions : chaque exception coûte 6 octets au Top7-3Bit et n'en économise que 0.375,
d'où `ratio ~ (1.375 + 6*exc)/2` (voir `docs/VERIFIED.md` §1c) alors que la borne de Shannon
n'a pas de terme d'exception ; le codec v7, qui choisit par bloc un mode entropique, encode
ces exceptions à leur coût entropique réel et se retrouve à 0.1-0.35 pt de la borne.

## Limites

- Un seul tenseur par type et par modèle : pas de dispersion par couche (le q_proj de la
  couche 0 de Qwen2.5 est mesuré, pas les autres).
- Les embeddings sont comparés sur le préfixe de 16 Mi éléments seulement, pas sur tout le
  tenseur ; les projections 2-D ont des tailles différentes (0,8 à 2,4 M).
- Les sources F32 passent par un arrondi BF16 avant codage : la mesure porte sur les poids
  arrondis BF16, pas sur les F32 d'origine (même limite que `docs/VERIFIED.md` §1c).
- La borne de Shannon du C est exacte pour son modèle de source (histogramme d'exposants +
  8 bits de signe/mantisse bruts), mais ce n'est pas la borne entropique du codec v7 ; un
  écart négatif (Qwen q_proj, -0.09 pt) est possible par ce changement de modèle + arrondi.
- Contrôle de reproductibilité sur l'embedding Qwen2.5 complet (N=136134656, même N que
  `docs/VERIFIED.md`) : Top7 = 76.88 %, Shannon = 66.11 %, contre 76.74 % / 66.12 % dans la
  doc ; l'écart vient vraisemblablement du snapshot (Instruct ici) et non d'une erreur de
  mesure, mais ce n'est pas prouvé.
- Le codec v7 du binding est le codec « best » par bloc ; son coût d'en-tête et ses offsets
  sont inclus dans le ratio.
