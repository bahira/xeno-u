# Statistiques du codec XENO : items #15, #16, #17

Machine : Windows, PowerShell, i7-7660U (2 cœurs), sans GPU.
Codec : binding Python `xeno_py` (paquet `xeno-2765`), `xp.compress_bf16(w_uint16)` -> `(payload, offsets)`.
Tous les chiffres viennent d'un run effectué pour ce document ; les scripts et leurs logs sont dans
`C:\Users\Yuri\AppData\Local\Temp\opencode\codec-stats\`.
Définition du ratio utilisée partout : `ratio % = 100 * len(payload) / (2 * nombre_de_poids)` (le bf16
d'entrée pèse 2 octets par poids). Aucun accès réseau, aucun téléchargement, aucune commande git.

---

## #15 - Variance du ratio par couche, Qwen2.5-0.5B-Instruct

Tensor représentatif : `model.layers.L.self_attn.q_proj.weight` (896x896 = 802 816 poids), pour les
24 couches, plus l'embed (`model.embed_tokens.weight`, 151 936x896). Chaque tensor a été décompressé
et comparé bit à bit : roundtrip exact pour les 25 tensors.

Commande :

```
python C:\Users\Yuri\AppData\Local\Temp\opencode\codec-stats\item15_qwen.py
python C:\Users\Yuri\AppData\Local\Temp\opencode\codec-stats\item16_final.py   (ligne "embed")
```

| couche | ratio % | couche | ratio % |
|-------:|--------:|-------:|--------:|
| 0  | 67.76 | 12 | 66.94 |
| 1  | 66.91 | 13 | 67.46 |
| 2  | 67.05 | 14 | 67.18 |
| 3  | 67.46 | 15 | 67.05 |
| 4  | 66.93 | 16 | 68.22 |
| 5  | 66.97 | 17 | 67.19 |
| 6  | 67.12 | 18 | 67.06 |
| 7  | 66.97 | 19 | 67.05 |
| 8  | 66.93 | 20 | 67.74 |
| 9  | 67.64 | 21 | 68.10 |
| 10 | 66.94 | 22 | 67.62 |
| 11 | 67.95 | 23 | 67.60 |

Embed (`model.embed_tokens.weight`, 136 134 656 poids) : **66.39 %**.

Résumé (calculé sur les 24 couches) : min **66.91 %** (couche 1), max **68.22 %** (couche 16),
moyenne **67.33 %**, écart max-min **1.32 point**, écart-type **0.40 point**.

Lecture : les couches qui compressent le mieux sont 1, 4 et 8 (66.91-66.93 %), les pires 16, 21 et 11
(68.22 / 68.10 / 67.95 %). La dispersion est faible (1.3 point d'amplitude) : aucune couche n'est
atypique, le codec se comporte de façon homogène sur tout le réseau. L'embed est un peu meilleur que
la moyenne des couches (66.39 %). Le temps de compression d'un q_proj (802 816 poids) est de
0.04-0.17 s sur cette machine.

---

## #16 - Histogramme des exceptions par type de tensor, Qwen2.5-0.5B-Instruct

Méthode : le nombre d'exceptions n'est pas deviné à partir de `len(o)`. Chaque bloc du payload est
parsé directement : `n_exc` et `exc_off` sont des champs explicites des en-têtes C
(`XenoV7Hdr`, `XenoV7EHdr`, `XenoV7E4Hdr`, voir `xeno_cross.h`), donc
`octets_exceptions = taille_bloc - exc_off`. Le compte a en plus été recalculé indépendamment depuis
les poids bruts (une exception = code d'exposant `(w>>7)&0xFF` absent des 15 entrées utiles de `lut16`),
et les deux méthodes concordent exactement sur L0.q_proj (614), L0.gate_proj (1060),
L0.down_proj (1209) et final_norm (0).

Commandes :

```
python C:\Users\Yuri\AppData\Local\Temp\opencode\codec-stats\item16_final.py
python C:\Users\Yuri\AppData\Local\Temp\opencode\codec-stats\item16_xcheck.py
```

| type | poids | ratio % | exceptions | exc / poids | octets exc | octets exc / poids |
|------|------:|---:|---:|---:|---:|---:|
| embed                  | 136 134 656 | 66.39 | 27 924 | 0.000205 | 83 772 | 0.000615 |
| q_proj                 |     802 816 | 67.76 |    614 | 0.000765 |  1 842 | 0.002294 |
| k_proj                 |     114 688 | 68.04 |     61 | 0.000532 |    183 | 0.001596 |
| v_proj                 |     114 688 | 66.77 |     52 | 0.000453 |    156 | 0.001360 |
| o_proj                 |     802 816 | 67.30 |    321 | 0.000400 |    963 | 0.001200 |
| gate_proj              |   4 358 144 | 66.57 |  1 060 | 0.000243 |  3 180 | 0.000730 |
| up_proj                |   4 358 144 | 66.36 |    834 | 0.000191 |  2 502 | 0.000574 |
| down_proj              |   4 358 144 | 66.54 |  1 209 | 0.000277 |  3 627 | 0.000832 |
| input_layernorm        |         896 | 964.79 |     0 | 0 |      0 | 0 |
| post_attention_layernorm |       896 | 956.08 |     0 | 0 |      0 | 0 |
| final_norm             |         896 | 956.98 |     0 | 0 |      0 | 0 |
| q_proj.bias            |         896 | 977.18 |      7 | 0.000427 |     21 | 0.001282 |

Observations :
- La fraction d'exceptions est infime partout : au plus 0.077 % des poids (q_proj), 0.02 % pour
  l'embed, 0.02-0.03 % pour les projections MLP.
- Le coût mesuré est de **3.000 octet par exception** (`XenoV7Exc` est `packed` :
  `uint16 idx` + `uint8 exp_val` = 3 octets), et non 6 comme supposé dans la consigne. Les deux
  comptages (champ d'en-tête et recalcul depuis les poids) donnent le même nombre, donc le comptage
  exact ne nécessite pas le vérificateur C.
- Les couches de normalisation n'ont aucune exception ; leur "compression" est en fait une
  dilatation (ratio ~ 960-980 %) car 896 poids sont complétés à un bloc de 16 384 (voir #17).
- Tous les blocs de ces tensors Qwen ont choisi le mode 3 (v7e4, 4 flux range-coder) : aucun bloc v7
  ni raw.

---

## #17 - glublm-36m : surcoût fixe à petite taille

Modèle : `DenSec02/glublm-36m`, présent dans le cache HF sous forme **ONNX**
(`model.onnx`, 143 initialiseurs, 39 332 564 paramètres : matrices matmul quantifiées en uint8 avec
scale/zero_point par tensor, norms en float32, 8 couches, d_model 640). Aucun safetensors bf16 n'existe
pour ce modèle, donc deux façons de l'alimenter en bf16 ont été mesurées :

- **A) octets bruts** : les uint8 sont relus comme des mots uint16 (niveau octet, sans déquantifier) ;
  les float32 des norms sont convertis en bf16.
- **B) déquantifié en bf16** : `(q - zero_point) * scale` en float32 puis arrondi bf16 (ce que le
  codec est censé compresser).

Commande :

```
python C:\Users\Yuri\AppData\Local\Temp\opencode\codec-stats\item17_glub.py
```

| tensor | mots uint16 | blocs | payload (o) | ratio % |
|---|---:|---:|---:|---:|
| A) embedding uint8 brut (5 120x640)      | 1 638 400 | 100 | 3 277 600 | **100.02** |
| A) ffn MatMul_1989 uint8 brut (640x1920) |   614 400 |  38 | 1 245 488 | **101.36** |
| A) attn MatMul_2012 uint8 brut (640x640) |   204 800 |  13 |   426 088 | **104.03** |
| B) embedding déquantifié bf16           | 3 276 800 | 200 | 4 328 790 | **66.05** |
| B) ffn MatMul_1989 déquantifié bf16      | 1 228 800 |  75 | 1 615 728 | **65.74** |
| norm `blocks.0.norm1.weight` (640 f32)   |       640 |   1 |    16 964 | **1325.31** |
| norm `final_norm.weight` (640 f32)       |       640 |   1 |    16 970 | **1325.78** |
| un bloc complet de l'embedding brut      |    16 384 |   1 |    32 776 | 100.02 |

Tous les roundtrips sont exacts (les deux premiers essais du cas B échouaient à cause d'un bug du
script de test : tensor 2-D non aplati ; corrigé, le codec est exact).

Surcoût fixe : un bloc de 16 384 poids en mode 3 coûte au minimum `8` (en-tête de bloc)
`+ 60` (`XenoV7E4Hdr`) `+ 16 384` (octets signe/mantisse) = **16 452 octets**, soit **50.21 %**
des 32 768 octets bruts d'un bloc avant même le flux range-coder et les exceptions. Pour la norm de
640 poids, le payload de 16 964 octets se décompose en 16 452 octets fixes + 512 octets de flux
range-coder (0 exception) : le ratio réel est de 1325 %, soit 13 fois plus gros que les 1 280 octets
d'entrée, parce que 640 poids sont complétés à 16 384.

Conclusion : le surcoût fixe (par bloc, plus 8 octets d'offset par bloc dans `len(o)`) est négligeable
sur un gros tensor (0.02 % sur l'embedding brut : 800 octets pour 100 blocs) mais dominant sur un
petit tensor (la norm passe de 51.8 % du bloc complété à 1325 % du tensor réel). Sur des poids
quantifiés uint8, le codec ne gagne rien (mode raw, ~100 %) : son gain (66 %) n'apparaît qu'une fois
les poids convertis en bf16.

---

## Limites

- Un seul tensor représentatif par couche pour #15 (q_proj) : la variance d'une autre projection
  pourrait différer ; l'embed a été mesuré séparément.
- Le modèle glublm-36m n'existe dans le cache qu'en ONNX uint8 quantifié ; le cas B mesure le codec
  sur des poids *déquantifiés puis réarrondis* en bf16, ce qui n'est pas l'usage réel du modèle
  (l'original bf16 n'est pas disponible localement). Le cas A (octets bruts) est honnête mais ne
  correspond pas à un tensor bf16 non plus.
- Les temps de compression (0.04-0.17 s) sont des mesures à un seul run sur 2 cœurs, non répétées :
  ils donnent un ordre de grandeur, pas une statistique.
- Le count d'exceptions provient des champs d'en-tête du payload, recalculé indépendamment depuis
  `lut16` sur quelques tensors seulement (4) ; les autres reposent sur le champ `n_exc` seul.
- Les ratios des tensors de petite taille dépendent du bourrage à 16 384 poids (multiples de blocs) :
  ils ne sont pas comparables directement aux ratios des gros tensors.
- Les couches Qwen ont toutes selectionné le mode 3 ; les mesures ne disent rien sur la répartition
  entre modes v7 / v7e / raw sur d'autres données.
