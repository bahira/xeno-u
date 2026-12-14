# Runner `lm_head` spectral — mesure

## Ce que fait le runner

`docs/xeno_runner.py` charge **Qwen/Qwen2.5-0.5B-Instruct** depuis le cache
Hugging Face local, en mode hors ligne (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
`local_files_only=True`). Il fait une génération **gloutonne** de 30 tokens sur
l'invite `The capital of France is`, puis, **à chaque étape de décodage** :

1. récupère l'état caché de la dernière couche (`hidden_states[-1]`) et vérifie
   qu'il est bien l'entrée de `lm_head` (`max|lm_head(h) - logits| < 1e-3`, sinon
   le runner s'arrête) ;
2. calcule l'argmax **dense** à partir des logits du modèle (`out.logits`) ;
3. calcule l'argmax **élagué** par l'algorithme spectral exact 32D à 3 niveaux
   (macro → page → bloc, puis pré-filtre 32 octets par ligne) ;
4. compare les deux et note l'étape en échec si les argmax diffèrent.

Le chemin élagué **n'est jamais remplacé par le dense** : en cas de désaccord
l'étape est enregistrée comme échec et le script sort en code non nul.

L'algorithme n'a **pas été porté** : le fichier de référence
`xeno_spectral_lmhead.c` est **inclus tel quel** (seul son `main` est renommé)
dans une DLL minimale (`xeno_lmhead_wrap.c`, compilée en `xeno_lmhead.dll`) qui
expose `xeno_build` / `xeno_dense` / `xeno_spectral` sur un vecteur de requête
arbitraire. Le source de référence n'a pas été modifié. La DLL, le wrapper et le
journal vivent sous `C:\Users\Yuri\AppData\Local\Temp\opencode\runner\`.

## Commande exacte

```
cd C:\Users\Yuri\Documents\xeno-u
python docs\xeno_runner.py
```

(La DLL a été produite une fois avec :
`gcc -O3 -march=native -ffp-contract=off -shared -o xeno_lmhead.dll xeno_lmhead_wrap.c -I C:\Users\Yuri\Documents\xeno-u -lm`,
sans OpenMP pour rester déterministe et sans dépendance `libgomp`.)

## Texte généré

> `' Paris. It is the largest city in Europe and the third largest city in the world. It is located in the south of France, on the banks'`

C'est la sortie gloutonne réelle du modèle (0.5B, CPU, float32). Elle est
factuellement fausse (Paris n'est pas la plus grande ville d'Europe) mais c'est
bien ce que le modèle produit.

## Accord d'argmax, étape par étape

Vocabulaire `V = 151936`. `dense` = argmax des logits float32 du modèle ;
`pruned` = argmax élagué ; `c_dense` = argmax dense INT8 interne au C (oracle exact
de l'élagage) ; `marge` = écart logit entre le top-1 et le top-2 du modèle.

```
étape  dense   pruned  c_dense  accord  lignes_éval  éval%   marge
   0   12095   12095    12095   OUI         148732  97.89   0.8977
   1      13      13       13   OUI         149674  98.51   0.7814
   2    1084    1084     1084   OUI         149823  98.61   0.2618
   3     374     374      374   OUI         149519  98.41   1.6035
   4     279     279      279   OUI         148851  97.97   0.5259
   5    7772    7772     7772   OUI         148924  98.02   0.6212
   6    3283    3283     3283   OUI         148585  97.79   1.8396
   7     304     304      304   OUI         148642  97.83   2.0647
   8    4505     279      279   NON         148610  97.81   0.1643
   9     323     323      323   OUI         149565  98.44   0.7008
  10     279     279      279   OUI         148840  97.96   1.6885
  11    4843    2086     2086   NON         148404  97.68   0.0435
  12    7772    7772     7772   OUI         148305  97.61   1.0560
  13    3283     304      304   NON         148541  97.77   0.0207
  14     304     304      304   OUI         149280  98.25   4.6092
  15     279     279      279   OUI         148200  97.54   8.2119
  16    1879    1879     1879   OUI         147673  97.19   5.8793
  17      13      13       13   OUI         149487  98.39   1.5439
  18    1084    1084     1084   OUI         148944  98.03   0.9169
  19     374     374      374   OUI         148622  97.82   1.6033
  20    7407    7407     7407   OUI         148751  97.90   0.7313
  21     304     304      304   OUI         148100  97.48   0.2163
  22     279     279      279   OUI         147636  97.17   3.0488
  23    9806    9806     9806   OUI         148066  97.45   0.5045
  24     315     315      315   OUI         148325  97.62   1.9556
  25    9625    9625     9625   OUI         148152  97.51   0.6573
  26      11      11       11   OUI         148565  97.78   0.3568
  27     389     389      389   OUI         148383  97.66   0.5346
  28     279     279      279   OUI         147963  97.39   3.3707
  29   13959   18494    18494   NON         148004  97.41   0.2518
```

Synthèse :

- **Exactitude de l'élagage (`pruned == c_dense`) : 30/30** → l'algorithme
  spectral renvoie exactement l'argmax de son oracle dense INT8, à chaque étape.
- **Bout-en-bout (`pruned == dense` du modèle float32) : 26/30**. Les 4 étapes en
  désaccord sont **8, 11, 13 et 29** :
  - étape 8 : modèle `4505`, élagué `279`, C dense `279` (marge 0.1643) ;
  - étape 11 : modèle `4843`, élagué `2086`, C dense `2086` (marge 0.0435) ;
  - étape 13 : modèle `3283`, élagué `304`, C dense `304` (marge 0.0207) ;
  - étape 29 : modèle `13959`, élagué `18494`, C dense `18494` (marge 0.2518).

  Dans les quatre cas, le dense INT8 du C choisit **le même** jeton que l'élagage :
  ce n'est pas un raté de l'élagage mais une bascule d'argmax due à la
  quantification INT8 du C, sur des quasi-égalités (marges 0.02 à 0.25, alors que
  les étapes stables ont souvent une marge > 1).

## Lignes évaluées

Sur les 30 étapes, `éval% = lignes_éval / V` : **moyenne 97.83 %**, min 97.17 %,
max 98.61 %. Autrement dit, pour de vraies requêtes (états cachés du modèle),
l'élagage spectral n'élimine presque rien : les bornes sont très lâches.

## Généralisation (3 autres invites, 20 tokens chacune)

| invite | élagué == C dense | élagué == modèle f32 | éval% moyen |
|---|---|---|---|
| `The capital of France is` (30 tokens) | 30/30 | 26/30 | 97.83 |
| `Once upon a time` | 20/20 | 18/20 | 98.10 |
| `def fibonacci(n):` | 20/20 | 20/20 | 97.97 |
| `The Eiffel Tower is located in` | 20/20 | 20/20 | 97.58 |

Total : **90/90** contre l'oracle INT8 du C, 84/90 contre les logits float32 du
modèle, et éval% entre 96.76 et 98.69 % sur 90 requêtes réelles - la borne de
~2 % de lignes éliminées est stable, ce n'est pas un artefact du premier prompt.

## Limites

- **Quatre prompts, quatre-vingt-dix tokens, en glouton uniquement.** Aucun
  échantillonnage, aucun batch, aucune autre invite : ces chiffres ne
  généralisent pas à toutes les requêtes.
- **Deux notions de « dense ».** La preuve d'exactitude porte sur l'oracle dense
  INT8 du C (30/30) ; l'accord avec les logits float32 du modèle n'est que de
  26/30 à cause de la quantification INT8 (poids par ligne et requête). Le runner
  rapporte les deux, sans jamais substituer l'un à l'autre silencieusement.
- **Les poids fournis ne correspondent pas au modèle.** `lm_head.f32` diffère de
  `model.lm_head` du checkpoint en cache de `max|d| = 1.9e-2` (moyenne 1.35e-3),
  et ce n'est pas un simple arrondi bf16/fp16 (l'embedding du safetensors est en
  bf16). Il provient donc probablement d'une autre révision/checkpoint. Pour que
  dense et élagué voient la **même** matrice, l'index C a été construit avec les
  poids du modèle chargé, et le runner l'avertit explicitement. Le fichier
  `lm_head.f32` a été lu et comparé, mais n'a pas servi à l'index.
  Vérification indépendante : `sl_qpar.exe --weights lm_head_model.f32 151936 896`
  (tête réelle extraite du safetensors) donne eval=64.663 %, 0/16 argmax
  mismatches, union floor 8.45 % - contre eval=61.688 %, 0/16 et 8.82 % sur
  `lm_head.f32`. L'exactitude tient sur la vraie tête ; le ratio de vitesse
  (1.21x contre 1.65x) n'est pas comparable, la machine était chargée.
- **Requêtes réelles, pas synthétiques.** Le banc intégré du C utilise des
  requêtes synthétiques dérivées d'une ligne de poids ×6 (`éval = 61.688 %` sur
  16 requêtes, d'après `qwen_qpar_1.log`). Ici, avec de vraies sorties du modèle,
  on évalue ≈ 97.8 % des lignes : l'élagage est bien moins efficace sur des
  requêtes réelles que sur les requêtes synthétiques.
- **Les temps ne sont pas un benchmark.** Médiane 200.9 ms, [57.2 ; 1454.5] ms
  par requête en série, mais une exécution précédente donnait une médiane de
  80 ms : la machine (2 cœurs, i7-7660U) est bruitée. À ne pas citer comme
  performance.
- Le modèle tourne en **CPU, float32** (torch 2.9.1+cpu), sans GPU ; les logits
  de référence sont donc ceux du CPU.
