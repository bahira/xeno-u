# Décodage longue contexte : où le pruning spectral du `lm_head` rapporte vraiment

Modèle : Qwen2.5-0.5B-Instruct (151 936 × 896 tête de sortie, 24 couches, 14 têtes Q / 2 têtes KV,
head_dim 64, D = 896), float32, CPU, 2 threads torch.
Machine : i7-7660U (2 cœurs physiques / 4 threads), 16 Go, pas de GPU. Machine partagée avec
d'autres agents pendant les mesures (voir « Limites »).

Question mesurée : pendant le décodage, le coût par token vaut
`attention sur le cache KV (croît avec L) + lm_head (constant en L) + MLP (constant)`.
La part du `lm_head` doit donc décroître quand le contexte L grandit : à partir de quelle
longueur le pruning exact du `lm_head` ne peut-il plus rendre > 5 % de bout en bout ?

## Méthode

- Le modèle réel est chargé hors-ligne depuis le cache HF local. Un pré-remplissage réel de
  128 tokens fournit un cache KV vrai ; le cache est ensuite répété le long de l'axe séquence
  jusqu'à la longueur L voulue (les formes sont exactes ; le coût d'attention ne dépend pas des
  valeurs). On décode ensuite 1 token à la position L.
- Attention : somme du temps des 24 modules `self_attn` (projections q/k/v/o **et** attention sur
  le cache), mesurée par des hooks `register_forward_pre_hook` / `register_forward_hook`.
- `lm_head` dense : appel direct `model.lm_head(h)` sur l'état caché produit à ce L.
- `lm_head` pruné synthétique : médiane des 3 runs du binaire C (`qpar2\qwen_qpar_*.log`) :
  9,875 ms [8,188 ; 9,938], contre 16,312 ms pour le dense INT8 C (1,65×, meilleur run 2,80×) ;
  ces runs évaluent 61,688 % des lignes sur requêtes **synthétiques**.
- `lm_head` pruné réel : la DLL `runner\xeno_lmhead.dll` (`xeno_build` / `xeno_dense` /
  `xeno_spectral`, voir `docs\xeno_runner.py`) est appelée sur 16 états cachés réels du modèle ;
  on mesure dense INT8 C, spectral C et dense float32 torch dans le même processus.
- Noyau SDPA seul, formes exactes de décodage (q : 1×14×1×64, k/v : 1×2×L×64, GQA), mesuré à part.
- Chaque opération est échantillonnée en blocs de K appels (K = 4/2/1 selon L) pour dépasser la
  granularité de 15,6 ms de l'horloge Windows, avec 4 à 10 répétitions. On rapporte la **médiane
  du temps CPU du processus** [min ; max] : le temps mural est contaminé par les autres processus,
  le temps CPU ne compte que notre travail (2 threads : sur machine au repos, le temps mural d'une
  partie multi-threadée vaut au moins CPU/2).
- Part du `lm_head` : `part = lm / (attention + lm)` (définition demandée), et
  `part_pas = lm / pas_complet` mesurée aussi (le pas complet inclut le MLP, que la première
  formule ignore). Gain de bout en bout : `gain = part × (1 − 1/s)` pour une accélération s du
  `lm_head` ; le seuil de 5 % donne `part* = 0,05 / (1 − 1/s)`.
- Scripts et sorties brutes : `C:\Users\Yuri\AppData\Local\Temp\opencode\longctx\`
  (`longctx_bench3.py` → `results3.json` / `run3.log` ; `longctx_bench3_16k.py` →
  `results3_16k.json` / `run3_16k.log` ; `pruned_real.py` → `pruned_real.json` /
  `pruned_real.log`). Aucun fichier du dépôt modifié à part ce document.

## Résultats

Temps CPU médians en ms [min ; max], B = 1, un token décodé à la position L.

| L | attention (24 couches) | `lm_head` dense f32 | `lm_head` pruné synth. | `lm_head` pruné réel | part `lm/(attn+lm)` | part `lm/pas` |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 66,4 [50,8 ; 85,9] | 64,5 [50,8 ; 91,8] | 9,9 | 27,3 | 49,3 % | 17,0 % |
| 512 | 78,1 [50,8 ; 121,1] | 62,5 [54,7 ; 78,1] | 9,9 | 27,3 | 44,4 % | 19,8 % |
| 2 048 | 156,3 [101,6 ; 210,9] | 62,5 [54,7 ; 66,4] | 9,9 | 27,3 | 28,6 % | 17,4 % |
| 8 192 | 343,8 [296,9 ; 468,8] | 66,4 [46,9 ; 78,1] | 9,9 | 27,3 | 16,2 % | 11,2 % |
| 16 384 | 976,6 [796,9 ; 1 359,4] | 78,1 [72,3 ; 89,8] | 9,9 | 27,3 | 7,4 % | 6,0 % |

Le pas complet médian vaut 378,9 / 316,4 / 359,4 / 593,8 / 1 296,9 ms pour L = 128 … 16 384.
Le `lm_head` pruné réel est la médiane de 16 requêtes réelles : 27,3 ms [15,6 ; 35,2] (spectral C)
contre 21,5 ms [17,6 ; 25,4] (dense INT8 C) et 67,4 ms [41,0 ; 87,9] (dense f32 torch).
Le pré-scan y évalue 98,04 % des lignes [97,30 ; 98,55] et l'argmax est identique 16/16 fois.

Gain de bout en bout estimé (sur le pas complet), en % :

| s (source) | 128 | 512 | 2 048 | 8 192 | 16 384 | L* (5 %) |
|---|---:|---:|---:|---:|---:|---:|
| 2,80 (meilleur run C synthétique) | 10,9 | 12,7 | 11,2 | 7,2 | 3,9 | ≈ 13 600 |
| 2,46 (réel vs f32 torch) | 10,1 | 11,7 | 10,3 | 6,6 | 3,6 | ≈ 12 600 |
| 1,65 (médian synthétique) | 6,7 | 7,8 | 6,8 | 4,4 | 2,4 | ≈ 6 700 |
| 0,79 (réel vs dense INT8 C) | −4,6 | −5,4 | −4,7 | −3,0 | −1,6 | jamais |

Avec la définition demandée `lm/(attn+lm)`, les croisements sont plus tardifs : ≈ 15 000 (s = 2,80),
≈ 15 400 (s = 2,46), ≈ 11 500 (s = 1,65), jamais (s = 0,79).

## Croisement

Le `lm_head` fait ~65 ms et ne dépend pas de L ; l'attention seule croît de 66 ms (L = 128) à
977 ms (L = 16 384), soit ≈ 0,055 ms/token de contexte supplémentaire. Le gain du pruning
décroît avec L : il reste élevé en contexte court ou moyen (~10-13 %) et s'effondre en contexte
long (< 4 % à 16 k même avec la meilleure accélération synthétique).

- Avec l'accélération **réelle** mesurée sur requêtes réelles (0,79× vs dense INT8 C ; 16/16
  argmax identiques), le pruning ne rend rien, à aucune longueur : il est plus lent que le dense
  qu'il remplace, et le point de croisement à 5 % n'existe pas.
- Avec l'accélération **optimiste** venue des runs synthétiques (1,65× médian, 2,80× au mieux),
  le gain de bout en bout passe sous 5 % entre ≈ 6 700 et ≈ 15 000 tokens selon la définition de
  la part et la vitesse retenue. Au-delà, l'attention domine trop pour que le `lm_head` compte
  encore : à L = 16 384 il ne représente plus que 6 à 7 % du pas.
- En dessous de ces longueurs, le pruning reste intéressant en théorie, mais surtout parce que
  la tête de sortie est énorme face au corps d'un modèle de 0,5 B - pas à cause du contexte long.
- Pour situer : le noyau SDPA seul ne coûte que 0,19 / 0,47 / 1,84 / 18,2 / 30,3 ms (mural) pour
  L = 128 … 16 384 ; l'essentiel du coût d'attention vient des projections et de la gestion du
  cache, pas du produit QKᵀ.

## Lots : B = 1 vs B = 8 (L = 2 048)

| B | attention | `lm_head` dense | par requête : attention | par requête : `lm_head` |
|---:|---:|---:|---:|---:|
| 1 | 156,3 | 62,5 | 156,3 | 62,5 |
| 8 | 875,0 [703,1 ; 1 015,6] | 234,4 [187,5 ; 263,7] | 109,4 | 29,3 |

Le GEMM dense s'amortit mieux en lot : le `lm_head` par requête tombe de 62,5 à 29,3 ms (×0,47)
et l'attention de 156,3 à 109,4 ms (×0,70). La part du `lm_head` passe de 28,6 % à 21,1 %
(`lm/(attn+lm)`) : le pruning a donc encore moins à offrir en décodage par lots.

## Limites

- 2 cœurs physiques, 2 threads torch, float32 : ces chiffres décrivent ce CPU, pas un GPU ni un
  serveur ; les parts relatives sont plus transférables que les millisecondes.
- Machine partagée avec d'autres agents : les temps **muraux** sont gonflés d'un facteur variable
  (jusqu'à ~4×) ; on rapporte donc le temps CPU du processus, avec médiane et [min ; max], 4 à 10
  répétitions selon L et blocs de K appels. Sur une machine au repos, un temps CPU de X ms avec
  2 threads correspond à un temps mural ≥ X/2. L'horloge CPU de Windows a une granularité de
  15,6 ms, d'où les blocs ; malgré cela les petites quantités restent à ±quelques ms.
- À L = 16 384 les intervalles se recouvrent (attention 977 [797 ; 1 359] vs pas complet 1 297) :
  la part de l'attention dans le pas y est ~75 % à ±10 points près. Deux runs indépendants de
  10 répétitions donnent 929,7 et 976,6 ms pour l'attention.
- Le `lm_head` dense est constant en L, mais sa médiane varie de 58,6 à 78,1 ms d'un run à
  l'autre : c'est du bruit d'ordonnancement, pas un effet de L.
- Le cache KV est réel pour 128 tokens puis répété : les formes (et donc le coût) sont exactes,
  mais les valeurs ne sont pas celles d'un vrai contexte de 16 k tokens.
- Le 9,875 ms synthétique vient du binaire C sur une machine au repos (61,7 % des lignes
  évaluées sur requêtes synthétiques) ; le 27,3 ms réel vient de la DLL C appelée depuis Python
  sur cette machine chargée (98 % des lignes). Ce ne sont pas les mêmes conditions : comparer
  les **ratios** (1,65× synthétique vs 0,79× réel contre le même dense INT8), pas les ms absolues.
- La comparaison torch f32 (2 threads) contre C (1 thread) en temps CPU favorise le C ; le
  rapport dense/spectral en mural (1,01×) est cohérent avec le rapport CPU (0,79×) : pas de gain.
- On suppose que le reste du pas (MLP, normes, embedding) est inchangé : le gain ne porte que
  sur le `lm_head`. Modèle de 0,5 B oblige, la tête de sortie pèse disproportionnellement lourd ;
  sur un modèle plus grand sa part serait plus faible et les croisements plus précoces.
