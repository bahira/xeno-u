# Item #32 : codec + pruning combinés (octets lus après élagage vs taille codec)

Tout ce qui suit vient d'exécutions faites sur cette machine (Windows, i7-7660U, 2 cœurs).
Aucune mesure de temps n'est revendiquée : uniquement des octets, des ratios et la parité.

## Verdicts

| Affirmation | Verdict |
|---|---|
| Le BVH spectral-32D n'évalue que 61,688 % des lignes du lm_head Qwen (16 requêtes) | TRUE (dump instrumenté, exact) |
| Pour une seule requête, les octets lus après élagage sont bien inférieurs au dense | TRUE (moyenne 61,68 % des lignes) |
| Le codec réduit la lecture d'environ 1,33 octet/mot bf16, élagage ou pas | TRUE (1,3270–1,3286 B/mot mesuré) |
| La combinaison codec + élagage réduit la lecture sur 16 requêtes | FALSE en volume total (986 % du dense) ; TRUE seulement en réutilisation (union = 97,08 % du codec dense) |
| Le coût de décompression baisse autant que la lecture | FALSE : il baisse du même facteur que les mots lus (61,68 % pour 1 requête), mais il n'y a aucune économie au-delà |

## Méthode

### 1. Ce que signifie « octets lus après élagage »

Dans `xeno_spectral_lmhead.c`, la fonction `spectral_vh_argmax` (tier macro → page → bloc,
pré-screening de ligne sur 32 octets) n'appelle `row_logit` que pour les lignes qui passent
toutes les bornes supérieures. Chaque appel lit la ligne complète `w_u8[r * D_pad]`, soit
`D_pad = 896` octets en int8. Le compteur `ev` incrémente exactement à chaque appel de
`row_logit`, et le programme imprime `eval = ev / (nq * V)`.

Donc : **octets lus après élagage = lignes évaluées × octets par ligne**, avec
- 896 octets par ligne pour le chemin brut int8 du C,
- 1792 octets par ligne pour le tenseur bf16 d'origine (896 × 2),
- 3584 octets par ligne pour le dump f32 (896 × 4).

### 2. Le binaire sait-il exporter les survivants ?

Le binaire existant ne le fait pas. J'ai donc copié la source hors du dépôt
(`C:\Users\Yuri\AppData\Local\Temp\opencode\cp-combined\dump_survivors.c`) et ajouté un
masque d'évaluation par requête, rempli aux deux seuls endroits où `row_logit` est appelé,
puis exporté (masque binaire + lignes survivantes en f32, dans l'ordre du vocabulaire
d'origine via `orig_id`). Le dépôt n'est pas modifié.

**Ce n'est pas une réplique** : c'est le même code C, même compilateur (gcc 15.2.0,
`-O3 -march=native -ffp-contract=off -fopenmp`), seules les écritures de dump sont ajoutées.
Preuve : le programme instrumenté réimprime `eval=61.688%`, identique au log existant
`qpar2\qwen_qpar_1.log`.

### 3. Codec

Binding Python `xeno_py.xeno_py` : `compress_bf16` / `decompress_bf16`. Le dump f32 contient
exactement des valeurs bf16 (0 bit bas non nul sur 136 134 656 floats, vérifié), donc la
conversion en mots bf16 est exacte. Le codec est sans perte : la décompression redonne les
mots d'entrée (`roundtrip_exact=True` mesuré sur le tenseur dense et sur les survivants de la
requête 0).

## Chiffres (chaque nombre avec sa commande)

### Sur le tenseur complet (151 936 × 896)

- `python prep.py` → 136 134 656 floats lus, 0 bit bas non nul, 0 NaN/inf, 272 269 312 octets bf16.
- `python measure2.py` → dense codé : payload 180 770 371 + exceptions 66 472 = **180 836 843 octets**
  (1,3284 B/mot), décode exact.
- Brut f32 : 544 538 624 octets. Brut bf16 : 272 269 312 octets.

### Lignes survivantes (dump exact, 16 requêtes)

- `.\dump_survivors.exe --weights lm_head.f32 151936 896` puis `survivors.txt` :
  - par requête, de 19 795 à 145 727 lignes évaluées (masque : min 19 781, max 145 713 en excluant les doublons de comptage),
  - total 1 499 611 lignes sur 16 × 151 936 → **61,688 %**.
- `python measure2.py` :
  - survivants codés, requête par requête : min 23 548 549, max 173 253 490, moyenne 111 452 217,
  - **somme des 16 requêtes : 1 783 235 471 octets** (1,3270–1,3286 B/mot par requête),
  - **union des 16 masques** (lignes touchées par au moins une requête) : 147 496 lignes
    (97,08 % de V), codée en **175 576 014 octets**.

### La combinaison

| Chemin | Dense | Après élagage (16 q) | Ratio |
|---|---|---|---|
| Brut f32 | 544 538 624 | 5 373 820 928 | 9,8686 |
| Brut bf16 | 272 269 312 | 2 686 910 464 | 9,8686 |
| Codec | 180 836 843 | 1 783 235 471 | 9,8610 |
| Codec, union sans réutilisation | 180 836 843 | 175 576 014 | 0,9709 |

Par requête unique (moyenne), les octets lus après élagage valent 61,68 % du dense, en brut
comme en codec : le codec ne change pas la fraction, il multiplie les deux côtés par le même
facteur (~1,33 B/mot au lieu de 2 B/mot bf16 ou 4 B/mot f32).

## Ce qui est exact et ce qui ne l'est pas

- **Exact** : les lignes évaluées par requête, les tailles codées, la parité du codec.
  Tout vient du même code C instrumenté ou du binding Python officiel.
- **Choix d'interprétation** : « octets lus après élagage » pour la combinaison = somme des
  blocs codés de survivants, une requête à la fois, car chaque requête a son propre ensemble.
  Si les requêtes se succèdent sur la même matrice, l'union (97,08 %) est le plancher,
  et la réutilisation réelle dépend du cache, que je n'ai pas mesuré.
- **Non mesuré** : le débit de décompression sur ces données (aucune affirmation de temps).

## Limites

- L'élagage ne réduit la lecture que pour **une requête à la fois** : le ratio par requête
  est ~0,617. Sur 16 requêtes indépendantes, la somme des lectures est ~9,86× le dense
  parce que les ensembles de survivants diffèrent presque entièrement (97,08 % des lignes
  sont touchées au moins une fois). Le gain n'existe que si le batch réutilise les lignes lues.
- Les chiffres dépendent de la distribution des requêtes : ici 16 vecteurs synthétiques
  dérivés de lignes du poids (seed fixe dans le C), pas des activations réelles d'un modèle.
  Une requête proche d'un centroïde de cluster élague beaucoup (19 795 lignes), une autre
  presque rien (145 727).
- Le codec est sans perte mais la taille codée des survivants n'est pas additive de façon
  exacte : elle est mesurée par blocs indépendants ; un encodeur continu sur l'union donne
  175,58 MB, légèrement moins que la somme.
- La décompression doit traiter tous les mots lus : le coût de décodage baisse dans la même
  proportion que la lecture par requête (61,68 %), mais il n'y a aucune économie
  supplémentaire due à la combinaison.
- Rien n'a été téléchargé ; aucun fichier du dépôt n'a été modifié à part ce document ;
  les scripts et logs sont dans `C:\Users\Yuri\AppData\Local\Temp\opencode\cp-combined\`.
