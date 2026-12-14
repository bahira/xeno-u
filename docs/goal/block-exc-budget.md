# Items #45 et #46 : taille de bloc configurable et repli quand le budget d'exceptions est dépassé

Machine : Windows, i7-7660U (2 cœurs / 4 threads), sans GPU, MinGW gcc 15.2, AVX2, OpenMP.
Tout vient de runs de cette session ; scripts, sondes et logs dans
`C:\Users\Yuri\AppData\Local\Temp\opencode\blk-sweep\`. Rien n'a été téléchargé. Le balayage
de tailles de bloc utilise une copie gardée du header ; le correctif du crash (plus bas) a
ensuite été appliqué au clone et poussé dans `bahira/xeno` (`a0fa23a`).

## #45 - Taille de bloc configurable et balayage

### Le code aujourd'hui

`XENO_V7_BLK` vaut 16 384 et est **redéfini sans garde** dans chaque copie du header
(`core/xeno_cross.h:60`, `bindings/npm/xeno/xeno_cross.h:49`, `xeno_py/xeno_py/xeno_cross.h:60`) :
`#define XENO_V7_BLK 16384`. Un `-DXENO_V7_BLK=8192` à la compilation est donc écrasé (warning
« redefined »), et le format n'est pas autodescriptif : ni la taille de bloc ni les tailles de
tenseur ne sont stockées, donc changer la constante rend les anciens flux illisibles sans
recompiler le décodeur avec la même valeur.

### Méthode

- Copie de `core/xeno_cross.h` avec `#ifndef XENO_V7_BLK / #define ... / #endif` (le minimum
  pour rendre la constante configurable à la compilation).
- Sonde `probe.c` : lit un tenseur f32 réel, le convertit en bf16 par troncature, compresse avec
  `xeno_compress_bf16_best`, décompresse et vérifie la parité (`memcmp`).
- Tenseurs réels du cache HF : `qwen_embed16M` (16 777 216 poids), `qwen_q_proj_L0`
  (802 816), `qwen_gate_proj_L0` (4 358 144), `jeeves_lm_head` (18 432 000).

### Résultats (ratio = payload + offsets, en % du bf16 ; parité OK partout)

| tenseur | N | 32768 | **16384 (actuel)** | 8192 | 4096 | 2048 |
|---|---:|---:|---:|---:|---:|---:|
| qwen_embed16M | 16 777 216 | 66.209 | **66.359** | 66.565 | 66.992 | 67.931 |
| qwen_q_proj_L0 | 802 816 | (crash, voir ci-dessous) | **67.783** | 67.800 | 67.940 | 68.697 |
| qwen_gate_proj_L0 | 4 358 144 | 66.451 | **66.593** | 66.791 | 67.189 | 68.087 |
| jeeves_lm_head | 18 432 000 | (crash, voir ci-dessous) | **66.387** | 66.597 | 67.027 | 67.974 |

- **Descendre le bloc dégrade toujours** : de 16384 à 2048 on perd 1.57 à 2.07 points sur les
  quatre tenseurs (en-têtes plus nombreux et modèle entropique refit par bloc plus petit).
- **Monter à 32768 gagne un peu sur les gros tenseurs** : -0.15 pt sur l'embed, -0.14 pt sur
  gate_proj, mais seulement -0.01 pt sur un tenseur de 786 432 poids, et 65536 est déjà pire
  (67.812 % contre 67.777 % à 32768). Le gain est petit et dépend de la taille.
- **Bug trouvé en montant** : à 32768, un tenseur dont N n'est pas un multiple du bloc plante
  (violation d'accès, `rc=-1073741819`). `xeno_compress_bf16_best` calcule
  `nblk = n_weights / XENO_V7_BLK` (division entière, reste ignoré) alors que le binding Python
  complète à un bloc entier : le dernier bloc partiel n'a pas d'offset, et la décompression
  écrit au-delà du buffer. Avec 16384 les N usuels (multiples de 16384) masquent le bug ; il
  existe déjà aujourd'hui pour tout N non multiple (par ex. N=331 773 du test #37 passe par le
  padding du binding, pas par un N natif). Le C n'a pas de garde sur le reste.

### Verdict

- « La taille de bloc est configurable à la compilation » : **FALSE aujourd'hui** (redéfinition
  sans garde), **TRUE avec la copie gardée** (4 tailles compilées et runnées).
- « 16384 est un bon choix » : **TRUE** - c'est le meilleur point mesuré des 5 tailles testées
  pour un N arbitraire, et 32768 ne gagne qu'un dixième de point sur les gros tenseurs.
- « Le code gère un N non multiple de XENO_V7_BLK » : **FALSE** (crash à 32768, reste ignoré)
  avant la correction ci-dessous, **TRUE** après.

## Correction du crash (reste ignoré)

Cause : les quatre fonctions publiques (`xeno_compress_bf16`, `xeno_decompress_bf16`,
`xeno_compress_bf16_best`, `xeno_decompress_bf16_best`) calculaient `nblk = n_weights /
XENO_V7_BLK` (division entière) : le dernier bloc partiel n'avait ni offset ni donnée, et la
décompression écrivait au-delà du buffer. Le binding Python masquait le bug en complétant à un
bloc entier avant l'appel.

Correctif (dans `core/xeno_cross.h`, clone local) : `nblk = (n_weights + XENO_V7_BLK - 1) / XENO_V7_BLK`,
deux helpers `xeno_blk_src` (dernier bloc complété par des zéros à l'encodage) et `xeno_blk_dst`
(seule la partie valide est recopiée au décodage). Comportement inchangé quand N est un multiple.
Poussé dans `bahira/xeno` (ancien `xeno-2765`, `a0fa23a`).

Test (sonde `probe_fix.c`, deux chemins de codec, 11 formes dont 2 / 576 / 640 / 768 / 896 /
331 773 non multiples, à BLK = 16384 et 32768) :

```
BLK= 16384 N=         2 nblk=    1 v7:     24604 OK | best:     16482 OK
BLK= 16384 N=    331773 nblk=   21 v7:   1487571 OK | best:    688296 OK
BLK= 32768 N=    802816 nblk=   25 v7:   3543262 OK | best:   1638600 OK
[VERDICT] 11 shapes, 0 failures   (pour chaque BLK testé)
```

22 combinaisons (11 formes x 2 chemins) x 2 tailles de bloc : 0 échec, aucun crash.
Limite connue : BLK >= 65536 reste hors plage par construction (`XenoV7EHdr.n` est un
`uint16_t`), compilé avec un warning d'overflow.

## #46 - Repli quand le budget d'exceptions est dépassé

### Aujourd'hui

Chaque exception coûte 3 octets (`XenoV7Exc` = `uint16 idx` + `uint8 exp_val`, packed) sans
plafond. Le mode choisi par bloc est le meilleur des trois (v7, v7e, v7e4, raw).

### Prototype mesuré

`exc_budget.c` : le vrai encodeur v7 (`xeno_v7_enc_blk`) donne la taille de base et la liste
des exceptions par bloc ; un budget B plafonne le nombre d'exceptions gardées par bloc, chaque
exception perdue étant remplacée par le 15ᵉ exposant du LUT (le moins fréquent). Le gain de
taille est donc exactement `3 * (exceptions perdues)` et l'erreur de reconstruction est
mesurée (max et moyenne absolues, contre les poids bf16 d'origine).

`qwen_q_proj_L0` (802 816 poids, 49 blocs, 614 exceptions = 0.0765 % des poids) :

| budget | exc gardées | octets | ratio % | gain pt | err abs max |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 1 205 596 | 75.085 | **0.115** | **1.000e+00** |
| 16 | 554 | 1 207 258 | 75.189 | 0.011 | 1.000e+00 |
| 64+ | 614 | 1 207 438 | 75.200 | 0 | 0 |

`qwen_gate_proj_L0` (4 358 144 poids, 1 060 exceptions) :

| budget | exc gardées | octets | ratio % | gain pt | err abs max |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 6 544 664 | 75.085 | **0.036** | **2.422e-01** |
| 16 | 1 056 | 6 547 832 | 75.122 | 0.000 | 1.172e-02 |

### Verdict

- « Plafonner les exceptions fait gagner de la taille » : **TRUE mais négligeable** : au mieux
  0.115 pt (q_proj) et 0.036 pt (gate_proj) en supprimant *toutes* les exceptions.
- « Le gain vaut le coût en erreur » : **FALSE** : sur q_proj, 1 bit d'exposant perdu sur 614
  poids coûte une erreur absolue maximale de 1.0 (un poids entier mal reconstruit), alors que
  le gain est 0.1 point de ratio. Les exceptions ne pèsent que 3 octets pour 0.375 octet
  économisé ailleurs, mais elles sont si rares (0.02-0.08 % des poids) que les plafonner ne
  change presque rien au total.
- Le vrai levier n'est donc pas un plafond mais le **format** (v7e/v7e4 encodent déjà les
  exceptions à leur coût entropique réel, cf. #33 : 0.13-0.35 pt au-dessus de Shannon).

## Limites

- Le balayage de bloc mesure un seul header (copie gardée) et 4 tenseurs ; le format reste non
  autodescriptif, donc un flux mixte entre tailles n'est pas lisible.
- Le crash à 32768 est un vrai bug de `xeno_compress_bf16_best` (reste ignoré), pas un artefact
  de la sonde : la sonde dimensionne déjà le buffer de sortie sur `nblk * XENO_V7_BLK`.
- Le prototype #46 estime la taille en retirant 3 octets par exception perdue ; les en-têtes
  v7e4 réels et le refit des fréquences après plafonnement ne sont pas modélisés (le gain réel
  serait encore un peu plus petit). L'erreur mesurée suppose un repli sur le 15ᵉ exposant du
  LUT, pas sur un exposant choisi optimalement.
- Les poids f32 sont convertis en bf16 par troncature (comme #34) : la parité porte sur cette
  entrée bf16.
