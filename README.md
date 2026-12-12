# xeno-u

Expériences XENO en C99 : pruning exact par bornes spectrales et BVH hiérarchique.

## Contenu

| Fichier | Description |
|---|---|
| `xeno_spectral_lmhead.c` | LM-head exact : SVD spectral rang-32 + BVH 3 niveaux (macro → page → bloc), bornes certifiées en un seul YMM (32 octets), comparé à un oracle dense INT8 AVX2 et à une baseline spatiale 896D. |
| `xeno_macro_dinkelbach_1m.c` | 1M × 64D : BVH macro 3 niveaux, FWHT-64 orthogonal (vérif Parseval), softmax exacte fenêtrée (sandwich Dinkelbach), baseline dense AVX2 honnête, Horizon-Jump L=16. |

## Build

```
gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 xeno_spectral_lmhead.c -lm -o xeno_spectral_lmhead
gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 xeno_macro_dinkelbach_1m.c -lm -o xeno_macro_dinkelbach_1m
```

Testé avec GCC 15.2.0 (MinGW-w64) et OpenMP 4 threads.

## Résultats mesurés (vérifiés localement)

`xeno_spectral_lmhead` — `OVERALL_PARITY: PASS (0 MISSES)` :

- Index spectral : 1.20 MiB vs 28 MiB dense (V=32K), 5.56 MiB vs 129.83 MiB dense (V=152K).
- Spectral-Decay-152K : 46.18x (0.688 ms/tok), 0.026 % des lignes évaluées.
- Spectral-Decay-32K : 18.29x, 0.093 % évalués.
- Clustered-152K : 5.26x, 5.33 % évalués.
- Contrôle négatif Flat-Isotropic-32K : 0.48x (plus lent que le dense à 73.7 % évalués) — attendu : sans structure spectrale, pas de gain.

`xeno_macro_dinkelbach_1m` :

- Build 1M×64D : 2033 ms (64 macros, 1264 pages, 66204 chunks).
- FWHT-64 : |erreur d'isométrie| = 2.4e-10.
- Parité vs dense : 4.637 % des chunks ouverts, |d_logZ| = 1.8e-07, max|dV| = 6.2e-07.
- Dense AVX2 4T : 10.31 tok/s ; Macro-BVH 1T : 4.6x, 4T : 10.4x ; avec Horizon-Jump L=16 : 1709.9 tok/s (165.9x).

## Limites connues

- Les gains dépendent fortement de la structure des données (clusters / décroissance spectrale) ; mesuré sur des données synthétiques, pas encore sur des poids réels.
- Pas encore de test sous ASAN/UBSAN pour `xeno_macro_dinkelbach_1m.c`.
- Sur 152K clusterisé, le batch-16 dense bat le BVH spectral (6.31x vs 5.26x).
