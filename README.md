# xeno-u

Expériences XENO en C99 : pruning exact par bornes spectrales et BVH hiérarchique.

## Contenu

| Fichier | Description |
|---|---|
| `xeno_spectral_lmhead.c` | LM-head exact : SVD spectral rang-32 + BVH 3 niveaux (macro → page → bloc), bornes certifiées en un seul YMM (32 octets), comparé à un oracle dense INT8 AVX2 et à une baseline spatiale 896D. |
| `xeno_macro_dinkelbach_1m.c` | 1M × 64D : BVH macro 3 niveaux, FWHT-64 orthogonal (vérif Parseval), softmax exacte fenêtrée (sandwich Dinkelbach), baseline dense AVX2 honnête, Horizon-Jump L=16. |
| `xeno_verify.c` | Vérificateur autonome : codec BF16 sans perte Top7-3Bit (plan d'exposants 3 bits + exceptions CSR), borne de Shannon split-plane, audit algébrique Freivalds sur F(2^61-1). Auto-test intégré (parité bit-exacte, queue non multiple de 8, forgery 1 bit détectée). |

## Build

Requires AVX2+FMA (`-march=native`) and OpenMP. Without OpenMP the code still compiles (serial fallback), but GCC warns on `omp` pragmas under `-Wall`.

```
gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 xeno_spectral_lmhead.c -lm -o xeno_spectral_lmhead
gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 xeno_macro_dinkelbach_1m.c -lm -o xeno_macro_dinkelbach_1m
```

Tested with GCC 15.2.0 (MinGW-w64) and OpenMP 4 threads on an **Intel i7-7660U** (2 cores / 4 threads, 16 GB RAM). CI builds with gcc and clang on ubuntu-latest (`.github/workflows/ci.yml`).

Colab T4 notebooks: `notebooks/xeno_u_colab_t4.ipynb` (strict builds, ASAN/UBSAN, benchmarks, real weights, GPU baseline) and `notebooks/qwen4_xeno_colab_t4.ipynb` (XENO verifier lib + XPv4 CUDA `sm_75`, XENO audit on Qwen4 weights, quantized llama.cpp run, BF16 vs NF4 VRAM duel).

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

## Poids réels (Qwen2.5-0.5B)

Le tenseur d'embedding/lm_head réel (151936 × 896, BF16 converti en f32) :

```
./xeno_spectral_lmhead --weights lm_head.f32 151936 896
```

Résultat mesuré (i7-7660U) : exactitude conservée (`misses=0/16`) mais **aucun gain** : `eval=61.688%`, `0.91x` (58.25 ms/tok vs 53.00 ms dense). Sur des poids réels, les bornes ne prunent pas assez ; le gain des cas synthétiques ne se transfère pas tel quel.

## Limites connues

- Les gains dépendent fortement de la structure des données (clusters / décroissance spectrale) ; sur des poids réels, le pruning est inefficace (0.91x).
- Pas encore de test sous ASAN/UBSAN pour `xeno_macro_dinkelbach_1m.c` en local (MinGW n'a pas libasan/libubsan) ; fait en CI et dans le notebook Colab.
- Sur 152K clusterisé, le batch-16 dense bat le BVH spectral (6.31x vs 5.26x).
- Les timings varient avec la charge machine ; la parité (0 miss) est stable, pas les débits.
