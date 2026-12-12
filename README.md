# xeno-u

Expériences XENO en C99 : pruning exact par bornes spectrales et BVH hiérarchique.

## Contenu

| Fichier | Description |
|---|---|
| `xeno_spectral_lmhead.c` | LM-head exact : SVD spectral rang-32 + BVH 3 niveaux (macro → page → bloc), bornes certifiées en un seul YMM (32 octets), comparé à un oracle dense INT8 AVX2 et à une baseline spatiale 896D. |
| `xeno_macro_dinkelbach_1m.c` | 1M × 64D : BVH macro 3 niveaux, FWHT-64 orthogonal (vérif Parseval), softmax exacte fenêtrée (sandwich Dinkelbach), baseline dense AVX2 honnête, Horizon-Jump L=16. |
| `xeno_verify.c` | Vérificateur autonome : codec BF16 sans perte Top7-3Bit (plan d'exposants 3 bits + exceptions CSR), borne de Shannon split-plane, audit algébrique Freivalds sur F(2^61-1). Auto-test intégré (parité bit-exacte, queue non multiple de 8, forgery 1 bit détectée). |
| `xeno_foulek.c` | Suite de compression FOULEK v10 sur 4M éléments (8 MiB BF16) : audit contextuel H(E,M), ondelette φ16 + delta-zigzag + zéro-skip (sans perte), ternaire Base-243 (5 trits/octet, blocs zéro 64), rotation Hadamard FWHT-64 avant quantification 2 bits. |
| `xeno_omega.c` | Moteur XENO-OMEGA : filtrage certifié Parseval-16D (1 × `vpmaddwd`), Shared-BVH Batch-16, FFN ReLU exact, Horizon-Jump L=64 sur données non triées. Parité contre la baseline dense AVX2 (sortie 0 seulement si `attn_err < 1e-4` et `ffn_err < 1e-4`). Tailles surchargeables (`-DN_KV=...`, `-DN_FFN=...`). |

Registre des preuves vérifiées (sorties exactes, commandes, limites) : [`docs/VERIFIED.md`](docs/VERIFIED.md).

`xeno_omega_complete.c` : build consolidé mono-fichier (FOULEK v10 + algèbre exacte + moteur OMEGA), avec modes `--quick` (CI/ASAN) et FULL.

## Build

Requires AVX2+FMA (`-march=native`) and OpenMP. Without OpenMP the code still compiles (serial fallback), but GCC warns on `omp` pragmas under `-Wall`.

```
gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 xeno_spectral_lmhead.c -lm -o xeno_spectral_lmhead
gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 xeno_macro_dinkelbach_1m.c -lm -o xeno_macro_dinkelbach_1m
gcc -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -std=c99 xeno_foulek.c -lm -o xeno_foulek
gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror xeno_omega.c -lm -o xeno_omega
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

`xeno_foulek` (4M éléments, reproduit ici sur i7-7660U) :

- CTX-BF16 : borne split 65.78 % (10.525 b/w) contre borne jointe H(E,M) 65.23 % (10.437 b/w) → le biais mantisse-dans-l'exposant est réel, la borne split est surestimée de 0.088 b/w.
- FOULEK-WAVE : 8.00 MiB → 2.14 MiB (26.80 %, 3.73×), `memcmp == 0`.
- FOULEK-243 : 8.00 MiB → 0.27 MiB (3.32 % = 0.531 b/w, 30.1× vs BF16), 49152/65536 blocs zéro, `memcmp == 0`.
- FOULEK-FWHT64-Q2 : MSE outliers 2.9753e-03 → 1.6974e-04 (17.53×), Cos = 0.92162.

`xeno_omega` (1M Attn × 524K FFN, non triés) :

- Parité Batch-16 vs dense : Att_open 525/66826 (0.786 %), `logZ`-classe err 8.345e-07 ; FFN_open 543/34185 (1.588 %), err 5.424e-06 ; Neff = 160.5. Identiques au log AI Studio.
- Débits : machine-dépendants. Ici (2 cœurs / 4 threads) : dense 1.37 tok/s, Shared-B16 1T 1833 q/s (1342×), 8T 3107 q/s (2275×), Horizon-Jump L=64 198870 tok/s (145623×). Le log AI Studio (8 vCPU) annonce 9513 q/s et 608866 tok/s : même code, matériel différent.

## Poids réels (Qwen2.5-0.5B)

Le tenseur d'embedding/lm_head réel (151936 × 896, BF16 converti en f32) :

```
./xeno_spectral_lmhead --weights lm_head.f32 151936 896
```

Résultat mesuré (i7-7660U) : exactitude conservée (`misses=0/16`) mais **aucun gain** : `eval=61.688%`, `0.91x` (58.25 ms/tok vs 53.00 ms dense). Sur des poids réels, les bornes ne prunent pas assez ; le gain des cas synthétiques ne se transfère pas tel quel.

## Limites connues

- Les gains dépendent fortement de la structure des données (clusters / décroissance spectrale) ; sur des poids réels, le pruning est inefficace (0.91x).
- Pas encore de test sous ASAN/UBSAN pour `xeno_macro_dinkelbach_1m.c` en local (MinGW n'a pas libasan/libubsan) ; fait en CI et dans le notebook Colab.
- `xeno_foulek.c` / `xeno_omega.c` : ASAN/UBSAN aussi en CI seulement (même limitation MinGW). Le `rc = 0` du log AI Studio n'est pas re-vérifié ici.
- Les débits Horizon-Jump comptent `L` jetons par saut quand `Neff` passe le seuil : c'est un débit « horizon compté », pas des jetons acceptés validés sémantiquement.
- Sur 152K clusterisé, le batch-16 dense bat le BVH spectral (6.31x vs 5.26x).
- Les timings varient avec la charge machine ; la parité (0 miss) est stable, pas les débits.
