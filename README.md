# xeno-u

Pruning exact, compression sans perte et vérification algébrique pour l'inférence CPU, en C99/AVX2 : on ne lit jamais les données qui ne peuvent pas gagner, et chaque chiffre est audité.

![CI](https://github.com/bahira/xeno-u/actions/workflows/ci.yml/badge.svg)

Le principe tient en trois lignes : des bornes mathématiques exactes (Parseval, BVH, boîtes/boules, triangle batché) éliminent des pages et des neurones sans jamais changer le résultat ; des codecs BF16 sans perte (`memcmp == 0`) réduisent ce qui reste ; un registre [`docs/VERIFIED.md`](docs/VERIFIED.md) consigne chaque sortie exacte, sa commande et ses limites. Ce qui n'y est pas n'a pas été vérifié.

## Démarrage rapide

```
gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c11 \
    xeno_omega_complete.c -lm -o xeno_omega_complete
./xeno_omega_complete --quick     # ALL_PASS_BIT_EXACT
```

Le test complet (1M Attn × 524K FFN) prend quelques minutes sur un 2 cœurs ; `--quick` est la config CI/ASAN.

## Fichiers

| Fichier | Rôle |
|---|---|
| `xeno_omega_complete.c` | Build mono-fichier : FOULEK v10 + algèbre exacte + moteur OMEGA. Modes `--quick` et FULL. |
| `xeno_omega.c` | Moteur OMEGA seul : Parseval-16D, Shared-BVH Batch-16, FFN ReLU exact, Horizon-Jump. Tailles surchargeables (`-DN_KV=…`). |
| `xeno_foulek.c` | Codecs FOULEK v10 : audit contextuel H(E,M), WAVE φ16, Base-243, FWHT64-Q2. |
| `xeno_verify.c` | Top7-3Bit sans perte, borne Shannon split-plane, Freivalds F(2^61−1). Mode `--weights fichier.f32`. |
| `xeno_gemv_bench.c` | GEMV : décodage fusionné + dot vs lecture BF16 brute, décodage 1T/4T. |
| `xeno_spectral_lmhead.c` | LM-head exact : SVD spectral rang-32 + BVH 3 niveaux, comparé à un oracle dense INT8. |
| `xeno_macro_dinkelbach_1m.c` | 1M × 64D : BVH macro, FWHT-64 (vérif Parseval), softmax exacte (Dinkelbach). |

## Résultats vérifiés (i7-7660U, 2 cœurs / 4 threads)

| Mesure | Résultat | Statut |
|---|---|---|
| OMEGA 1M × 524K : parité vs dense | Att_open 525/66826 (0.79 %), err 8.3e-07 · FFN 543/34185 (1.59 %), err 5.4e-06 | exacte |
| Consolidé `--quick` / FULL | `ALL_PASS_BIT_EXACT`, mêmes erreurs (8.345e-07 / 5.424e-06) | exacte |
| Top7-3Bit sur lm_head réel Qwen | 76.74 % du BF16, parité bit-exacte sur 136 M poids | sans perte |
| FOULEK-WAVE / Base-243 / FWHT-Q2 | 26.80 % · 3.32 % · MSE ÷ 17.53 | 2 sans perte, 1 avec perte |
| GEMV fusionné vs BF16 brut | 1T : 1.63× plus lent · 4T : 0.89× (11 % plus rapide) | marginal |
| Qwen2.5-0.5B fp32 CPU (baseline) | 3.84 tok/s en décodage, 0.695 s de prefill | référence |

Les ratios de pruning dépendent des données : sur des poids réels le pruning spectral est inefficace (0.91× sur le lm_head). Les débits dépendent de la machine ; la parité, non.

## Limites connues

- Les gains dépendent de la structure des données ; sur poids réels, le pruning ne gagne pas (0.91×).
- ASAN/UBSAN en local impossible (MinGW sans libasan) : CI et Colab seulement.
- Le noyau CUDA `sm_75` n'a jamais tourné ici (pas de GPU) ; voir `notebooks/`.
- Horizon-Jump compte `L` jetons quand `Neff` passe un seuil : débit « horizon compté », pas des jetons validés.
- Les `tok/s` absolus d'un log AI Studio ne se reproduisent pas sur une autre machine ; les ratios de parité si.

## Outils

Tous les binaires se compilent avec `gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror` (`-std=c99`, ou `-std=c11` pour `xeno_omega_complete.c`). Testé avec GCC 15.2.0 (MinGW-w64) ; la CI compile en gcc et clang sur ubuntu-latest avec ASAN/UBSAN.

## Licence

MIT.
