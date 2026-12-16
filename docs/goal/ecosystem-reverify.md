# Écosystème bahira/* : ce qui se reproduit, ce qui ne se reproduit pas

Mesures faites le 16/12/2026 sur cette machine (i7-7660U, 2 cœurs / 4 threads, MinGW gcc 15.2,
AVX2, pas de GPU). Chaque ligne vient d'une compilation et d'une exécution réelles.

## xeno-kv : les ratios se reproduisent au chiffre près, pas les débits

`bahira/xeno-kv` **ne compilait pas depuis un clone frais** : `xeno_rope_kv.c` et `xeno_system.c`
incluent `xeno_common.h`, qui n'était pas dans le dépôt (seulement mentionné dans le README comme
venant de l'arbre XENO-2765, `usecases/part3`). Corrigé en vendant l'en-tête (`e0cad9c`), plus
`-mbmi2` documenté : `xeno_tans11_decomp` appelle `_bzhi_u64` et sans ce drapeau gcc s'arrête sur
`target specific option mismatch`.

```
xeno_rope_kv : 56.28% | memcmp=OK | Enc 10.8-38.4 MiB/s Dec 42.4-62.1 MiB/s
xeno_system  : KV 73.39% | Pruned 508/512 (99.2%) | FalsePruned=0 | Enc 6.1-15.2 MiB/s
features/07  : FIFO_Recall@10=0/10 (0%) vs XENO_ExpNorm=10/10 (100%)
```

VERDICT TRUE pour les ratios, les comptes de pages et `memcmp` : identiques à ceux publiés
(56.28 %, 73.39 %, 508/512, 0/10 vs 10/10) à chaque exécution. VERDICT FALSE pour les débits
annoncés (102.6/436.4 MiB/s) : cette machine à 2 cœurs donne 4 à 10x moins, et le débit varie
d'un run à l'autre. Les ratios sont le résultat durable ; les MiB/s ne se transposent pas.

Conséquence pour la T4 : la piste « KV compressé pour quadrupler le contexte tenable » reste
ouverte, mais elle est CPU-validée seulement. Rien ici ne dit ce que donne ce codec sur GPU, et
le format (AR(2) par dimension + phi + ZigZag + tANS-11) est séquentiel par dimension.

## xeno-moe : le routage est exact, le speedup ne se transpose pas

Compile et tourne avec les drapeaux documentés dans son README
(`-mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp`). Quatre exécutions :

| run | RawAll8 | ZeroCopy-MoE | speedup | Top-2 |
|---|---:|---:|---:|---|
| 1 | 21.00 ms | 25.00 ms | **0.84x** | 2/2 exact |
| 2 | 6.00 ms | 14.00 ms | **0.43x** | 2/2 exact |
| 3 | 62.00 ms | 62.00 ms | **1.00x** | 2/2 exact |
| 4 | 23.00 ms | 33.00 ms | **0.70x** | 2/2 exact |

VERDICT TRUE pour le routage exact (Top-2 identique aux experts de référence à chaque run).
VERDICT FALSE pour le gain sur cette machine : jamais au-dessus de 1.00x, médiane 0.77x, alors
que le README annonce 2.20x à 3.56x (mesuré sous Linux). Le mécanisme est plausible - ne décoder
que les experts routés - mais ici le coût de décodage par expert dépasse le gain de bande passante,
parce que 8 experts de 8 MiB tiennent déjà dans 16 GB de RAM et que le cache fait le travail.

Ce que ça change pour Qwen4 : le raisonnement « ne décoder que les experts choisis réduit la
bande passante » n'est pas soutenu par une mesure sur cette machine. Sur une T4, où la VRAM est la
contrainte, l'argument reste possible mais n'a pas été testé.

## Ce qui n'a pas été testé ici

`features/08_lazy_safetensors.c` et `xeno_next_89.c` demandent `mmap` POSIX et des signaux : hors
périmètre Windows. `xeno-unified4k` (routeur de codec par tuile) n'a pas été cloné.
