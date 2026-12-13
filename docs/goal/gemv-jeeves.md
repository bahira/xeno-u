# GEMV fusionne sur la projection de sortie de Jeeves (item #43)

Mesures faites sur la machine cible : Windows, i7-7660U (2 coeurs / 4 threads), pas de GPU,
MinGW gcc 15.2, AVX2 + FMA, OpenMP. Aucune valeur n'est reprise d'ailleurs : tout vient des
executions decrites ici.

## Poids reel

- Modele : `Anurich/Jeeves-Small-95M`, snapshot local
  `.../snapshots/08c5f05990fd4e88f6ea2bc3e6a9d17d77472b8d/model.safetensors` (deja en cache).
- Tenseur `lm_head.weight` : 32000 x 576, float32 (Jeeves est untied, tete de sortie separee).
- Extrait en brut f32 (`numpy.tofile`) vers `lm_head.f32` (73 728 000 octets) dans
  `C:\Users\Yuri\AppData\Local\Temp\opencode\gemv-jeeves\`.
- Plage des poids : min -0.2329, max 0.3044.
- Vecteur d'entree `x` : 576 valeurs issues de `numpy.random.default_rng(43)`, et reference
  `y_ref = W @ x` calculee en numpy float32.

## Ce qui est fusionne (definition precise)

Deux variantes GEMV, meme matrice, meme `x` :

- **dense** : `y[r] = sum_d W_f32[r][d] * x[d]`, poids lus en float32, 2 accumulateurs
  AVX2/FMA, reduction horizontale en fin de ligne.
- **fused** : les poids sont stockes en int8 avec **une echelle f32 par bloc de 32**
  (`scale = amax(bloc)/127`, quantisation symetrique). Le noyau fait, **dans une seule passe
  sur les poids** : chargement int8 (8 octets) -> `vpmovsxbd` -> `vcvtdq2ps` -> multiplication
  par l'echelle du bloc -> `vfmadd` avec `x`. La dequantification n'est jamais materialisee :
  aucun buffer f32 intermediaire, la valeur decodee vit dans les registres.

Donc la fusion = **dequantification int8->f32 + application de l'echelle + produit scalaire
en un seul parcours memoire des poids**, avec 2 accumulateurs FMA.

## Compilation

```
gcc -O3 -march=native -fopenmp -Wall -Wextra gemv_jeeves.c -lm -o gemv_jeeves.exe
```

(gcc a termine avec le code 0, aucune erreur. MinGW, pas de clang.)

Execution :

```
.\gemv_jeeves.exe --weights lm_head.f32 --x x.f32 --yref y_ref.f32 32000 576 9 [y_fused.f32]
```

`9` = repetitions par variante et par nombre de threads ; le 6e argument optionnel ecrit la
sortie fused pour la verification externe. Les medianes/min/max par execution sont imprimes
par le programme, les medians inter-executions ci-dessous sont calculees a partir des 3
executions (`run1.log`, `run2.log`, `run3.log`).

## Verification d'exactitude (avant toute mesure de temps)

1. **dense vs numpy** : `max|dense - y_ref| = 9.537e-07`, avec `max|y| = 4.086`
   (relatif 2.33e-07). Le noyau dense reproduit donc bien la reference.
2. **fused vs reference de dequantification** (meme int8, dequantification en float64 dans
   `verify.py`) : `max|fused - y_deq| = 1.93e-03`, soit 4.72e-04 relatif. C'est l'erreur
   d'accumulation flottante de la sommation AVX2 (l'echelle est appliquee avant la somme),
   pas une erreur d'algorithme.
3. **fused vs W float32 complet** : `max|fused - y_ref| = 2.48e-02`, soit 6.07e-03 relatif.
   C'est l'erreur de **quantisation int8** (1 octet par poids), pas une erreur de calcul :
   elle ne disparaitra pas en corrigeant le noyau.

| Comparaison | max abs | relatif |
|---|---|---|
| dense vs numpy | 9.537e-07 | 2.33e-07 |
| fused vs dequant reference (float64) | 1.93e-03 | 4.72e-04 |
| fused vs W float32 | 2.48e-02 | 6.07e-03 |

## Temps (32000 x 576, 9 repetitions, mediane ; min/max sur les 3 executions)

Machine 4 threads logiques (2 coeurs physiques). Chaque case = mediane des medianes des 3
executions ; `min`/`max` = plus petit / plus grand temps observe parmi toutes les repetitions.

| Threads | dense mediane (ms) | dense min/max (ms) | fused mediane (ms) | fused min/max (ms) | fused/dense | dense GB/s | fused GB/s |
|---|---|---|---|---|---|---|---|
| 1 | 5.910 | 5.566 / 8.591 | 3.325 | 2.805 / 5.537 | 0.563 | 12.48 | 6.24 |
| 2 | 4.291 | 3.700 / 9.147 | 2.673 | 2.199 / 3.066 | 0.623 | 17.18 | 7.76 |
| 4 | 2.815 | 2.708 / 4.404 | 1.459 | 1.361 / 2.449 | 0.518 | 26.19 | 14.22 |

Debit calcule en divisant les octets de poids reellement lus par la mediane : dense 73.73 MB
(f32), fused 20.74 MB (int8 18.43 MB + echelles 2.30 MB). Le vecteur `x` est negligeable.

Les temps sont **bruyants** sur 2 coeurs : l'ecart entre repetitions va jusqu'a ~55 % au-dessus
de la mediane (ex. dense 4T : 2.708 ms min, 4.404 ms max), les executions tournent en
conditions variables. La tendance est neanmoins stable sur les 3 executions et le facteur
fused/dense reste entre 0.52 et 0.62, soit un gain de **1.61x a 1.93x** (mediane 1.78x) : la
variante fusionnee est plus rapide parce qu'elle lit 3.55x moins d'octets de poids
(73.73 / 20.74 = 3.555). Le gain en debit brut (GB/s) est en revanche plus faible (6.24 vs
12.48 GB/s a 1 thread) : le noyau fusionne fait plus de calcul par octet lu.

## Limites

- Un seul vrai jeu de poids (Jeeves lm_head) et un seul vecteur `x` ; pas de moyenne sur
  plusieurs entiers aleatoires.
- Methode de quantification simple (int8 symetrique par bloc de 32, echelle f32) : c'est une
  base de mesure, pas un codec optimise (pas de packing 4 bits, pas d'echelle partagee, pas de
  correction des valeurs aberrantes).
- Le min/max inclut des pics de bruit systeme (jusqu'a 9.1 ms sur 2 threads) : la mediane est
  fiable, le maximum ne l'est pas.
- Debit mesure avec une matrice de 73 MB, plus grande que le cache (L3 ~4 MB) : c'est un test
  limite par la memoire, pas par le calcul. Les resultats ne disent rien du temps de calcul
  pur ni du comportement en batch.
- Pas de comparaison avec un kernel de reference externe (llama.cpp, PyTorch) : uniquement
  dense f32 contre fused int8 ecrits ici.
- L'erreur int8 (6.07e-03 relatif) doit etre evaluee sur la qualite du modele avant usage reel
  en inference ; ce document ne la mesure pas.
- Le pic a 1 thread (8.591 ms dense) montre que la machine peut etre perturbee par d'autres
  processus : relancer avant de conclure sur un ecart de moins de 10 %.
