# Preuves vÃ©rifiÃ©es (registre)

Ce fichier consigne ce qui a Ã©tÃ© **rÃ©ellement exÃ©cutÃ©** sur la machine de dev, avec les sorties exactes, et ce qui ne l'a pas Ã©tÃ©. Toute affirmation absente de ce registre doit Ãªtre considÃ©rÃ©e comme non vÃ©rifiÃ©e.

## Environnement

- Intel i7-7660U (2 cÅ“urs / 4 threads), 16 Go RAM, Windows, GCC 15.2.0 (MinGW-w64), OpenMP 4 threads.
- Pas de clang, MSVC, cmake, make, nasm, CUDA, ni libasan/libubsan.
- Les **dÃ©bits** (GB/s, tok/s) varient fortement avec la charge machine ; les **ratios, erreurs et paritÃ©s** sont dÃ©terministes.

## Commandes de reproduction

```
gcc -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -std=c99 xeno_verify.c -lm -o xeno_verify
gcc -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -std=c99 xeno_foulek.c -lm -o xeno_foulek
gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror xeno_omega.c -lm -o xeno_omega
./xeno_verify && ./xeno_foulek && ./xeno_omega
```

## 1. `xeno_verify.c` : codec Top7-3Bit, Shannon split-plane, Freivalds F(2^61-1)

Sortie :

```
[XENO-VERIFY] N=1048581 | Parity=TRUE | Top7-3Bit=74.60% | Shannon=65.78% | exc=20461 | Freivalds=(1,0)
[VERDICT] PASS
```

- `N = 1 048 581` est volontairement non multiple de 8 : la queue du codec est exercÃ©e.
- `Parity=TRUE` : dÃ©compression bit-exacte (`memcmp == 0`).
- `Freivalds=(1,0)` : `ráµ€(Wx) == (ráµ€W)x` accepte le produit honnÃªte et rejette une forgery d'un bit.
- Limite : le test Freivalds est probabiliste (faux positif â‰¤ 1/|F| par vecteur), et il valide la cohÃ©rence algÃ©brique du produit, pas la validitÃ© des donnÃ©es. `74.60 %` et `65.78 %` sont des mesures sur gaussien synthÃ©tique, pas des garanties.

### 1b. Sur poids reels (Qwen2.5-0.5B, projection de sortie liee = `embed_tokens` 151936 Ã— 896, f32)

Note de nommage : Qwen2.5-0.5B n'a PAS de `lm_head.weight` separe (embeddings lies, verifie dans le safetensors). Le tenseur teste ici est donc `model.embed_tokens.weight`, qui sert aussi de projection de sortie. Les docs plus anciennes qui disent "lm_head" designent ce meme tenseur.

Le tenseur rÃ©el (544 Mo f32, extrait du Hub par HTTP Range) converti en BF16, puis passÃ© au codec :

```
[XENO-VERIFY --weights lm_head.f32] N=136134656 | Parity=TRUE | Top7-3Bit=76.74% | Shannon-Bound=66.12% | exc=3625184 (2.66%)
[VERDICT] PASS
```

- `Parity=TRUE` sur 136 M Ã©lÃ©ments rÃ©els : la dÃ©compression est bit-exacte aussi hors donnÃ©es synthÃ©tiques.
- `76.74 %` du BF16 (soit **-23.3 %** de RAM/VRAM) sur des poids rÃ©els : le chiffre `72 %` du log est dans cet ordre de grandeur. La borne de Shannon (66.12 %) montre qu'il reste ~10 points de marge Ã  un codec parfait.
- Limite : c'est un ratio de taille, pas un gain de vitesse ; et il dÃ©pend du tenseur (les embeddings/activations ne se compressent pas forcÃ©ment pareil).
- Bug rÃ©el trouvÃ© en testant BitNet (D=2560) : `float wf[2048]` sur la pile dÃ©bordait pour D_pad > 2048 (segfault 0xC0000005). CorrigÃ© en VLA `wf[d_pad]` ; paritÃ© inchangÃ©e aprÃ¨s le fix.

### 1c. Matrice cross-architecture (TOP-2)

32 tenseurs reels, 4 modeles, via `xeno_verify --weights` : Qwen2.5-0.5B (bf16), Jeeves-Small-95M (fp32, D=576), opt-125m (fp16), distilgpt2 (fp32). Rapport complet : `docs/goal/codec-matrix.md`.

- **Parite bit-exacte sur 32/32 tenseurs** (`Parity=TRUE`, `[VERDICT] PASS`).
- Meilleurs ratios : embeddings/lm_head (moyenne 76.3 %, exc 2.5 %) et projections MLP (77.9 %). Pires : projections d'attention (82-86 %), avec un cas extrÃªme **distilgpt2 `c_proj` = 106.54 %** (exc 12.60 %, borne Shannon 70.08 %, re-verifie a la main) : le codec peut GROSSIR un tenseur a exceptions denses.
- Le ratio est pilote par les exceptions : `ratio ~ (1.375 + 6*exc)/2` reproduit chaque mesure (2.66 % -> 76.74, 12.60 % -> 106.54) ; la borne de Shannon n'a pas de terme d'exception, d'ou l'ecart.
- Limite : un seul tenseur par type et par modele (pas de dispersion par couche), et les sources fp32/fp16 passent par un arrondi BF16 avant codage : la parite est prouvee sur les donnees arrondies BF16, pas sur les poids d'origine.

Extension (agent, `docs/goal/codec-extra.md`), 18 tenseurs de plus, parite TRUE partout :

- whisper-small (poids CTranslate2 BF16) : le codec **grossit** ces tenseurs (193-315 % du BF16, 42-82 % d'exceptions) car top-7 ne couvre que 18-31 % des exposants. Pas re-verifie localement (aucun dump conserve) : rapporte, pas certifie.
- NLI MiniLM / distilbert SST-2 : 73.9-78.0 %. glublm-36m : 73.47 % sur 39.3M params.
- Qwen2 embed : 76.79 % (exc 2.68 %, Shannon 66.08 %, re-verifie a la main) vs Qwen2.5 76.74 % : indistinguables.
- Dispersion par couche sur Qwen2.5 `q_proj` : 80.01-85.45 % (couches 0/5/12/23), les couches extremes compressent le moins.
- Arrondi BF16 des sources fp16 (opt-125m) : 1 374 145 / 1 574 400 elements (87.3 %) perdent des bits de mantisse a l'arrondi. Attention : la parite `memcmp` est prouvee sur les donnees arrondies BF16, pas sur les poids fp16 d'origine. Codec sur opt-125m embed : 76.39 % (exc 2.55 %, Shannon 65.87 %).

### 1d. Algebre exacte sur tenseurs reels (TOP-4/5)

Sur `q_proj` reel de Qwen2.5-0.5B (896x896), 229 376 produits scalaires, reference exacte `fsum` certifiee contre `Fraction` :

```
max |naive fp32 - exact| = 3.843e-05
max |fp32 BLAS  - exact| = 1.773e-05
max |fp64       - exact| = 1.776e-15   (fp64 n'est pas exact, quelques ulps)
Freivalds F(2^61-1), 1000 essais : produit honnete accepte 1000/1000 | forgery 1 element acceptee 0/1000
```

- C'est l'erreur que l'accumulateur Kulisch elimine : ~3.8e-05 en absolu sur des dots reels.
- La garantie de Freivalds est la borne 1/p = 4.34e-19 ; le 100 % mesure est empirique (un seul tenseur, un seul sens de forgery).
- Rapport complet : `docs/goal/algebra-real.md`.

## 2. `xeno_foulek.c` : codecs sans perte + audit contextuel

Sortie :

```
[CTX-BF16 N(0,0.02^2)] SplitBound=65.78% (10.525 b/w) | JointCtxBound=65.23% (10.437 b/w, gain=-0.088 b/w)
[FOULEK-WAVE-BF16] raw=8.00 MiB -> 2.14 MiB (26.80%, 3.73x) | enc=0.92 GB/s dec=1.63 GB/s | memcmp==0: 1
[FOULEK-243 TERNARY] zero_blocks=49152/65536 | BF16(8.00 MiB) -> 0.27 MiB (3.32% = 0.531 bits/w, 30.1x vs BF16!) | enc=4.13 dec=3.15 GB/s(eqBF16) | exact=1
[FOULEK-FWHT64-Q2 (12.5% = 8x!)] Outlier-Block Q2 MSE: Raw=2.9753e-03 -> FWHT64=1.6974e-04 (17.53x lower error!) | Cos=0.92162
```

- CTX-BF16 : la borne jointe `H(E,M)+1` (65.23 %) est infÃ©rieure de `0.088 b/w` Ã  la borne split `H(E)+8` (65.78 %) â†’ la mantisse dÃ©pend de l'exposant (queues gaussiennes), la borne split surestime. C'est une borne entropique, pas un codec rÃ©alisable.
- FOULEK-WAVE et FOULEK-243 : `memcmp == 0` vÃ©rifiÃ©.
- **Attention au `30.1x`** : il vaut pour ce jeu de donnÃ©es Ã  ~75 % de blocs zÃ©ro. Sur du ternaire dense (BitNet 1.58b), le format coÃ»te 14 octets par 64 poids = `1.75 b/w` â‰ˆ 9.1x vs BF16, pas 30x.
- FWHT64-Q2 : quantification 2 bits **avec perte** (MSE Ã· 17.53, Cos 0.92162) ; ce n'est pas un codec sans perte.
- Les dÃ©bits (GB/s) ci-dessus sont ceux de cette machine ; ceux du log AI Studio (1.32 / 1.87 GB/s, 8 vCPU) sont diffÃ©rents.

## 3. `xeno_omega.c` : pruning certifiÃ©, Shared-BVH Batch-16, FFN ReLU exact

Run pleine Ã©chelle (1M Attn Ã— 524K FFN, donnÃ©es non triÃ©es), `rc = 0` (gate de paritÃ© `attn_err < 1e-4` et `ffn_err < 1e-4`) :

```
[PARITY_B16] Att_open=525/66826 (0.786%, err=8.345e-07) | FFN_open=543/34185 (1.588%, err=5.424e-06) | Neff0=160.5
[HONEST_DENSE_AVX2_8T] 732.25 ms/tok -> 1.37 tok/s (1-layer 1048576 Attn + 524288 FFN)
[SHARED_B16_1T] 1833.1 queries/s (1342.3x) | HorizonJump(L=64): 117318.9 tok/s (85907.0x)
[SHARED_B16_8T] 3107.3 queries/s (2275.4x) | HorizonJump(L=64): 198870.0 tok/s (145623.0x!!)
```

Run rÃ©duit (surcharges `-DN_KV=(1u<<17) -DN_FFN=(1u<<16)`), utilisÃ© par la CI :

```
[PARITY_B16] Att_open=58/9768 (0.594%, err=2.384e-07) | FFN_open=75/4997 (1.501%, err=2.012e-07) | Neff0=31.8
```

- Les nombres de paritÃ© pleine Ã©chelle (`525/66826`, `8.345e-07`, `543/34185`, `5.424e-06`, `Neff0=160.5`) sont **identiques au log AI Studio**.
- Le certificat est un vrai minorant : Parseval-16D (`H_64` orthogonale), boÃ®tes/boules 64D, borne triangle batch. Le pruning reste valide quand `m_best` augmente (tau ne fait que dÃ©croÃ®tre).
- Le taux de pruning est **data-dependent** : sur des poids rÃ©els, la mÃªme machinerie n'a rien prunÃ© (0.91x sur le lm_head Qwen).
- Les ratios `1342x / 2275x` dÃ©pendent de la baseline dense, qui jitte Ã©normÃ©ment (4.82â€“42.13 tok/s dans le log, 1.37 tok/s ici). Les `198 870 tok/s` d'ici et les `608 866 tok/s` du log sont le mÃªme code sur du matÃ©riel diffÃ©rent : Ã  prendre comme ordre de grandeur, pas comme mesure reproductible.
- `HorizonJump` compte `L` jetons par saut quand `Neff` passe un seuil : c'est un dÃ©bit Â« horizon comptÃ© Â», **pas** une gÃ©nÃ©ration multi-tokens acceptÃ©e/vÃ©rifiÃ©e.

## 5. InfÃ©rence Qwen2.5-0.5B sur ce nÅ“ud (baseline)

`transformers 5.15.0` + `torch 2.9.1+cpu`, fp32, 4 threads, gÃ©nÃ©ration greedy :

```
[HF CPU fp32] prefill 13 tok: 0.695s
[HF CPU fp32] decode 32 tok: 8.34s -> 3.84 tok/s
[HF CPU fp32] weights: 494.0M params, 1.98 GB fp32
```

Baseline llama.cpp Q4_K_M du mÃªme modÃ¨le (`llama-bench`, GGUF officiel Qwen2.5-0.5B-Instruct, 462.96 MiB, 4 threads) :

```
| backend | ngl | test | t/s |
|---|---|---|---|
| Vulkan (iGPU) | -1 | pp13 | 14.26 Â± 4.95 |
| Vulkan (iGPU) | -1 | tg32 | 11.64 Â± 1.66 |
| Vulkan (ngl 0, CPU) | 0 | pp13 | 24.44 Â± 4.73 |
| Vulkan (ngl 0, CPU) | 0 | tg32 |  8.95 Â± 1.06 |
| Vulkan (ngl 0, CPU) | 0 | pp13 | 20.44 Â± 10.10 |
| Vulkan (ngl 0, CPU) | 0 | tg64 |  6.97 Â± 0.95 |
```

- En CPU pur, Q4_K_M dÃ©code entre `6.97` et `8.95 tok/s` selon la charge, soit au moins **1.8x** la baseline HF fp32 (3.84 tok/s) : la quantification 4-bit et les noyaux ggml optimisÃ©s paient, mÃªme sans GPU.
- `llama-bench` rapporte `630.17M params` pour ce GGUF : c'est 494M + le `lm_head` non partagÃ© (151936 Ã— 896 = 136M), pas une erreur de comptage.
- Limite : `llama-cli` avec ce build ne produit aucune sortie exploitable sur cette machine (exit 1, aucun token) ; la mesure vient de `llama-bench`, qui fait un vrai prefill + decode.

Comparaison avec XENO (codec mesurÃ© section 1b) :

- BF16 = 0.98 Go ; compressÃ© Ã  76.74 % = 0.75 Go.
- DÃ©compression 1 thread : 1.35 GB/s â†’ plafond `0.75 / 1.35 â‰ˆ 0.55 s/token` â‰ˆ **1.8 tok/s**, en dessous des 3.84 tok/s denses.
- Le dÃ©codage dense lit dÃ©jÃ  ~7.6 GB/s de poids effectifs : il est dÃ©jÃ  proche de la bande passante, et 4 threads de dÃ©compression (~5.4 GB/s) n'apporteraient au mieux que la paritÃ©, avant le coÃ»t du GEMV.
- **Verdict : sur ce nÅ“ud, XENO est un Ã©conomiseur de RAM/VRAM (Ã—0.77 en BF16), pas un accÃ©lÃ©rateur d'infÃ©rence pour un modÃ¨le dense.** Un gain exigerait un chemin memory-bound oÃ¹ la dÃ©compression est plus rapide que la lecture BF16, ce qui n'est pas le cas ici.

## 6. `xeno_omega_complete.c` (build consolidÃ©, `--quick` et FULL)

CompilÃ© `-std=c11 -Wall -Wextra -Werror` avec GCC 15.2.0. PortabilitÃ© : `a32_alloc` utilise `malloc` sous MinGW (`aligned_alloc` absent, toutes les charges AVX2 sont non alignÃ©es) ; les `if` en cascade du source d'origine ont Ã©tÃ© sÃ©parÃ©s pour `-Werror`.

`--quick` (N_KV = N_FFN = 131072, CI/ASAN) :

```
[FOULEK] CtxBF16: Split=65.78% Joint=65.19% | Top7=74.59% (exact=1) | Wave=26.77% (exact=1) | Base243=3.32% (exact=1)
[ALGEBRA] Kulisch=3.141593 (err=0.0e+00) | Freivalds=(honest:1, cheat:0) | NaN_Heal=2/2
[OMEGA-PARITY] Att_open=56/9768 (err=2.384e-07) | FFN_open=128/9530 (err=4.694e-07) | Single_open=56 (Neff=23.5)
[STATUS] ALL_PASS_BIT_EXACT
```

FULL (1M Attn Ã— 524K FFN), `rc = 0` :

```
[FOULEK] CtxBF16: Split=65.78% Joint=65.23% | Top7=74.68% (exact=1) | Wave=26.79% (exact=1) | Base243=3.32% (exact=1)
[ALGEBRA] Kulisch=3.141593 (err=0.0e+00) | Freivalds=(honest:1, cheat:0) | NaN_Heal=2/2
[OMEGA-BUILD] Atlas=28174.0 ms | FFN=15306.0 ms
[OMEGA-PARITY] Att_open=384/66826 (err=8.345e-07) | FFN_open=444/34185 (err=5.424e-06) | Single_open=384 (Neff=241.5)
[SPEED] Dense8T=0.48 tok/s (2075.00 ms) | OMEGA-B16-8T=648.6 q/s (1345.9x) | HorizonJump(L=64)=41512.1 tok/s (86137.6x!)
[STATUS] ALL_PASS_BIT_EXACT
```

- Les erreurs de paritÃ© (`8.345e-07`, `5.424e-06`) sont identiques au log AI Studio ; les compteurs de chunks ouverts diffÃ¨rent lÃ©gÃ¨rement (384 vs 525 sur 66826, 444 vs 543 sur 34185) car la version consolidÃ©e explore top-16 en phase 1, mais la paritÃ© reste exacte.
- Kulisch : `1e18 + Ï€ - 1e18` restitue Ï€ exactement (err 0).
- Dense8T = 0.48 tok/s ici contre 4.82â€“42 dans le log : machine plus lente. Les ratios (`1345.9x`, `86137.6x`) dÃ©pendent de cette baseline.

## 7. GEMV fusionne vs lecture BF16 brute (`xeno_gemv_bench.c`, lm_head reel)

`./xeno_gemv_bench --weights lm_head.f32 151936 896` (i7-7660U, 4 threads OpenMP) :

```
[CODEC] M=151936 K=896 N=136134656 | compressed=76.74% of BF16 | exc=2.66% | parity=TRUE
[DECODE] 1T: 0.36 GB/s | 4T: 1.13 GB/s
[GEMV dense BF16] 1T: 386.58 ms | 4T: 242.51 ms
[GEMV fused Top7] 1T: 628.98 ms | 4T: 216.12 ms
[CHECK] max|fused-dense| = 2.086e-07 (max|dense| = 6.540e-01, rel = 3.19e-07)
[VERDICT] fused/dense time ratio 1T: 1.63x | 4T: 0.89x (>1 = fused slower)
```

- En 1 thread le chemin fusionne perd (1.63x) : la decompression coute plus que les 23 % de bande passante economises.
- En 4 threads il gagne marginalement (0.89x, soit 11 %) sur ce GEMV 151936 x 896. Gain fragile, dependant de la machine et du noyau.
- Le decodage multi-thread passe de 0.36 a 1.13 GB/s (3.1x sur 4 threads).
- L'ecart n'est pas nul (rel 3.2e-07) car les exceptions sont ajoutees apres la boucle vectorielle, dans un ordre different du chemin dense.
- Note : le decode mesure ici (0.36 GB/s 1T) differe du 1.35 GB/s mesure par `xeno_verify --weights` ; harnais et chronometrage differents, chiffre a prendre avec cette reserve.

### 7b. Pruning spectral sur poids reels : balayage des seuils (M4)

`./xeno_spectral_lmhead --weights lm_head.f32 151936 896`, compile avec `-DR_SUB=â€¦ -DVH_ETA=â€¦` (defines surchargeables depuis ce commit) :

```
R_SUB=32 ETA=1.0002 : Dense INT8 13.312 ms/tok | Spectral 21.438 ms/tok | 0.62x | eval=61.688% | misses=0/16
R_SUB=16 ETA=1.0002 : Dense INT8  9.000 ms/tok | Spectral 33.750 ms/tok | 0.27x | eval=90.748% | misses=0/16
R_SUB=32 ETA=1.01   : Dense INT8 29.312 ms/tok | Spectral 42.312 ms/tok | 0.69x | eval=61.688% | misses=0/16
R_SUB=64 ETA=1.0002 : Dense INT8 82.375 ms/tok | Spectral 120.000 ms/tok | 0.69x | eval=58.192% | misses=0/16  (run precedent, machine chargee)
```

Apres parallelisation du tier macro (`#pragma omp parallel for` sur les bornes macro, 4 runs consecutifs) :

```
Dense INT8 12.2-17.4 ms/tok | Spectral 24.3-27.1 ms/tok | 0.49x / 0.57x / 0.53x / 0.65x  (un run isole: 0.85x)
eval=61.688% et misses=0/16 identiques dans les 4 runs
```

- Verdict : sur poids reels, le pruning spectral ne gagne dans **aucune** configuration testee (0.27x a 0.85x, toujours < 1). La parite est exacte (`misses=0/16`) : le minorant est correct, c'est le surcout du parcours BVH + test des bornes qui domine.
- Le taux d'evaluation (`eval%`) est exact et deterministe : 61.688 % a R_SUB=32, 90.748 % a R_SUB=16 (les bornes basse dimension sont plus laches), 58.192 % a R_SUB=64. Il ne change pas avec la parallelisation.
- La parallelisation du tier macro aide (meilleur run 0.85x vs 0.69x) mais ne renverse pas le signe : la baseline dense est elle-meme OpenMP 4 threads.
- Les ratios `x` sont bruyants : la baseline dense elle-meme oscille de 9 a 82 ms/tok entre runs. A lire comme un ordre de grandeur, pas une mesure.
- Conclusion honnete : data-dependent et defavorable ici. Un gain exigerait des bornes beaucoup plus serrees (plus de dimensions spectrales) sans payer la traversee, ce qui n'est pas demontre sur ce noeud.

### 7c. Query-parallel spectral pruning (`-DXENO_EXPERIMENT_QPAR`)

Le dense utilise 4 threads OpenMP ; le spectral sequentiel traitait les 16 requetes une a une sur 1 thread. Les requetes sont independantes, donc les repartir sur les threads est exact par construction. Le bloc ajoute derriere le define re-execute les memes 16 requetes en `#pragma omp parallel for schedule(dynamic,1)` et compare chaque id au dense.

13 repetitions sur le vrai lm_head :

```
0.51x / 1.01x / 1.07x / 1.17x / 1.22x / 1.27x / 1.31x / 1.48x / 1.49x / 1.69x / 3.21x / 3.39x / 4.13x
mediane 1.31x | 12 runs sur 13 > 1 | argmax mismatches = 0/16 dans chaque run
```

- C'est le premier regime ou le pruning spectral peut battre le dense B=1 sur poids reels (sequentiel : 0.27x-0.85x, Â§7b), mais le gain n'est PAS robuste.
- Gain uniquement contre le dense **B=1** : contre le Dense Batch-16 GEMM, le meilleur chemin spectral perd toujours (`0.14x-0.39x` selon modele/run). Le pruning spectral n'est competitif qu'en decodage mono-requete ; en prefill batchÃ© le dense B16 reste plusieurs fois plus rapide.
- Non robuste : 16 runs Qwen2.5 (0.51x a 4.13x, mediane ~1.3x mais 3 runs sur 16 sous 1) et 3 runs BitNet D=2560 (1.17x median, 3/3 > 1) ; le signe contre B=1 depend du modele et du run (`docs/goal/qpar-more.md`). Seul le deterministe est stable : mismatches 0/16, eval 61.688 % (Qwen) / 52.713 % (BitNet), union oracle 8.82 % / 7.29 %.
- Le gain vient de l'usage des threads, pas du pruning : `eval` reste 61.688 %.
- Tres bruyant (0.51x sous forte charge) : a lire comme une distribution, pas un chiffre unique.
- Laisse derriere le define (comportement par defaut inchange) tant qu'une vraie boucle d'inference ne batche pas 16 requetes.
- Deux autres essais rejetes par la mesure sont documentes dans `docs/goal/BREAKTHROUGH.md` : leaf batche 8 lignes (`eval` 61.7 % -> 158 %, pire) et best-first au niveau feuille (`eval` inchange, plus lent).

## 4/7. Ce qui n'est PAS vÃ©rifiÃ© ici

- **ASAN/UBSAN** : impossible en local (MinGW n'a pas libasan/libubsan). BranchÃ© en CI (`ci.yml`) et dans les notebooks Colab. Le `rc = 0` du log AI Studio n'est pas re-vÃ©rifiÃ© localement.
- **T4 / CUDA `sm_75`** : aucun nvcc/CUDA sur cette machine ; uniquement dans `notebooks/qwen4_xeno_colab_t4.ipynb`.
- Les identifiants de modÃ¨les HF (`Qwen/Qwen4-35B-A3B`, `unsloth/Qwen4-35B-A3B-GGUF`, `Qwen/Qwen2.5-3B-Instruct`) rÃ©pondent HTTP 200, mais leur contenu n'a pas Ã©tÃ© tÃ©lÃ©chargÃ©/exÃ©cutÃ© ici.
- Tous les blocs AI Studio absents du repo (`v6 tANS`, `XENO-LOCAL-KRR`, `XENO-SYNAPSE-LORA`, MPPI, Heston, CRISPR, â€¦) : sans source, ils restent des claims.

## Verdicts

| Ã‰lÃ©ment | Verdict |
|---|---|
| Top7-3Bit sans perte (paritÃ©, queue) | TRUE (data-dependent) |
| Top7-3Bit sur poids rÃ©els Qwen lm_head (76.74 %, paritÃ©) | TRUE (ratio de taille seulement) |
| Freivalds F(2^61-1) dÃ©tecte 1 bit | TRUE (probabiliste) |
| Borne jointe < borne split de 0.088 b/w | TRUE |
| FOULEK-WAVE / 243 `memcmp == 0` | TRUE (ratios data-dependent) |
| OMEGA paritÃ© exacte vs dense | TRUE (mesurÃ©) |
| `xeno_omega_complete.c` quick + full | TRUE (`ALL_PASS_BIT_EXACT`, erreurs identiques au log) |
| GEMV fusionnÃ© vs BF16 brut (4T) | Marginal (0.89x, 11 %) ; perd en 1T (1.63x) |
| Pruning ~99.2 % des pages H16 | TRUE sur ces donnÃ©es |
| Qwen2.5-0.5B fp32 CPU : 3.84 tok/s en dÃ©codage | TRUE (machine-dÃ©pendant) |
| llama.cpp Q4_K_M CPU : 6.97-8.95 tok/s (â‰¥1.8x HF fp32) | TRUE (llama-bench, 4T, machine-dÃ©pendant) |
| Pruning spectral sur poids rÃ©els (R_SUB 16/32/64, ETA 1.01, tier macro OpenMP) | NON : 0.27xâ€“0.85x, jamais > 1 (paritÃ© exacte) |
| XENO accÃ©lÃ¨re l'infÃ©rence dense Qwen0.5B | NON (plafond 1.8 tok/s < 3.84 tok/s mesurÃ©s) |
| `608 866 tok/s` / `30x` Base-243 sur BitNet | NON reproduit / FALSE en gÃ©nÃ©ral |
| ASAN rc=0 | UNVERIFIABLE en local (CI) |
| T4 CUDA, autres blocs XENO | UNVERIFIABLE (source absent / matÃ©riel absent) |
