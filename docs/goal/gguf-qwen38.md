# Qwen3.8-2B-Distill GGUF : nouvelle mesure llama-bench (item #26)

Machine au repos (i7-7660U, 2 cœurs, pas de GPU dédié ; iGPU Intel Iris Plus 640 exposé comme Vulkan0).

## Fichier

`C:\Users\Yuri\.cache\huggingface\hub\models--empero-ai--Qwen3.8-2B-Distill-GGUF\snapshots\f4f73582d0b149595450c719b9a7521a03894f9c\Qwen3.8-2B-Q4_K_M.gguf`
(lien symbolique vers le blob `4aa0fb13...`, 1312164224 octets). Le nom de modèle interne du GGUF est
`qwen35 2B Q4_K - Medium` (1.21 GiB, 1.94 B paramètres). Aucun téléchargement.

Binaire : `C:\Users\Yuri\AppData\Local\Microsoft\WinGet\Packages\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe\llama-bench.exe`
(build 6f8895fee, 9893).

## Commande et sortie exactes (chemin par défaut, Vulkan)

```powershell
llama-bench -m <gguf>
```

```
| model                          |       size |     params | backend    | ngl |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --------------: | -------------------: |
| qwen35 2B Q4_K - Medium        |   1.21 GiB |     1.94 B | Vulkan     |  -1 |           pp512 |         17.26 ± 0.93 |
| qwen35 2B Q4_K - Medium        |   1.21 GiB |     1.94 B | Vulkan     |  -1 |           tg128 |          2.59 ± 0.51 |
```

Code de sortie : 0. Sortie complète : `C:\Users\Yuri\AppData\Local\Temp\opencode\fr-models\llama-bench-qwen38.out.txt`.

## Tentative sur le CPU seul (échec)

```powershell
llama-bench -m <gguf> -dev CPU
llama-bench -m <gguf> -ngl 0
```

- `-dev CPU` : rejeté (`error: invalid parameter for argument: -d`, puis message d'usage). `--list-devices`
  n'expose que `Vulkan0: Intel(R) Iris(R) Plus Graphics 640` ; le backend CPU n'est pas un périphérique
  sélectionnable dans ce build.
- `-ngl 0` : code de sortie 1, aucune mesure, aucune ligne de tableau ; seulement les messages de
  chargement des backends. Sortie : `...\fr-models\llama-bench-qwen38-ngl0.out.txt`.

## Statut des anciennes valeurs

Les anciennes valeurs « 0.55 pp13, 0.08 tg32 », mesurées sous forte charge CPU, sont remplacées par la
mesure propre ci-dessus (pp512 17.26 t/s, tg128 2.59 t/s), avec une réserve : la mesure propre a été
faite sur le backend Vulkan (iGPU), pas sur le CPU. Si les anciennes valeurs venaient du chemin CPU,
elles ne sont pas comparables ; le bloc CPU, lui, persiste : ce binaire ne produit aucune mesure sur le
CPU seul sur cette machine.

## Limites

- Une seule exécution sur une machine à 2 cœurs : les ± sont les écarts de llama-bench sur ses répétitions
  internes (5 par défaut), pas une mesure inter-exécutions.
- pp512/tg128 sont les longueurs par défaut de llama-bench, pas la configuration d'usage réelle.
- Le backend effectif est Vulkan0 (iGPU, mémoire partagée avec le CPU) : ce n'est pas un GPU dédié, et
  les chiffres ne se transposent pas à une autre machine.
- Le chemin CPU seul n'est pas mesuré (échec ci-dessus) ; aucune conclusion sur les performances CPU.
