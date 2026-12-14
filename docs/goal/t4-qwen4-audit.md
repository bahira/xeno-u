# Qwen4 XENO audit on a real T4 (Colab) - run in progress

Source : `qwen4_xeno_colab_t4.ipynb` exécuté par l'utilisateur sur Colab (T4),
output relu le 14/12/2026. **Run partiel** : seules les cellules 2 et 4 ont
produit une sortie au moment de la rédaction. Rien ici n'est extrapolé.

## Environnement mesuré

Tesla T4, 15.64 GB VRAM, 2 cœurs CPU logiques. Kernel CUDA `sm_75` `__dp4a`
compilé et lancé : 4 096 pages en 0.0088 ms, 65 536 chunks en 0.0628 ms.

## Audit XENO du shard 12 (Qwen4-35B-A3B, 3.76 GB de poids bf16, 5 tenseurs)

Chaque ligne est vérifiée bit-exacte (`sha256`/`memcmp`) sur les poids réels :

| tenseur | Top7 | Shannon | exceptions | décodage | exact |
|---|---:|---:|---:|---:|---|
| layers.0.mlp.experts.down_proj | 78.49 % | 66.26 % | 3.25 % | 0.52 GB/s | True |
| layers.1.mlp.experts.down_proj | 77.94 % | 66.02 % | 3.06 % | 1.69 GB/s | True |
| layers.1.mlp.experts.gate_up_proj | 78.34 % | 66.20 % | 3.20 % | 1.22 GB/s | True |
| layers.2.mlp.experts.down_proj | 77.89 % | 66.06 % | 3.05 % | 2.62 GB/s | True |
| layers.2.mlp.experts.gate_up_proj | 77.93 % | 66.16 % | 3.06 % | 2.47 GB/s | True |

Freivalds F_M61 : honest=1, 1bit_cheat=0.

## Ce que ça établit

- Le codec est **exact sur les poids Qwen4** (5/5 tenseurs), et la borne de
  Shannon ~66 % rejoint les 66.39 % mesurés localement sur la tête Qwen
  (`docs/goal/runner.md`, `docs/goal/codec-extra.md`).
- Le décodage sur 2 cœurs Colab donne **0.52-2.62 GB/s** (médiane ~1.9) :
  c'est le chiffre qui décide si un chemin compressé peut battre le dense sur
  GPU (voir `notebooks/xeno_t4_memory_bound.ipynb` pour le seuil à atteindre).
- Le kernel CUDA dp4a tourne réellement sur `sm_75` (item GPU longtemps bloqué).

## Ce que ça n'établit pas

- Un seul shard sur 33 (3.76 GB sur 113.65 GB) : rien sur les autres tenseurs.
- Aucune mesure de bout en bout (génération) dans ces cellules.
- Le débit de décodage varie de 0.52 à 2.62 GB/s sur le même shard : ordre de
  grandeur, pas constante.
- Le warning pip (`datasets` exige huggingface-hub <2.0, 2.7.0 installé) est
  cosmétique tant que l'API utilisée ne change pas - non vérifié plus loin.
