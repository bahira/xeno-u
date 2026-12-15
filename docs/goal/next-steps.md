# Prochaines étapes recommandées (15/12/2026)

État : tout ce qui peut tourner sur cette machine est fait ; il reste des mesures T4
(utilisateur), des décisions (utilisateur) et une resynchronisation HF (token).

## 1. Mesurer ce qui vient d'être optimisé (T4)

Le correctif d'occupation (`62f19d6`, ~12 KB de shared au lieu de 28 KB) ne touche que le
**mode 3**. Le tenseur mesuré jusqu'ici (`in_proj_qkv`) est en **mode 1** : la prochaine
exécution de `T4_verify` doit donc afficher le même temps (~0.09 s) - ce serait un vrai
constat, pas un échec. Pour mesurer le gain il faut un tenseur en mode 3 : la nouvelle
cellule 5c du notebook balaie les premiers tenseurs et affiche l'histogramme des modes.

Prédiction falsifiable : si l'occupation était le limiteur, un tenseur mode 3 devrait
décoder ~2.5x plus vite qu'avec l'ancien kernel. Si le temps ne bouge pas, l'hypothèse
« occupancy-bound » est fausse et la prochaine piste est le range coder lui-même
(checkpoint du flux pour décoder en parallèle - de la recherche, pas un patch).

## 2. Ce que l'écosystème offrait et qu'on n'a pas encore exploité

| Repo | Ce qu'il apporte | Pourquoi c'est intéressant sur T4 | Coût |
|---|---|---|---|
| `xeno-kv` | KV compressé à 56.28 %, 73.39 % à T=32768 avec 508/512 pages élaguées, éviction sémantique 10/10 | la VRAM est la contrainte du contexte long sur une T4 - compresser le KV quadruple le contexte tenable | moyen : intégrer dans un vrai modèle |
| `xeno-moe` | ZeroCopy-MoE : routage Top-2 exact, 2.20x à 3.56x sur CPU (jusqu'à 8.91x sous pression mémoire) | Qwen4 est un MoE - ne décoder que les experts choisis réduit la bande passante | mesuré CPU seulement |
| `xeno-unified4k` | routeur de poids par tuile (Top7 / v7-4bit / tANS) | choisir le meilleur codec par tuile | non mesuré sur GPU |
| `xenocc` | passe de compilation qui empaquette les BF16 statiques et abaisse la boucle consommatrice | packaging réel | hors périmètre T4 |

Recommandation : `xeno-kv` est le seul qui attaque une contrainte *dure* de la T4 (la VRAM).
Le reste ne vaut la peine qu'une fois qu'un chemin compressé bat le dense quelque part -
or le GEMV fusionné perd encore contre cuBLAS.

## 3. Décisions en attente

- **Qwen4 IQ2 (a/b/c)** : sans réponse, aucun téléchargement lourd.
- **Publication PyPI** de `tools/xeno_cli.py` : action publique, donc accord explicite requis.
- **Dataset HF** `ichibanm/xeno-u-proof-ledger` : à resynchroniser quand un token HF sera
  disponible dans la session.

## 4. À lancer en priorité sur la T4, par ordre de valeur

1. `T4_verify` (avec la cellule 5c) : PASS mode 1 attendu, mesure du mode 3.
2. `xeno_t4_tokens_per_second` : les multiplicateurs réels de tok/s (batch, compile, spéculatif).
3. `xeno_ecosystem_t4` : sidecar GGUF sans perte + certificats omega-inference.
4. `xeno_t4_memory_bound` : le seuil de débit de décodage GPU à atteindre.
