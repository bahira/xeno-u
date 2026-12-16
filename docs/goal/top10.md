# Top 10 des prochaines actions, par valeur attendue (16/12/2026)

Classement par « information gagnée par heure dépensée ». `FAIT` = livré et poussé aujourd'hui ;
`TOI` = demande une exécution Colab (je n'ai pas de GPU) ; `BLOQUÉ` = attend une décision.

## 1. Lancer `T4_verify` (mode 3) - FAIT côté notebook, TOI côté exécution

`bahira/xnt-gpu` `e9e571c`. Le correctif d'occupation (`62f19d6`) ne touche que le mode 3 ; le
tenseur déjà mesuré (`in_proj_qkv`) est en mode 1, donc **le temps ne doit pas bouger** : c'est la
prédiction. La cellule 5c balaie les modes pour trouver un tenseur mode 3 à chronométrer.
Falsifie l'hypothèse « occupancy-bound » si le mode 3 ne gagne rien : la piste suivante serait le
range coder lui-même (checkpoint du flux), pas la mémoire.

## 2. Faire tourner Qwen4-35B-A3B UD-IQ2_XXS sur la T4 - FAIT

`notebooks/xeno_qwen4_iq2_t4.ipynb` (nouveau). 23.4 GB en 2 shards, runtime **High-RAM**
obligatoire (12.7 GB ne suffisent pas), build llama.cpp `sm_75` sans `LLAMA_CURL`, sha256 des
shards comparés aux sommes publiées, une génération chronométrée, puis balayage de `--n-cpu-moe`
(48/40/32/24). Répond à « ça tourne et à quelle vitesse » avec des tok/s réels au lieu des chiffres
de la discussion HF. Corrige au passage trois bugs de l'ancienne cellule : `set -e` + `grep -q`
qui tuait le script, `-DLLAMA_CURL=ON` sans en-têtes libcurl, et un `-hf` qui téléchargeait 23 GB
sans vérifier la RAM.

## 3. Relancer le notebook tok/s - FAIT côté notebook, TOI côté exécution

`notebooks/xeno_t4_tokens_per_second.ipynb` (`c110c85`) installe `bitsandbytes` et protège la
cellule NF4. Il manque deux chiffres : NF4 et le décodage spéculatif. Déjà mesuré : SDPA 1.24x
eager, `torch.compile` 0.91x (inutile ici), batch 3.9x à B=4 et 4.55x à B=8 en débit total.

## 4. Rendre `xeno-kv` compilable - FAIT

`bahira/xeno-kv` `e0cad9c` : `xeno_common.h` vendé dans le dépôt, `-mbmi2` documenté. Les ratios
publiés se reproduisent exactement (56.28 %, 73.39 %, 508/512 pages, 0/10 vs 10/10) ; les débits
non. Détail dans `docs/goal/ecosystem-reverify.md`.

## 5. Arrêter d'essayer de xenoifier les modèles déjà quantifiés - FAIT

Mesuré : un GGUF BF16 passe de 994 MB à 663 MB (**66.68 %**), un GGUF Q8 de 832 MB à 833 MB
(**100.04 %**). Le codec compresse des charges BF16 ; un IQ2_XXS n'en a pas. La cible utile est
BF16 ou NF4, jamais un format déjà entropie-compressé. La cellule 6 du nouveau notebook refait la
mesure sur le fichier Qwen4 lui-même.

## 6. Abandonner `xeno-moe` comme levier - FAIT (mesure négative)

Compilé et exécuté : 0.84x / 0.43x / 1.00x / 0.70x, routage Top-2 exact à chaque run. Le 2.20x du
README ne se transpose pas sur cette machine. Ne pas y remettre d'heures sans une mesure GPU qui
montre le contraire.

## 7. Attaquer l'overhead du GEMV fusionné - TOI (besoin d'un GPU)

C'est la seule piste mesurée qui peut dépasser cuBLAS : le décodage va à 135-139 GB/s au cœur mais
le chemin complet perd (0.54x sur 4096², 0.66x/0.48x sur le lm_head réel) à cause de ~0.39 ms de
surcoût hors-cœur sur 67 MB. À instrumenter sur T4 avec des compteurs (pas des chronos muraux).

## 8. Décider du sort de XPv4 sur vrai KV - BLOQUÉ (décision)

Sur le vrai cache KV de Qwen (couche 0, 768 tokens) : cos 0.999974, erreur relative 0.73 %, mais
**argmax 8/14 têtes**. Un codec qui change 6 têtes sur 14 n'est pas utilisable pour l'attention.
Soit on ajoute un résidu par tête (coût), soit on classe XPv4 comme non déployable. Tant que ce
n'est pas tranché, ne pas le brancher dans un modèle.

## 9. Décision Qwen4 IQ2 (a/b/c) - BLOQUÉ (décision)

Sans réponse, aucun téléchargement lourd de poids XENO. Le notebook du point 2 télécharge le GGUF
unsloth (23.4 GB) sur la T4 de l'utilisateur, ce qui est une autre décision, déjà prise par lui.

## 10. Resynchroniser le dataset HF `ichibanm/xeno-u-proof-ledger` - BLOQUÉ (token)

`HF_TOKEN` absent de la session, aucun fichier de token. À faire dès qu'un token est fourni.

---

## Ce qu'il ne faut pas faire

- Ne pas re-mesurer les tok/s absolus d'une VM Colab à l'autre : seuls les ratios se transposent.
- Ne pas ajouter de kernel avant d'avoir le résultat du point 1 : deux optimisations empilées sans
  mesure ne disent plus laquelle a payé.
- Ne pas retenter la publication PyPI de `tools/xeno_cli.py` sans accord explicite : c'est une
  action publique et irréversible.
