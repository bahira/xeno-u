# Idée : un gym xeno-u ? (inspiration Scaler-1 / WeightSpaceGym)

Source lue : `github.com/WeightLabs/Scaler-1` (Apache-2.0, Python). C'est un
adaptateur LoRA qui apprend à un modèle à éditer des poids, évalué dans
`WeightSpaceGym` : des familles de tâches, une sandbox, un grader qui calcule
un score dans l'espace des poids (WSS), et un reward dense qui ne donne aucun
point gratuit (`wss <= 0.05` -> reward 0). Résultats annoncés : WSS moyen 0.443
-> 0.602 sur 252 tâches tenues à l'écart, 112 -> 151 résolues, McNemar exact
p = 6.5e-5.

## Pourquoi ça nous parle

Notre force réelle, c'est le **vérificateur exact** : parité bit-exacte du codec,
argmax identique à la force brute après élagage, Freivalds sans fausse
acceptation, Kulisch err = 0. C'est exactement la brique qui manque à la plupart
des gyms. Leur WSS est un score continu heuristique ; le nôtre serait un verdict
TRUE / FALSE.

## Familles réutilisables, avec notre vérificateur

| Famille Scaler-1 | Tâche xeno-u | Vérificateur exact |
|---|---|---|
| `stitch_and_compress` | encoder/décoder un tenseur sous un budget d'octets | roundtrip `memcmp == 0` + taille <= budget |
| `closed_form_edit` | corriger un tenseur pour qu'un codec le compresse mieux | taille mesurée avant/après, contenu intact |
| `gauge_forensics` | retrouver la rotation appliquée à un tenseur (Plato's Key) | erreur de reconstruction bornée |
| `compile_and_prove` | écrire un noyau qui passe nos tests de parité | parité vs référence + err Kulisch = 0 |
| `blind_trojan_sanitize` | détecter un tenseur altéré dans un lot | localisation exacte de l'altération |
| `dynamics_control` | choisir la taille de bloc / le mode par tenseur | taille compressée minimale, roundtrip exact |

## Ce qu'un gym minimal serait

Trois objets, c'est tout :

1. `family(task) -> (setup, check)` : `setup` rend un tenseur et un budget,
   `check(solution) -> bool` est notre vérificateur existant ;
2. `rollout` : un agent (nous, ou un modèle) produit une solution texte
   (code C, paramètres) ;
3. `score` : exact (nombre de tâches TRUE) plutôt que continu - plus dur à
   optimiser, mais impossible à flatter.

Le point délicat : sans modèle entraîné, un gym sert surtout à **évaluer**.
On peut déjà l'utiliser pour mesurer un modèle quelconque sur nos tâches.

## Ce qui manque avant d'en faire un

- Un format de tâche stable et une sandbox sûre (eux ont `sandbox.py` ; nous
  n'avons pas d'infrastructure d'exécution isolée).
- Assez de tâches pour que le score ait un sens (leur suite en a 252).
- Une décision : évaluer des modèles existants, ou entraîner un éditeur de
  poids (LoRA) comme Scaler-1. La première option est rapide et honnête ; la
  seconde demande du GPU qu'on n'a pas ici.

## Quick win proposé

`scripts/paired_eval_report.py` de Scaler-1 (gain apparié, IC bootstrap,
McNemar exact) est réutilisable tel quel sur nos logs appariés : dense vs qpar
par requête, ou tailles de bloc sur les mêmes tenseurs. Nos docs ne publient
que des médianes ; c'est le plus gros gain de rigueur pour le moins d'effort.
