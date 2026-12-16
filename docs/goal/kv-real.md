# XPv4 sur un vrai cache KV (Qwen2.5-0.5B, couche 0)

Question : le retrieveur XPv4 (xeno-photon) donne-t-il la même attention que le calcul
exact quand K, V et q viennent d'un vrai modèle, et pas de données synthétiques ?

Méthode (script `%TEMP%\opencode\kvreal\kv_real.py`) : Qwen2.5-0.5B-Instruct fp32 chargé
hors-ligne ; 768 tokens réels ; H = hidden_states[0] ; q/k/v projetés avec les vraies
matrices de la couche 0 (14 têtes Q, 2 têtes KV, head_dim 64, GQA) ; pour chaque tête Q,
la requête est le dernier token, K/V sont le cache complet, référence = softmax exacte en
numpy double sur les mêmes float32. XPv4 est compilé depuis `code/libxpv4.c` (le header
OpenMP est stubé : MinGW a `libgomp` mais Python n'a pas le runtime sur son PATH).

| mesure | valeur |
|---|---|
| cosinus minimal (sortie XPv4 vs exacte) | 0.999974 |
| erreur relative maximale | 0.7256 % |
| argmax de score identique | 8 / 14 têtes |

VERDICT TRUE sur l'approximation : sur de vraies valeurs, XPv4 retrouve l'attention exacte à
2.6e-5 près en cosinus.

VERDICT CORRIGÉ sur l'argmax : le diagnostic du 16/12/2026 (`kv_real2.py`, même modèle, même
couche, mêmes 768 tokens) mesure le déficit exact de chaque choix, `s_max - s[argmax_xpv4]`.
Les 6 désaccords ont un déficit **nul** : sur ces têtes, 21 à 86 clés partagent exactement le
score maximal, donc n'importe laquelle est un gagnant valide et la sortie d'attention est
identique (cosinus 0.999974). Aucune tête ne choisit une clé mesurablement pire. La formulation
précédente (« 6 têtes changent de token le plus attendu ») était vraie mais alarmiste : elle ne
distinguait pas une erreur d'un ex æquo.

Limites : une couche, une position, 768 tokens, `use_int4 = 0` (INT8) ; le
préconditionnement du repo suppose T multiple de 256 (T = 2048 renvoyait une sortie nulle,
T = 865 n'est pas un cas valide). Pour une décision de routage KV il faudrait l'argmax
exact, pas l'approximation - mais rien ici ne montre que l'approximation se trompe.

Reproduit sur Linux (GitHub Actions, ubuntu-latest, gcc 13, AVX2) par le workflow
`decisions` de ce dépôt : build rc 0, argmax 8/14, 6 ex æquo, **0 erreur réelle**, cosinus
minimal 0.999974 - les mêmes chiffres que sous MinGW.
