# Comparaison appariée : qpar vs dense, avec statistiques exactes

Source : les logs existants `%TEMP%\opencode\qpar2\*.log` (script `paired_qpar.py` dans
`%TEMP%\opencode\paired`). Unité appariée : un run de `sl_qpar`, qui mesure dans le **même
processus** le dense INT8 B=1 et le spectral query-parallel sur les mêmes 16 requêtes.
Test : signe exact (binomiale, sans approximation normale) + IC bootstrap à 95 % du ratio médian.

| modèle | runs | qpar plus rapide | test du signe exact | ratio médian | IC 95 % bootstrap |
|---|---:|---:|---:|---:|---|
| Qwen2.5-0.5B | 4 | 4/4 | p = 0.125 | 1.79x | [1.21, 2.80] |
| BitNet-1.58-2B | 3 | 3/3 | p = 0.25 | 1.17x | [1.14, 1.52] |

VERDICT TRUE : qpar bat le dense B=1 dans tous les runs des deux modèles.
VERDICT UNVERIFIABLE pour la significativité : avec 4 et 3 runs, même un sans-faute ne passe
pas 0.05 au test exact (il faudrait 5/5 pour p = 0.0625, 6/6 pour p = 0.031). Le gain est
consistant mais l'échantillon est trop petit pour l'affirmer statistiquement.
VERDICT FALSE pour « qpar est le meilleur choix » : le GEMM dense batch-16 gagne dans chaque
run (0.31-0.77x sur Qwen, 0.36-0.53x sur BitNet).

Limites : les runs sont bruités (le même modèle donne 1.21x à 2.80x), les logs sont la seule
source, et un run a été fait sur une machine chargée. Un vrai test exigerait ≥ 6 runs par
modèle sur une machine au repos, ce qui demande de relancer `sl_qpar` (pas fait ici pour ne
pas dupliquer les mesures existantes).
