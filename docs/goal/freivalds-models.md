# Freivalds F(2^61-1) sur une matrice réelle par modèle (item #48)

Vérification probabiliste de Freivalds sur le corps F_p avec p = 2^61-1 = 2305843009213693951 :
pour un r uniforme dans [0, p), on teste r^T (W x) == (r^T W) x. Le produit honnête est toujours
accepté ; un produit falsifié (un élément de y = W x modifié, y[0] += 1 mod p) n'est accepté qu'avec
probabilité <= 1/p s'il diffère réellement.

Le chemin de code est exactement celui de `algebra/freivalds_layers.py` : `phi()` (plongement
homomorphe d'anneau des f32 dans F_p), `reduce_rows()`, `modmul64()` de `modp_kernel.py`, un seul
matvec (r^T W) par essai, partagé entre la vérification honnête et la vérification falsifiée.

## Commande

```powershell
$env:PYTHONPATH='C:\Users\Yuri\AppData\Local\Temp\opencode\algebra'
python 'C:\Users\Yuri\AppData\Local\Temp\opencode\fr-models\freivalds_models.py' qwen 32
python 'C:\Users\Yuri\AppData\Local\Temp\opencode\fr-models\freivalds_models.py' jeeves 32
python 'C:\Users\Yuri\AppData\Local\Temp\opencode\fr-models\freivalds_models.py' bitnet 8
```

Script : `C:\Users\Yuri\AppData\Local\Temp\opencode\fr-models\freivalds_models.py` ; sorties
`*.out.txt` et `freivalds_<modèle>.json` dans le même répertoire. Graine : 20261215.

## Résultats

| Modèle | Tenseur | Forme | Essais | Honnête accepté | Falsifié accepté | Verdict |
|---|---|---|---|---|---|---|
| BitNet | `embed_tokens[0:2560, 0:2560]` (f32 brut) | 2560 x 2560 | 8 | 8/8 | 0/8 | TRUE |
| Jeeves-Small-95M | `lm_head.weight` (safetensors) | 32000 x 576 | 32 | 32/32 | 0/32 | TRUE |
| Qwen (xeno-weights) | `lm_head[0:896, 0:896]` (f32 brut) | 896 x 896 | 32 | 32/32 | 0/32 | TRUE |

Durées mesurées (une seule machine, i7-7660U, 2 cœurs, sans GPU) :

| Modèle | Mise en place (phi + y honnête) | Essais |
|---|---|---|
| BitNet | 56.67 s | 93.4 s |
| Jeeves | 134.55 s | 250.11 s |
| Qwen | 1.23 s | 18.37 s |

Sur les trois modèles : l'identité tient pour le produit honnête à chaque essai, et aucune falsification
n'a jamais été acceptée.

## Limites

- Une seule matrice par modèle, et pour BitNet et Qwen seulement une tranche (les 2560 premières lignes
  d'embedding, les 896 premières lignes de lm_head) : ce n'est pas le modèle entier.
- Le falsifié est toujours le même type de faute (un seul élément de y changé, à l'indice 0, +1 mod p).
  Une corruption plus subtile ou diffuse n'est pas testée ici.
- 8 essais pour BitNet et 32 pour les autres : la borne théorique de fausse acceptation (<= 1/p par
  essai) n'est pas exercée empiriquement, elle est seulement consistante avec 0 acceptation observée.
  Le cas 1000 essais sur 896x896 est déjà couvert par `freivalds_real.py`.
- La mise en forme f32 -> F_p est exacte pour les valeurs dyadiques représentables en f32 ; les
  fichiers Jeeves passent par torch `.float()` avant `phi()`, sans perte pour du f32.
- Le choix des tranches suppose que les fichiers plats sont en f32, ligne par ligne, sans en-tête
  (tailles de fichier : 1313341440 = 128256 x 2560 x 4 octets, 544538624 = 151936 x 896 x 4 octets).
