# Kulisch sur les sorties d'attention d'un vrai forward (item #35)

Modèle : `Qwen/Qwen2.5-0.5B-Instruct`, cache local, offline (`HF_HUB_OFFLINE=1`), CPU, `transformers 5.15.0`, `torch 2.9.1+cpu`.
Scripts et logs : `C:\Users\Yuri\AppData\Local\Temp\opencode\kulisch-attn\`
(`kulisch_attn.py`, `run.log`, `kulisch_attn.json`, `check_attn_probs.py`, `check2.log`).

## Méthode

Forward réel sur un texte de 14 tokens (*« The capital of France is Paris. The capital of Japan is Tokyo. »*),
`attn_implementation="eager"`, fp32. Des hooks capturent les entrées/sorties de `q_proj`, `k_proj`, `v_proj`,
`o_proj` aux couches 0, 12 et 23 (sur 24). Deux familles de produits scalaires réels sont mesurées :

- **A) o_proj** : pour chaque token, la ligne de contexte d'attention (14 x 896) multipliée par chacune des
  896 lignes de `o_proj.weight` → produits de longueur 896. La sortie réelle de `o_proj` produite par le
  modèle est aussi comparée à l'exact.
- **B) scores q·k** : q et k capturés, RoPE appliqué localement, produit de chaque requête (14 têtes,
  GQA 14/2) avec chaque clé causale → produits de longueur 64 (head_dim).

**Référence exacte (Kulisch-style)** : même approche que `algebra/kulisch_real.py` : chaque produit f32 x f32
est exact en float64 (24+24 ≤ 53 bits de mantisse), puis `math.fsum` donne la somme exacte correctement
arrondie une seule fois. Un accumulateur Kulisch (seaux par exposant, cf. `xeno_omega_complete.c:388`)
donne par construction la même valeur exacte. Elle est recoupée contre l'arithmétique `Fraction` :
27 produits vérifiés, **0 désaccord**.

**Contrôle de validité des q·k** : `softmax(q·k / √64)` reconstruit localement est comparé aux probabilités
d'attention du modèle (`output_attentions=True`) : écart max |Δp| = 9.477e-06 (L0, ligne 0 exclue), 9.714e-07
(L12), 4.109e-07 (L23). Les q·k mesurés sont donc bien les scores réels.

## Résultats exacts

Commande : `python kulisch_attn.py` (dans le dossier ci-dessus), sortie complète dans `run.log`.

```
[MODEL] Qwen/Qwen2.5-0.5B-Instruct  layers=24 hidden=896 q_heads=14 kv_heads=2 head_dim=64
[TEXT] 14 tokens
[FORWARD] logits shape (1, 14, 151936)  finite=True
[CHECK] fsum reference vs Fraction on 27 dots: mismatches = 0
```

### A) o_proj : 37 632 produits de longueur 896 (12 544 par couche)

| Couche | max abs naive f32 | max rel | max abs BLAS f32 | max rel | max abs f64 | max abs sortie réelle du modèle |
|---|---|---|---|---|---|---|
| 0  | 3.427e-07 | 3.004e-03 | 1.341e-07 | 3.267e-03 | 3.469e-18 | 2.006e-07 |
| 12 | 1.721e-06 | 1.410e-03 | 5.358e-07 | 1.364e-03 | 2.776e-17 | 8.935e-07 |
| 23 | 8.266e-06 | 2.196e-03 | 3.030e-06 | 2.431e-03 | 2.220e-16 | 3.524e-06 |

- Naive f32 (somme séquentielle) : **12 544 / 12 544** résultats faux par couche (100 %).
- BLAS f32 (sgemm) : **12 544 / 12 544** faux par couche.
- f64 : 94, 110 et 68 résultats non nuls sur 12 544 (max 2.2e-16), sans erreur relative supérieure à 6.2e-14.
- La sortie réelle de `o_proj` du modèle : 12 544 / 12 544 faux.
- Échelle : max |produit exact| = 0.435 (L0), 1.865 (L12), 12.91 (L23).

### B) scores q·k : 4 410 produits de longueur 64 (1 470 par couche)

| Couche | max abs naive f32 | max rel | max abs BLAS f32 | max rel |
|---|---|---|---|---|
| 0  | 2.049e-03 | 3.767e-07 | 1.223e-03 | 1.545e-07 |
| 12 | 3.305e-05 | 1.408e-04 | 1.017e-05 | 2.848e-05 |
| 23 | 6.239e-05 | 1.745e-05 | 1.450e-05 | 1.063e-05 |

- Naive f32 et BLAS f32 : **1 470 / 1 470** résultats faux par couche.
- Échelle : max |score exact| = 1.239e+04 (L0), 143.05 (L12), 224.99 (L23).

## Verdict

**TRUE** : sur de vraies sorties d'attention d'un vrai forward, l'accumulation exacte (Kulisch) ramène l'erreur
f32 (jusqu'à 8.3e-06 en absolu sur o_proj et 2.0e-03 sur q·k, 100 % des produits faux) à zéro par construction ;
la référence exacte est validée contre `Fraction` (0 désaccord sur 27 produits) et les q·k contre les
probabilités du modèle (≤ 9.5e-06).

## Limites

- Seulement 3 couches sur 24 et un seul texte de 14 tokens ; 41 042 produits mesurés au total.
- Seuls `o_proj` et q·k sont couverts : ni v·p (la vraie multiplication par les probabilités), ni MLP,
  ni `lm_head`, ni les couches norm.
- Le « exact » est calculé en Python (`fsum` de produits fp64), pas par un accumulateur matériel :
  il est équivalent à un Kulisch par construction, vérifié seulement sur un échantillon de 27 produits.
- Les q·k utilisent un RoPE réimplémenté (validé par les probabilités à ~1e-6, pas bit-à-bit).
- Aucun chronométrage : rien n'est dit sur la vitesse d'un accumulateur exact.
