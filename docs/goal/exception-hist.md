# Histogramme des exceptions par architecture (item #34)

Machine : Windows, PowerShell, i7-7660U (2 coeurs), sans GPU, 16 Go de RAM.
Codec : binding Python `xeno_py` (paquet `xeno-2765`), `xp.compress_bf16(w_uint16)` ->
`(payload, offsets)` (mode 3 = v7e4, 4 range-coders entrelaces, voir `xeno_cross.h`).
Tous les chiffres de ce document viennent d'un run effectue pour ce document ; scripts, logs et
`results.json` sont dans `C:\Users\Yuri\AppData\Local\Temp\opencode\exc-hist\`
(`item34.py`, `item34_followup.py`, `inspect_models.py`). Aucun telechargement, aucune commande git.

## Methode

- Le nombre d'exceptions n'est pas deduit de la taille du payload : chaque bloc du payload est
  parse. Un bloc commence par `[u8 mode][3 octets][u32 total]`, puis un en-tete dont les champs
  `n_exc` et `exc_off` sont explicites (`xeno_cross.h` : `XenoV7Hdr` en mode 0, `XenoV7EHdr` en
  mode 1, `XenoV7E4Hdr` en mode 3, pas d'en-tete en mode 2 = raw). Les octets d'exceptions d'un
  bloc valent `taille_du_champ_payload - exc_off`, et chaque `XenoV7Exc` pese 3 octets
  (`uint16 idx` + `uint8 exp_val`, struct packed) : le rapport `octets / n_exc` est verifie a 3.000
  sur tous les tensors mesures.
- Le mode retenu par bloc est lu dans l'octet `mode` du bloc : c'est l'empreinte de l'architecture
  (`v7` = 0, `v7e` = 1, `raw` = 2, `v7e4` = 3).
- La fraction `exc / poids` est calculee sur le nombre de poids **bourres** au multiple de 16 384
  (le codec complete le tensor a des blocs entiers), pour que les petits tensors ne soient pas
  artificiellement favorises.
- Contre-verification (comme `item16_xcheck.py`) : pour un tensor par modele, le nombre
  d'exceptions est recalcule independamment depuis les poids bruts. Une exception est un code
  d'exposant `(w >> 7) & 0xFF` absent des 15 entrees utiles de `lut16` de l'en-tete du bloc
  (`xeno_v7_enc_blk`). Le roundtrip (`compress` puis `decompress` puis comparaison) est verifie
  sur chaque tensor et doit etre exact.
- Qwen2.5-0.5B-Instruct est en BF16 natif ; les trois autres modeles du cache (Jeeves-Small-95M,
  nli-MiniLM2-L6-H768, distilbert SST-2) sont stockes en F32 et sont convertis en bf16 par
  troncature (16 bits de mantisse jetes) avant compression. Le dump BitNet `embed_tokens.f32` est
  traite de la meme facon.
- Tensors comparables par architecture : embed, une projection d'attention (couche 0), une
  projection MLP (couche 0), une norme (couche 0).

## Tableau : architecture -> tensor -> exc / poids -> modes

| architecture | tensor | poids | ratio % | exceptions | exc / poids | octets exc / poids | modes par bloc |
|---|---|---:|---:|---:|---:|---:|---|
| Qwen2.5-0.5B-Instruct (Qwen2) | `model.embed_tokens.weight` | 136 134 656 | 66.39 | 27 924 | 0.000205 | 0.000615 | v7e4 x8309 |
| | `layers.0.self_attn.q_proj.weight` | 802 816 | 67.76 | 614 | 0.000765 | 0.002294 | v7e4 x49 |
| | `layers.0.mlp.gate_proj.weight` | 4 358 144 | 66.57 | 1 060 | 0.000243 | 0.000730 | v7e4 x266 |
| | `layers.0.input_layernorm.weight` | 896 | 964.79 | 0 | 0 | 0 | v7e4 x1 |
| Jeeves-Small-95M (Jeeves, custom) | `tok_emb.weight` | 18 432 000 | 66.36 | 5 820 | 0.000316 | 0.000947 | v7e4 x1125 |
| | `early_layers.0.attention.q_proj.weight` | 331 776 | 70.87 | 157 | 0.000456 | 0.001369 | v7e4 x20, raw x1 |
| | `early_layers.0.ffn.gate_proj.weight` | 884 736 | 66.20 | 127 | 0.000144 | 0.000431 | v7e4 x54 |
| | `early_layers.0.attn_norm.weight` | 576 | 1477.17 | 0 | 0 | 0 | v7e4 x1 |
| nli-MiniLM2-L6-H768 (RoBERTa) | `roberta.embeddings.word_embeddings.weight` | 38 603 520 | 66.32 | 7 916 | 0.000205 | 0.000615 | v7e4 x2356, raw x1 |
| | `roberta.encoder.layer.0.attention.self.query.weight` | 589 824 | 66.58 | 169 | 0.000287 | 0.000860 | v7e4 x36 |
| | `roberta.encoder.layer.0.intermediate.dense.weight` | 2 359 296 | 67.17 | 721 | 0.000306 | 0.000917 | v7e4 x144 |
| | `roberta.encoder.layer.0.attention.output.LayerNorm.weight` | 768 | 1116.80 | 0 | 0 | 0 | v7e4 x1 |
| distilbert-sst-2 (DistilBERT) | `distilbert.embeddings.word_embeddings.weight` | 23 440 896 | 65.47 | 4 056 | 0.000173 | 0.000519 | v7e4 x1430, raw x1 |
| | `distilbert.transformer.layer.0.attention.q_lin.weight` | 589 824 | 66.40 | 147 | 0.000249 | 0.000748 | v7e4 x36 |
| | `distilbert.transformer.layer.0.ffn.lin1.weight` | 2 359 296 | 66.41 | 404 | 0.000171 | 0.000514 | v7e4 x144 |
| | `distilbert.transformer.layer.0.sa_layer_norm.weight` | 768 | 1109.70 | 0 | 0 | 0 | v7e4 x1 |
| BitNet-b1.58-2B-4T (embed f32) | `embed_tokens.f32` -> bf16 | 328 335 360 | 66.67 | 97 323 | 0.000296 | 0.000889 | v7e4 x20040 |

Rappel : `ratio % = 100 * len(payload) / (2 * nombre_de_poids)`. Pour les normes, un tensor de
576 a 896 poids est complete a un bloc de 16 384, d'ou un ratio superieur a 100 % (voir la section
limites).

## Contre-verifications

| modele / tensor | n_exc (en-tete) | recalcule depuis les poids | identique | roundtrip exact |
|---|---:|---:|:--:|:--:|
| Qwen embed | 27 924 | 27 924 | oui | oui |
| Jeeves embed | 5 820 | 5 820 | oui | oui |
| RoBERTa embed | 7 916 | 7 916 | oui | oui |
| DistilBERT embed | 4 056 | 4 056 | oui | oui |
| BitNet embed | 97 323 | 97 323 | oui | oui |

Tous les autres tensors du tableau ont aussi roundtrip exact ; pour les normes, la comparaison
porte sur le tensor bourre a 16 384 (`item34_followup.log`), et elle est exacte pour les 4 modeles.
Le recalcul independant n'a pas ete fait sur les projections (seulement sur l'embed de chaque
modele), mais le rapport constant de 3.000 octets par exception confirme la coherence interne.

## Ce qui differe entre les architectures

- **Taux d'exceptions** : l'ordre de grandeur est le meme partout, entre 0.00014 et 0.00077
  exception par poids (soit 0.014 % a 0.077 %). Les projections d'attention sont les tensors les
  plus « exceptionnels » (Qwen q_proj 0.000765, Jeeves q_proj 0.000456), les embeddings les plus
  lisses (0.00017 a 0.00032), les projections MLP sont intermediaires (0.00014 a 0.00031).
- **Normes** : 0 exception sur les 4 architectures (et sur Qwen, comme en #16). Ce sont de petits
  tensors a valeurs positives et regulieres, tous les codes d'exposant rentrent dans les 15 entrees de `lut16`.
- **Modes** : le mode par bloc est presque toujours `v7e4` (mode 3), aucune exception a cette
  regle. `v7` et `v7e` n'apparaissent **jamais** ; `raw` (mode 2) apparait exactement une fois,
  sur un seul bloc, pour l'embed de RoBERTa, de DistilBERT et sur un bloc de q_proj de Jeeves
  (probablement un bloc de zeros ou de valeurs degenerees, non investigate plus loin). Le
  « fingerprint » d'architecture n'existe donc pas aux modes : toutes les architectures donnent
  le meme mode, et la difference se lit seulement dans le taux d'exceptions et le ratio.
- **Ratio** : les embeddings et projections tournent autour de 65.5-67.8 % pour toutes les
  architectures, avec une legere variation (DistilBERT embed 65.47 %, Qwen q_proj 67.76 %, Jeeves
  q_proj 70.87 %). BitNet (poids ternaires -1/0/+1 stockes en f32) donne 66.67 %.

## Limites

- Un seul tensor par categorie (couche 0) : la variation entre couches existe (jusqu'a 1.3 point de
  ratio sur les 24 couches de Qwen, voir #15) et n'est pas mesuree ici par architecture.
- Les modeles Jeeves, RoBERTa et DistilBERT sont stockes en F32 : la conversion en bf16 est une
  troncature (16 bits de mantisse jetes), pas l'arrondi round-to-nearest-even du codec. Pour le dump
  BitNet, troncature et arrondi RNE donnent exactement les memes mots bf16
  (`item34_followup.log`), donc l'effet est negligeable, mais il n'a ete verifie que sur ce dump :
  les exceptions mesurees sur les 3 modeles F32 pourraient differer de quelques unites avec des
  poids bf16 natifs.
- Le dump BitNet est un embedding seul (pas de projections ni de norme) et provient d'un f32
  exporte, pas du safetensors original : il n'est pas comparable aux autres tensors de bout en bout,
  seulement en ordre de grandeur.
- Le comptage repose sur les champs d'en-tete pour la plupart des tensors ; le recalcul depuis les
  poids n'a ete fait que sur 5 tensors (un embed par modele). Les modes `v7e` ne sont pas couverts
  par le recalcul (aucun bloc `v7e` n'apparait dans ce run de toute facon).
- Les ratios des normes (>1000 %) ne mesurent pas le codec mais le bourrage a 16 384 poids (voir
  #17) ; ils ne sont pas comparables aux ratios des gros tensors.
- Les temps de compression (0.03-7.4 s selon la taille) sont des mesures a un seul run sur 2
  coeurs, pas une statistique.
