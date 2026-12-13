# Codec extra 2 : whisper-small / NLI MiniLM / DistilBERT SST-2 / Qwen2 vs Qwen2.5

Run du 2026-12-13 sur `C:\Users\Yuri\Documents\xeno-u`, Windows, i7-7660U (2 cœurs / 4 threads, pas de GPU),
Python avec torch 2.9.1+cpu, safetensors et numpy 2.2.6. Liaison utilisée : `xeno_py.xeno_py`
(`compress_bf16` / `decompress_bf16`) depuis la copie du dépôt T4
`C:\Users\Yuri\AppData\Local\Temp\opencode\xeno-2765`. Les scripts et journaux sont dans
`C:\Users\Yuri\AppData\Local\Temp\opencode\codecextra2\`. Rien n'a été téléchargé ; aucun autre fichier du dépôt
n'a été modifié.

## Méthode

- Chaque modèle est lu depuis le cache HF local (`snapshots/*/model.safetensors`, liens vers `blobs/`).
- Le tenseur est converti en BF16 (`to(torch.bfloat16)`, sans effet pour Qwen déjà en BF16), aplati puis
  vu en `uint16`, conformément à l'API du codec.
- `p, o = compress_bf16(w)` puis `back = decompress_bf16(p, o, w.size)` ; parité = `np.array_equal(back, w)`.
- Ratio = `100 * (len(p) + len(o)) / (2 * nombre_de_poids)` : taille compressée en pourcentage du BF16.
  Au-dessus de 100 % le codec produit plus que du BF16 brut.

## Tableau des tenseurs mesurés

| Modèle | Tenseur | Forme | Poids | Payload (o) | Exceptions (o) | Ratio % BF16 | Parité |
|---|---|---|---|---|---|---|---|
| nli-MiniLM2-L6-H768 | `roberta.embeddings.word_embeddings.weight` | (50265, 768) | 38 603 520 | 51 204 683 | 18 856 | 66.35 % | exacte |
| nli-MiniLM2-L6-H768 | `roberta.encoder.layer.0.intermediate.dense.weight` | (3072, 768) | 2 359 296 | 3 169 373 | 1 152 | 67.19 % | exacte |
| nli-MiniLM2-L6-H768 | `roberta.encoder.layer.0.output.dense.weight` | (768, 3072) | 2 359 296 | 3 172 927 | 1 152 | 67.27 % | exacte |
| distilbert SST-2 | `distilbert.embeddings.word_embeddings.weight` | (30522, 768) | 23 440 896 | 30 694 154 | 11 448 | 65.50 % | exacte |
| distilbert SST-2 | `distilbert.transformer.layer.0.ffn.lin1.weight` | (3072, 768) | 2 359 296 | 3 133 797 | 1 152 | 66.44 % | exacte |
| distilbert SST-2 | `distilbert.transformer.layer.0.ffn.lin2.weight` | (768, 3072) | 2 359 296 | 3 141 393 | 1 152 | 66.60 % | exacte |
| distilbert SST-2 | `pre_classifier.weight` | (768, 768) | 589 824 | 781 092 | 288 | 66.24 % | exacte |
| distilbert SST-2 | `pre_classifier.bias` | (768,) | 768 | 17 279 | 8 | 1125.46 % | exacte |
| distilbert SST-2 | `classifier.weight` | (2, 768) | 1 536 | 17 879 | 8 | 582.26 % | exacte |
| distilbert SST-2 | `classifier.bias` | (2,) | 2 | 16 482 | 8 | 412 250.00 % | exacte |
| Qwen2-0.5B-Instruct | `model.embed_tokens.weight` | (151936, 896) | 136 134 656 | 180 684 818 | 66 472 | 66.39 % | exacte |
| Qwen2.5-0.5B-Instruct | `model.embed_tokens.weight` | (151936, 896) | 136 134 656 | 180 757 976 | 66 472 | 66.41 % | exacte |
| Qwen2-0.5B-Instruct | `model.layers.0.self_attn.q_proj.weight` | (896, 896) | 802 816 | 1 084 814 | 392 | 67.59 % | exacte |
| Qwen2.5-0.5B-Instruct | `model.layers.0.self_attn.q_proj.weight` | (896, 896) | 802 816 | 1 087 956 | 392 | 67.78 % | exacte |
| whisper-small (CT2 fp16) | `decoder/embeddings/weight` | (51865, 768) | 39 832 320 | 52 793 648 | 19 456 | 66.29 % | exacte |
| whisper-small (CT2 fp16) | `decoder/layer_0/ffn/linear_0/weight` | (3072, 768) | 2 359 296 | 3 149 988 | 1 152 | 66.78 % | exacte |
| whisper-small (CT2 fp16) | `decoder/layer_0/attention/linear_1/weight` | (1536, 768) | 1 179 648 | 1 568 371 | 576 | 66.50 % | exacte |
| whisper-small (CT2 fp16) | `encoder/conv1/weight` | (768, 80, 3) | 184 320 | 271 820 | 96 | 73.76 % | exacte |

Comparaison directe (même nom de tenseur, les deux modèles) :

- `model.embed_tokens.weight` : Qwen2 = **66.39 %**, Qwen2.5 = **66.41 %** (écart +0.03 point).
- `model.layers.0.self_attn.q_proj.weight` : Qwen2 = **67.59 %**, Qwen2.5 = **67.78 %** (écart +0.20 point).

Les deux générations sont quasi indiscernables par le codec ; le même nombre d'exceptions (66 472 et 392)
est trouvé des deux côtés.

Remarque : les petites têtes dépassent 100 % à cause de l'en-tête fixe (8 octets) et de la queue toujours
codée en exception ; ce n'est pas un défaut de compression sur ces 2 à 768 poids.

## Modèles absents ou non mesurables

- Aucun modèle absent : les cinq familles demandées sont présentes et mesurées, y compris
  whisper-small. Correction après revue : whisper-small est stocké en CTranslate2 `model.bin`
  (fp16), sans safetensors, mais ce format a déjà été parsé à la main dans ce projet
  (`docs/goal/whisper-check.md`) - le paquet `ctranslate2` n'est pas nécessaire. J'ai réutilisé
  les dumps f32 existants et converti en BF16 pour le codec (4 tenseurs, tableau ci-dessus,
  parité exacte, 66.29-73.76 %). Rien n'a été installé ni téléchargé.

## Commandes exécutées

```powershell
# inventaire du cache HF (lecture seule)
Get-ChildItem -Recurse -File "$env:USERPROFILE\.cache\huggingface\hub\models--Systran--faster-whisper-small"

# mesures (répertoire : C:\Users\Yuri\AppData\Local\Temp\opencode\codecextra2)
python whisper_small.py      # -> SKIP (CTranslate2, ctranslate2 absent)
python whisper_from_dumps.py # -> 4 tenseurs whisper, depuis les dumps f32 de whispercheck/
python nli_minilm.py         # log : nli_minilm.log
python distilbert_sst2.py    # log : distilbert_sst2.log
python qwen_compare.py       # log : qwen_compare.log
```

## Limites

Whisper-small a été mesuré sur 4 tenseurs seulement (dumps f32 existants), pas sur les 395.
Les tenseurs sont convertis en BF16 avant le codec (Qwen est déjà en BF16 ; MiniLM et DistilBERT sont
stockés en fp32, whisper en fp16), donc le ratio décrit le codec sur des poids BF16, pas sur les valeurs
d'origine, et la parité est exacte par rapport à l'entrée BF16, pas au fp32 initial. Seuls les 3 plus
gros tenseurs (et les têtes de classification) de chaque modèle ont été mesurés, pas le modèle complet ;
aucun débit ni temps d'exécution n'a été relevé ; un seul thread CPU (pas de GPU), résultats
spécifiques à cette machine.
