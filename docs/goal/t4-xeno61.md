# XENO #61 sur T4 : llama.cpp XENO-BF16 + streaming `.xnt` + XPv4 (run réel)

Source : `XENO_T4_61_LLAMACPP_XNT_fixed.ipynb` exécuté sur Colab T4 (14.56 GiB, sm_75,
torch 2.14.1+cu130, 2 vCPU), llama.cpp épinglé à `756aea7`, `bahira/xeno` cloné à l'époque
du run. Tous les chiffres ci-dessous sortent des cellules du notebook, aucun n'est estimé.

## Build

CUDA `sm_75`, `llama-bench` construit en **4676.8 s (77.9 min)** - cohérent avec l'estimation
40-90 min sur 2 vCPU. `llama-cli` n'a pas pu être construit à ce commit (la raison exacte
n'est pas dans la sortie conservée) ; le notebook bascule alors sur `llama-bench` seul, donc
la cellule 3b (égalité gloutonne dense vs XPv4) est sautée.

## llama-bench (Qwen2.5-0.5B-Instruct BF16, p512, n128, r3)

| config | pp512 tok/s | tg128 tok/s | lecture |
|---|---:|---:|---|
| stock CPU | 1221.76 | 6.18 | référence CPU |
| XENO-BF16 CPU | 1431.77 | 3.29 | prefill **1.17x**, décodage **0.53x** |
| stock GPU (`-ngl 99`) | 4744.01 | 151.37 | référence T4 |
| XENO-BF16 GPU | 4784.04 | 149.81 | **1.01x / 0.99x** : le hook ne touche pas le chemin GPU |
| XPv4 GPU | SEGFAULT | SEGFAULT | crash dans `llama_context::decode` |

Le hook XENO sur CPU a réellement compressé : 169 tenseurs BF16, 942.16 MiB -> 683.48 MiB
(**72.54 %**, 258.68 MiB économisés), `verify=ON (fails=0)` sur 65 081 `mul_mat`. Le prefilled
est 17 % plus rapide, mais le décodage token par token est presque deux fois plus lent : le
surcoût de décodage par appel dépasse le gain de bande passante quand la matrice est petite.

## Streaming `.xnt` : PASS

290 tenseurs, 942 MiB -> 630 MiB (66.9 %), streamé et rechargé en 9.8 s (**96 MiB/s**),
SHA-256 vérifié, **0 mismatch** sur les 290 tenseurs.

## LM-head exact XPv4 sur GPU : argmax juste, mais 4x plus lent

LM-head 151936 x 896 (519 MB fp32) : argmax dense **2.15 ms**, argmax XPv4 exact **identique**,
avec seulement **1.6 %** des chunks évalués (2374/151936), mais **8.76 ms** - soit **0.245x**
du dense. Le branch-and-bound épargne 98.4 % du travail mais le coût fixe par chunk
(lancements kernel, synchronisations) domine à cette taille.

## Les deux gates qui n'ont pas pu tourner

`decode_rows` et `exact_kv` : `ModuleNotFoundError: No module named 'xeno_py.xeno_inf'` /
`'xeno_py.exact_kv'`. Cause : le notebook met `REPO` sur `sys.path`, mais le paquet est en
réalité à `REPO/xeno_py/xeno_py/` - il faut `sys.path.insert(0, REPO + "/xeno_py")`.

## Verdicts

- Gate (a), streaming `.xnt` sans perte : **PASS**, chiffré.
- Gate (b), LM-head exact GPU : **PASS pour la correction** (argmax identique), **FALSE pour le
  bénéfice** (0.245x du dense).
- Gate (b), KV exact sur vrai KV : **UNVERIFIABLE** dans ce run (mauvais import).
- Hook XENO dans llama.cpp : vraie compression (72.54 %) et vrai gain en prefill (1.17x),
  **perte en décodage** (0.53x) sur CPU ; **neutre** sur GPU (1.01x/0.99x).
- XPv4 CUDA dans llama.cpp : **crash** (segfault) - et l'intégration `xeno_xpv4_cuda.cu` n'existe
  plus dans `bahira/xeno` au HEAD actuel, donc ce chemin n'est pas réparable là où il a crashé.
