# Portage XL de la boucle de décodage Top7-3Bit

Question : XL (xeno-lang) peut-il accélérer notre décodeur Top7-3Bit par rapport au C
AVX2 écrit à la main ? XL publie 1.36-1.56x sur ses propre kernels bf16 pack/unpack.

Fichiers : `xl/top7_decode.xl` (kernel XL), `xl/driver.c` (parité + chrono contre
`xeno_top7_3bit_decompress_avx2` de `xeno_verify.c`).

## Commande exacte

```
python <xeno-lang>/xlc.py top7_decode.xl -o top7_decode.c
gcc -O3 -mavx2 -mfma -ffast-math -fopenmp-simd -I <xeno-lang>/runtime -c top7_decode.c -o top7_decode.o
gcc -O3 -march=native -ffp-contract=off -fopenmp -Dmain=xeno_verify_main -c xeno_verify.c -o verify.o -lm
gcc -O3 -march=native driver.c verify.o top7_decode.o -o duel.exe -lm
./duel.exe
```

(Flags XL = ceux du bench officiel de xeno-lang ; le C de référence en `-march=native`.)

## Mesuré ici (i7-7660U, 2 cœurs)

Poids synthétiques réalistes (normale, troncature bf16), 2 097 152 poids,
compression 75.18 %, exceptions 2.14 %, LUT top7 = {121 120 119 122 118 117 116} :

```
parity XL vs AVX2: bit-exact
AVX2 hand-written :    8.491 ms |   0.49 GB/s out
XL-generated      :   10.145 ms |   0.41 GB/s out | 0.84x vs AVX2
```

VERDICT TRUE : le C généré par XL est bit-exact avec le décodeur AVX2 de référence.
VERDICT FALSE : il est plus lent (0.84x, soit 16 % de plus), il n'accélère pas ce kernel.

Un run préliminaire avec des poids irréalistes (64.88 % d'exceptions) donnait 0.39x :
XL est surtout pénalisé quand la liste d'exceptions est longue, ce qui est précisément
notre cas réel (2-3 % mais jusqu'à 106 % sur certains tenseurs).

## Pourquoi le 1.56x annoncé ne se transpose pas

Le kernel bf16 pack/unpack de leur bench est régulier (décalages constants, pas de liste
d'exceptions, pas de LUT par index) ; le nôtre a une indirection (LUT 8 bits + exceptions)
que le générateur de code XL ne vectorise pas mieux que le C écrit à la main. Leur comparatif
« vs asm AVX2 » (1.02x sur 3 kernels) était d'ailleurs déjà une simple égalité.

Limites : un seul kernel, une seule taille, machine à 2 cœurs bruitée ; le ratio 0.84x
bougerait de quelques points selon le run, mais pas jusqu'à > 1 de façon crédible.
