# Calculation match

The scores of this project save the answers at the calculation match. This is the largest number of
layer passes of the BDH model that fits in the counted multiply-adds of TRM-MLP for one answer.
TRM-MLP is the Tiny Recursive Model with a multilayer perceptron (MLP). Notebook 2 gives each
number of passes as a multiple of the TRM-MLP count.

## Counted operations

The count has only the multiply-adds of matrix products. A product of an `a × b` matrix and a
`b × c` matrix has `a · b · c` multiply-adds. The count does not include the norms, the activation
functions, the embeddings, the output layer, the additions or the elementwise products.

## TRM-MLP

The source is the code of
[SamsungSAILMontreal/TinyRecursiveModels](https://github.com/SamsungSAILMontreal/TinyRecursiveModels),
commit `c01103738605ba39d1430519b1ee0c62f4c707f8`. Its settings for Sudoku are:

| Setting | Value |
| --- | --- |
| Hidden size | 512 |
| Heads | 8 |
| L layers | 2 |
| H cycles | 3 |
| L cycles | 6 |
| Largest number of halt steps | 16 |
| Expansion | 4 |
| Positions of the puzzle embedding (`puzzle_emb_len`) | 16 |
| Cells | 81 |
| Vocabulary | 11 |
| TRM-MLP only | `mlp_t=True`, `pos_encodings=none` |

A pass is one use of one of the 2 L layers. Each H cycle uses the L layers 6 times for the low
level and one time for the high level. Thus one answer has 16 × 3 × 7 × 2 = 672 passes.

Each L layer of TRM-MLP has two SwiGLU MLPs. One MLP mixes the 97 positions (81 cells and 16
positions of the puzzle embedding), for each of the 512 channels. The other MLP mixes the 512
channels, for each of the 97 positions. The code rounds the size inside a SwiGLU MLP up to a
multiple of 256:

| Part | Inside size | Multiply-adds |
| --- | --- | --- |
| MLP of the positions | 512 (from 4 · 97 · 2 / 3) | 512 · (97 · 1,024 + 512 · 97) = 76,283,904 |
| MLP of the channels | 1,536 (from 4 · 512 · 2 / 3) | 97 · (512 · 3,072 + 1,536 · 512) = 228,851,712 |
| One pass | | 305,135,616 |
| One answer (672 passes) | | 205,051,133,952 |

## BDH

One layer of the BDH model has these matrix products, with `n` neurons, 81 cells and the vector
size 256:

| Product | Multiply-adds |
| --- | --- |
| `x = ReLU(v D_x)` | 81 · 256 · `n` |
| `x xᵀ` for all heads | 81² · `n` |
| `(x xᵀ) v` for the 4 heads | 4 · 81² · 256 |
| `y = ReLU(LN(a) D_y) * x` | 81 · 256 · `n` |
| `y E` | 81 · 256 · `n` |

Thus one layer pass has `m(n) = 3 · 81 · 256 · n + 81² · n + 4 · 81² · 256` multiply-adds. With
8,192 neurons, `m` is 570,074,112. A step uses each layer one time, and a score saves the answers
only after complete steps. Thus the calculation match is `layers · floor(205,051,133,952 /
(layers · 570,074,112))`:

| Layers | Calculation match |
| --- | --- |
| 1 | 359 passes |
| 2 | 358 passes |
| 4 | 356 passes |

At 4,096 passes, the BDH model uses 11.4 times the TRM-MLP count. At equal passes, the three layer
counts have the same count. `bdh_sudoku.score.saved_passes` and `bdh_sudoku.report.multiply_adds`
use these numbers.
