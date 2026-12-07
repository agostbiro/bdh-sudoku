"""This module has the Dragon Hatchling (BDH) model for Sudoku.

The model uses the layers of BDH-GPU from
[The Dragon Hatchling](https://arxiv.org/abs/2509.26507), a paper from Pathway. It is not the exact
BDH-GPU model of the paper. In the paper, a token reads only earlier tokens. In this model, each
cell of a puzzle is one token and reads all other cells. Thus there is no causal mask. The paper's
model keeps a state from token to token. Its matrix `U` rotates or damps this state. This model
keeps no such state. It also has no `U`. `D_x`, `D_y` and `E` are names from the paper. The weights
are:

    name        shape                         use
    digit_emb   (10, D)                       the digit of a cell (0 is an empty cell)
    cell_emb    (81, D)                       the position of a cell
    D_x         (HEADS, D, NEURONS / HEADS)   v -> x
    D_y         (HEADS, D, NEURONS / HEADS)   a -> y
    E           (NEURONS, D)                  y -> the change of v
    readout     (D, 9)                        v -> the logits of the digits 1 to 9

All layers use the same weights. Cell i has the vector v_i. LN is the layer norm, and ReLU is the
rectified linear unit. Each head does the first four operations of a layer:

    x_i = ReLU(v_i D_x)
    rho = sum of x_j^T v_j over all cells j      a sum that the model does not keep
    a_i = x_i rho - (x_i · x_i) v_i              the read from all other cells
    y_i = ReLU(LN(a_i) D_y) * x_i
    v_i = LN(v_i + LN(y_i E))                    with the y_i of all heads

Only the read moves information between cells. The code does not calculate `rho`. It calculates
the sum of (x_i · x_j) v_j over all other cells j. This is the same read.

A step uses each layer one time. After that, it adds the first vectors `v0` and normalizes the sum.
`embed` gives the first vectors. Between the layers and the steps, the model keeps only the current
vectors `v` and the first vectors `v0`. A layer uses only `v`.
"""

import torch
import torch.nn.functional as F
from torch import nn

D = 256  # The size of the vector of a cell.
HEADS = 4
NEURONS = 8192  # The number of neurons of all heads.
LAYER_COUNTS = (1, 2, 4)  # The permitted numbers of layers in each step.


def layer_norm(vectors):
    """Return the layer norm of the last dimension. It has no weights."""
    return F.layer_norm(vectors, vectors.shape[-1:])


class BDH(nn.Module):
    """This model uses 1, 2 or 4 layers in each step.

    To use it, start with `v = v0 = model.embed(puzzles)`. Each step is `v = model.step(v, v0)`.
    After each step, `model.logits(v)` gives the logits. The generator makes the first weights.
    If `dropout` is more than 0, the model uses dropout on y in training mode only. `neurons` is the
    number of neurons of all heads. If it is None, the model has NEURONS neurons.
    """

    def __init__(self, layers, generator, dropout=0.0, neurons=None):
        super().__init__()
        if layers not in LAYER_COUNTS:
            raise ValueError(f"The number of layers must be 1, 2 or 4, and not {layers}.")
        neurons = neurons or NEURONS  # Read NEURONS here. Thus the tests can change it.
        if neurons % HEADS:
            raise ValueError(f"The number of neurons must be a multiple of {HEADS}.")
        self.layers = layers
        self.dropout = dropout  # The dropout of y in training mode. 0 is no dropout.
        self.digit_emb = nn.Parameter(torch.empty(10, D))
        self.cell_emb = nn.Parameter(torch.empty(81, D))
        self.D_x = nn.Parameter(torch.empty(HEADS, D, neurons // HEADS))
        self.D_y = nn.Parameter(torch.empty(HEADS, D, neurons // HEADS))
        self.E = nn.Parameter(torch.empty(neurons, D))
        self.readout = nn.Parameter(torch.empty(D, 9))
        for parameter in self.parameters():
            nn.init.normal_(parameter, std=0.02, generator=generator)

    def embed(self, puzzles):
        """Return the first vectors (n, 81, D) of puzzles (n, 81) with the digits 0 to 9."""
        # On the CPU, `F.embedding` gives the same gradient each time, also with many threads.
        return layer_norm(F.embedding(puzzles.long(), self.digit_emb) + self.cell_emb)

    def layer(self, v):
        """Do one layer on the vectors (n, 81, D)."""
        n = len(v)
        # The head is the first dimension. Thus each product uses one matrix for each head.
        x = F.relu(v.reshape(1, n * 81, D) @ self.D_x).view(HEADS, n, 81, -1)
        own_cell = torch.eye(81, dtype=torch.bool, device=v.device)
        a = (x @ x.mT).masked_fill(own_cell, 0.0) @ v
        y = F.relu(layer_norm(a).view(HEADS, n * 81, D) @ self.D_y).view_as(x) * x
        if self.dropout and self.training:
            # This is the place of the dropout in the code of the BDH paper.
            y = F.dropout(y, self.dropout, training=True)
        # The first NEURONS / HEADS rows of E are for the first head, and so on.
        changes = y.view(HEADS, n * 81, -1) @ self.E.view(HEADS, -1, D)
        return layer_norm(v + layer_norm(changes.sum(0).view_as(v)))

    def step(self, v, v0):
        """Do one step: use each layer one time, add the first vectors and normalize the sum."""
        for _ in range(self.layers):
            v = self.layer(v)
        return layer_norm(v + v0)

    def logits(self, v):
        """Return the logits (n, 81, 9) of the digits 1 to 9."""
        return v @ self.readout
