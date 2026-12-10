"""One round of the model, in two reference forms.

The state of the model is the output y of each neuron (n,) and the synapse matrix sigma (n, n).
At the start of a run, each y and each synapse is 0. One round changes the state with these
lines. `relu` makes negative numbers 0.

    y_in  = y + relu((token_emb[token] + place_emb[place]) @ encoder)   in a round with a token
    x     = drive + relu(gx @ y_in)
    a     = sigma @ x
    y     = relu(gy @ a) * x
    sigma = sigma + gs * outer(y_in, x)

- The first line reads one token. The input is a sequence of tokens. For a Sudoku, it is the
  digit of each cell, 0 for an empty cell. The round k gets the token of the place k - 1. The
  vector of a token is the sum of two embeddings. The encoder makes neuron activity from it. The
  round adds this activity to the y of the last round. A round after the last token has no first
  line: y_in is y. A model whose `place_emb` has one line gives this line to each token. Such a
  model reads a sequence of any length.
- x is the input of each neuron. `drive` is a constant input. It is 1 for the bias neuron only.
- a is the linear attention. The x of the key neurons is the query. It reads the synapses.
- The new y of a neuron is its x multiplied by its gate. The gate reads the attention.
- The last line is the Hebbian rule. A synapse (v, k) of the graph gs grows by the product of
  the y_in of its value neuron and the x of its key neuron.

The token is added to y and not to x. With all synapses at 0, the attention is 0 and each gate is
closed. An input to x could then never give an output. In the trained model of this repository,
the vector of a token has two roles: x reads it, and the attention uses it as a value. Here y has
the two roles: the next x reads it, and the Hebbian rule stores it as the value of a synapse. Thus
the token goes there.

A run ends when a round with no token changes nothing: not y and not sigma.

`dense_step` does these lines with matrices. `sparse_step` does the same operations on the lists
of edges. It is faster for a large model. All numbers are whole numbers and the sums stay far
below 2**53. Thus the two forms give the same numbers in float64.
"""

import dataclasses

import numpy as np


def checked_clues(model, clues):
    """Return the clues of some puzzles (puzzles, cells) after a check of the digits.

    A line of the result is the token sequence of a puzzle.
    """
    clues = np.asarray(clues)
    if clues.size % model.places:
        raise ValueError(f"A puzzle must have {model.places} cells.")
    clues = clues.reshape(-1, model.places)
    if not clues.size:
        return np.zeros((0, model.places), dtype=np.uint8)
    if not np.issubdtype(clues.dtype, np.integer):
        raise ValueError("A clue must be a whole number.")
    if not 0 <= clues.min() <= clues.max() < model.vocab:
        raise ValueError(f"A clue must be a digit from 0 to {model.vocab - 1}.")
    return clues


def checked_tokens(model, tokens):
    """Return one token sequence (length,) after a check of its tokens and of its length."""
    tokens = np.asarray(tokens).reshape(-1)
    if model.places > 1 and len(tokens) != model.places:
        raise ValueError(f"A run needs {model.places} tokens, one for each place.")
    if not len(tokens):
        return np.zeros(0, dtype=np.uint8)
    if not np.issubdtype(tokens.dtype, np.integer):
        raise ValueError("A token must be a whole number.")
    if not 0 <= tokens.min() <= tokens.max() < model.vocab:
        raise ValueError(f"A token must be a number from 0 to {model.vocab - 1}.")
    return tokens


def encode(model, token, place):
    """Return the neuron activity (n,) that the encoder gives for one token at one place.

    `place` is a line of `place_emb`. `Model.place` gives it for a number in the sequence.
    """
    # The tables can have a narrow kind of whole number. The sum and the product use 64 bits.
    token_line = np.asarray(model.token_emb[int(token)], dtype=np.int64)
    place_line = np.asarray(model.place_emb[int(place)], dtype=np.int64)
    activity = (token_line + place_line) @ np.asarray(model.encoder, dtype=np.int64)
    return np.maximum(activity, 0).astype(np.float64)


def decode(model, y):
    """Return the digit of each cell from the answer neurons, and 0 for a cell with no answer."""
    answer = np.asarray(y)[model.groups["answer"]] > 0
    digits = answer.argmax(axis=1) + 1
    return np.where(answer.sum(axis=1) == 1, digits, 0).astype(np.uint8)


@dataclasses.dataclass
class SparseState:
    y: np.ndarray  # (n,)
    sigma: np.ndarray  # One number for each synapse of gs.
    x: np.ndarray | None = None  # The x of the last round.
    a: np.ndarray | None = None  # The attention of the last round.
    # The tokens of the run and the number of rounds so far. They are not a state of the
    # model. They say which token the next round reads.
    tokens: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    rounds: int = 0


def sparse_start(model, tokens):
    """Return the state before the first round: each y and each synapse is 0."""
    tokens = checked_tokens(model, tokens)
    zeros = np.zeros(model.count, dtype=np.float64)
    return SparseState(zeros, np.zeros(len(model.gs_value), dtype=np.float64), tokens=tokens)


def sparse_step(model, state):
    """Return the state after one round. The round reads the next token, if there is one."""
    n = model.count
    y = state.y
    if state.rounds < len(state.tokens):
        y = y + encode(model, state.tokens[state.rounds], model.place(state.rounds))
    x = model.drive + np.maximum(
        np.bincount(model.gx_target, model.gx_weight * y[model.gx_source], n), 0
    )
    a = np.bincount(model.gs_value, state.sigma * x[model.gs_key], n)
    gate = np.maximum(np.bincount(model.gy_target, model.gy_weight * a[model.gy_value], n), 0)
    sigma = state.sigma + y[model.gs_value] * x[model.gs_key]
    return SparseState(gate * x, sigma, x, a, state.tokens, state.rounds + 1)


def stopped(state, new):
    """Return True if the round from `state` to `new` ends the run.

    This is a round with no token that changes nothing.
    """
    after_reading = state.rounds >= len(state.tokens)
    same = np.array_equal(new.y, state.y) and np.array_equal(new.sigma, state.sigma)
    return bool(after_reading and same)


def dense_matrices(model, device="cpu"):
    """Return the weights of the model as float64 tensors.

    The result has the matrices gx, gy and gs (n, n), the vector `drive`, the two embedding
    tables and the encoder.
    """
    import torch

    def matrix(rows, columns, values):
        result = torch.zeros(model.count, model.count, dtype=torch.float64, device=device)
        result[torch.as_tensor(rows), torch.as_tensor(columns)] = torch.as_tensor(
            values, dtype=torch.float64, device=device
        )
        return result

    def tensor(array):
        return torch.as_tensor(array, dtype=torch.float64, device=device)

    gx = matrix(model.gx_target, model.gx_source, model.gx_weight)
    gy = matrix(model.gy_target, model.gy_value, model.gy_weight)
    gs = matrix(model.gs_value, model.gs_key, np.ones(len(model.gs_value)))
    tables = (tensor(model.token_emb), tensor(model.place_emb), tensor(model.encoder))
    return gx, gy, gs, tensor(model.drive), *tables


def dense_step(matrices, y, sigma, token=None):
    """Return x, the new y and the new sigma after one round.

    `token` is the pair (token, place) that the round reads, or None for a round with no token.
    The place is a line of `place_emb`.
    """
    import torch

    gx, gy, gs, drive, token_emb, place_emb, encoder = matrices
    if token is not None:
        # A whole number of Python names a line of a table. A tensor of bytes would be a mask.
        number, place = int(token[0]), int(token[1])
        y = y + torch.relu((token_emb[number] + place_emb[place]) @ encoder)
    x = drive + torch.relu(gx @ y)
    a = sigma @ x
    new_y = torch.relu(gy @ a) * x
    sigma = sigma + gs * torch.outer(y, x)
    return x, new_y, sigma
