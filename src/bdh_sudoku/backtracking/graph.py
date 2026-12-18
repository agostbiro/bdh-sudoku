"""A graph of neurons whose weights are written by hand.

A `Builder` makes the three graphs of the model from names. `Builder.model` gives the result as a
`Model`. The three graphs are:

- `gx`: the weight `gx[i, j]` goes from the output y of neuron j to the input x of neuron i.
- `gy`: the weight `gy[i, v]` goes from the attention value of neuron v to the gate of neuron i.
- `gs`: the synapse (v, k) is in the graph if the Hebbian rule can change it. Neuron v is its value
  neuron and neuron k is its key neuron.

A weight can be positive (excitatory) or negative (inhibitory). All weights are whole numbers.

A model also has the weights that read the input. The input is a sequence of tokens. A token is
a number below the size of the vocabulary. For a Sudoku, it is the digit of a cell, 0 for an empty
cell. The vector of a token is the sum of two lines: the line of the token in `token_emb` and the
line of its place in `place_emb`. The matrix `encoder` and a ReLU make neuron activity from the
vector. `Builder.embed` sets the two tables and `Builder.encode` adds weights to the encoder. The
trained model of this project has the same two tables for a Sudoku, with the names `digit_emb`
and `cell_emb`.

`place_emb` decides the length of a sequence:

- With more than one line, a sequence has one token for each line. The Sudoku model is of this
  kind: one line for each cell.
- With one line, each token gets the same line and a sequence can have any length. No token then
  knows its place.
"""

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class Model:
    """The graphs of one model. Each edge array has one entry for each edge."""

    count: int  # The number of neurons, n.
    groups: dict[str, np.ndarray]  # The neuron numbers of each named group.
    drive: np.ndarray  # The constant input to x (n,). It is 1 for the bias neuron only.
    gx_target: np.ndarray
    gx_source: np.ndarray
    gx_weight: np.ndarray
    gy_target: np.ndarray
    gy_value: np.ndarray
    gy_weight: np.ndarray
    gs_value: np.ndarray
    gs_key: np.ndarray
    token_emb: np.ndarray  # The vector of each token of the vocabulary (vocab, D).
    place_emb: np.ndarray  # The vector of each place of a sequence (places, D).
    encoder: np.ndarray  # The weights from the vector of a token to the neurons (D, n).

    @property
    def vocab(self):
        """The number of different tokens."""
        return len(self.token_emb)

    @property
    def places(self):
        """The number of lines of `place_emb`. See the text of the module for its meaning."""
        return len(self.place_emb)

    def place(self, number):
        """Return the line of `place_emb` for the token with this number in the sequence."""
        return min(int(number), self.places - 1)

    def names(self):
        """Return the name of each neuron, for example `cand[3,4]`."""
        names = np.empty(self.count, dtype=object)
        for group, numbers in self.groups.items():
            for position in np.ndindex(numbers.shape):
                inside = ",".join(str(part) for part in position)
                names[numbers[position]] = f"{group}[{inside}]" if inside else group
        return names


def _whole(values, name):
    """Return the values as 64-bit whole numbers. A value that would change is an error."""
    values = np.asarray(values)
    if not values.size:
        return values.astype(np.int64)
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"{name} must be a whole number.")
    if values.dtype == np.uint64 and int(values.max()) >= 2**63:
        raise ValueError(f"{name} must fit into 64 bits.")
    return values.astype(np.int64)


def _coalesce(first, second, weight, rows, columns, error):
    """Add the weights of equal edges and remove the edges with the weight 0.

    An edge is a pair (first, second). `first` must be from 0 to `rows` - 1 and `second` from 0
    to `columns` - 1. If not, the function raises a ValueError with the text `error`.
    """
    empty = np.zeros(0, dtype=np.int64)
    if not first:
        return empty, empty, empty
    first, second, weight = (np.concatenate(parts) for parts in (first, second, weight))
    if not len(first):
        return empty, empty, empty
    if first.min() < 0 or first.max() >= rows or second.min() < 0 or second.max() >= columns:
        raise ValueError(error)
    keys, inverse = np.unique(first * columns + second, return_inverse=True)
    total = np.zeros(len(keys), dtype=np.int64)
    np.add.at(total, inverse, weight)
    # A sum of 64-bit numbers can wrap. Where the sizes of the weights of one edge add up to a
    # large number, the sum is calculated again with Python numbers, which have no overflow.
    sizes = np.bincount(inverse, np.abs(weight.astype(np.float64)))
    for place in np.flatnonzero(sizes >= 2**62):
        exact = sum(int(part) for part in weight[inverse == place])
        if not -(2**63) <= exact < 2**63:
            raise ValueError("The sum of the weights of an edge does not fit into 64 bits.")
    keep = total != 0
    return keys[keep] // columns, keys[keep] % columns, total[keep]


@dataclasses.dataclass(frozen=True, eq=False)
class Sparse:
    """A table of whole numbers (rows, columns) of which most are 0: the place and the value
    of each other number. A large block of weights is such a table: one of the model of 81
    cells has 400 million places and half a million weights. `of` makes one."""

    shape: tuple[int, int]
    rows: np.ndarray
    columns: np.ndarray
    values: np.ndarray

    @classmethod
    def of(cls, shape, rows, columns, values):
        """Return the table of these places and values. `rows`, `columns` and `values` are
        lists of arrays. The values of one place add up, and a place with the sum 0 is not
        in the table. A place outside the table is a `ValueError`. So is a table with 2**63
        places or more: the number of a place must fit into 64 bits."""
        shape = (int(shape[0]), int(shape[1]))
        if min(shape) < 0 or shape[0] * shape[1] >= 2**63:
            raise ValueError("A table has from 0 to 2**63 - 1 places.")
        # 64-bit places: the number of a place in a large table does not fit into 32 bits.
        rows = [_whole(part, "A place of a weight") for part in rows]
        columns = [_whole(part, "A place of a weight") for part in columns]
        values = [_whole(part, "A weight") for part in values]
        error = "A weight has a place outside its table."
        return cls(shape, *_coalesce(rows, columns, values, *shape, error))

    def dense(self):
        """Return the table with each of its numbers."""
        table = np.zeros(self.shape, dtype=np.int64)
        table[self.rows, self.columns] = self.values
        return table

    def times(self, outputs):
        """Return the sum of each row for the outputs (columns,) of the sources: the product
        of the table and the outputs, which are whole numbers. The sums are 64-bit numbers:
        a sum that does not fit into 64 bits is a `ValueError`."""
        outputs = _whole(outputs, "An output")
        if outputs.shape != (self.shape[1],):
            raise ValueError("The outputs are one number for each column of the table.")
        total = np.zeros(self.shape[0], dtype=np.int64)
        if len(self.rows):
            # The places are in the order of their rows (`_coalesce`).
            first = np.flatnonzero(np.diff(self.rows, prepend=-1))
            given = outputs[self.columns]
            total[self.rows[first]] = np.add.reduceat(self.values * given, first)
            # A product or a sum of 64-bit numbers can wrap. The wrapped sum of a row is
            # right if the sum itself fits into 64 bits. Where the sizes of the products of
            # a row add up to a large number, the sum is calculated again with Python
            # numbers, which have no overflow.
            sizes = np.abs(self.values.astype(np.float64)) * np.abs(given.astype(np.float64))
            large = np.flatnonzero(np.add.reduceat(sizes, first) >= 2**62)
            ends = np.append(first[1:], len(self.rows))
            for start, end in zip(first[large].tolist(), ends[large].tolist(), strict=True):
                pairs = zip(self.values[start:end].tolist(), given[start:end].tolist())
                if not -(2**63) <= sum(weight * output for weight, output in pairs) < 2**63:
                    raise ValueError("The sum of a row of the table does not fit into 64 bits.")
        return total


class Builder:
    """Collects the neurons and the edges of a model."""

    def __init__(self, vocab, places):
        """`vocab` is the number of different tokens. `places` is the length of a sequence, or 1
        for a model that reads a sequence of any length."""
        if vocab < 1 or places < 1:
            raise ValueError("A model needs 1 or more tokens and 1 or more places.")
        self.vocab = vocab
        self.places = places
        self.count = 0
        self.groups = {}
        self._gx = ([], [], [])
        self._gy = ([], [], [])
        self._gs = ([], [], [])
        self._encoder = ([], [], [])
        # Without `embed`, each token has the vector 0: the model reads its tokens and nothing
        # becomes active.
        self._token_emb = np.zeros((vocab, 1), dtype=np.int64)
        self._place_emb = np.zeros((places, 1), dtype=np.int64)

    def neurons(self, name, *shape):
        """Make a group of new neurons with the shape and return their numbers."""
        if name in self.groups:
            raise ValueError(f"The group {name} is already in the graph.")
        size = int(np.prod(shape, dtype=np.int64))
        numbers = np.arange(self.count, self.count + size).reshape(shape)
        self.count += size
        self.groups[name] = numbers
        return numbers

    @staticmethod
    def _add(lists, first, second, weight):
        first, second = _whole(first, "An index of an edge"), _whole(second, "An index of an edge")
        first, second, weight = np.broadcast_arrays(first, second, _whole(weight, "A weight"))
        for parts, array in zip(lists, (first, second, weight), strict=True):
            parts.append(array.ravel())

    def excite(self, targets, sources, weight=1):
        """Add `weight` to gx[target, source]. The three arguments broadcast together."""
        self._add(self._gx, targets, sources, weight)

    def excite_matrix(self, targets, sources, weights):
        """Add the matrix `weights` (targets, sources) to gx. The groups are flattened."""
        targets, sources, weights = np.ravel(targets), np.ravel(sources), np.asarray(weights)
        if weights.shape != (len(targets), len(sources)):
            raise ValueError("The matrix must have one line for each target neuron.")
        # Only the entries that are not 0 become edges.
        rows, columns = np.nonzero(weights)
        self.excite(targets[rows], sources[columns], weights[rows, columns])

    def gate(self, targets, values, weight=1):
        """Add `weight` to gy[target, value]. The three arguments broadcast together."""
        self._add(self._gy, targets, values, weight)

    def synapses(self, values, keys):
        """Put the synapses (value, key) into gs. The two arguments broadcast together."""
        self._add(self._gs, values, keys, 1)

    def embed(self, token_emb, place_emb):
        """Set the two tables that give the vector of a token.

        `token_emb` has one line for each token of the vocabulary. `place_emb` has one line for
        each place. The lines of the two tables have the same size.
        """
        token_emb, place_emb = np.asarray(token_emb), np.asarray(place_emb)
        for table in (token_emb, place_emb):
            if table.ndim != 2 or not np.issubdtype(table.dtype, np.integer):
                raise ValueError("An embedding is a table of whole numbers.")
        if len(token_emb) != self.vocab or len(place_emb) != self.places:
            raise ValueError("The tables need one line for each token and one for each place.")
        if token_emb.shape[1] != place_emb.shape[1] or not token_emb.shape[1]:
            raise ValueError("The lines of the two tables must have the same size.")
        self._token_emb = _whole(token_emb, "A number of an embedding")
        self._place_emb = _whole(place_emb, "A number of an embedding")

    def encode(self, targets, positions, weight=1):
        """Add `weight` to encoder[position, target]. The three arguments broadcast together.

        A position is a place in the vector of a token.
        """
        self._add(self._encoder, positions, targets, weight)

    def model(self, bias):
        """Return the finished model. `bias` is the neuron that gets the constant input 1."""
        drive = np.zeros(self.count, dtype=np.int64)
        drive[bias] = 1
        count = self.count
        error = "An edge names a neuron that the model has not."
        gx = _coalesce(*self._gx, count, count, error)
        gy = _coalesce(*self._gy, count, count, error)
        gs_value, gs_key, _ = _coalesce(*self._gs, count, count, error)
        size = self._token_emb.shape[1]
        error = "The encoder names a position or a neuron that the model has not."
        positions, targets, weights = _coalesce(*self._encoder, size, count, error)
        encoder = np.zeros((size, self.count), dtype=np.int64)
        encoder[positions, targets] = weights
        tables = (self._token_emb, self._place_emb, encoder)
        graphs = (*gx, *gy, gs_value, gs_key)
        return Model(self.count, dict(self.groups), drive, *graphs, *tables)
