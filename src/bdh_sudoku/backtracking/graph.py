"""A graph of neurons whose weights are written by hand.

A `Builder` makes the three graphs of the model from names. `Builder.model` gives the result as a
`Model`. The three graphs are:

- `gx`: the weight `gx[i, j]` goes from the output y of neuron j to the input x of neuron i.
- `gy`: the weight `gy[i, v]` goes from the attention value of neuron v to the gate of neuron i.
- `gs`: the synapse (v, k) is in the graph if the Hebbian rule can change it. Neuron v is its value
  neuron and neuron k is its key neuron.

A weight can be positive (excitatory) or negative (inhibitory). All weights are whole numbers.

A model also has the weights that read the puzzle. The puzzle is a sequence of tokens: the digit
of each cell, 0 for an empty cell. The vector of a token is the sum of two lines: the line of its
digit in `digit_emb` and the line of its cell in `cell_emb`. The matrix `encoder` and a ReLU make
neuron activity from the vector. `Builder.embed` sets the two tables and `Builder.encode` adds
weights to the encoder.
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
    order: int  # The side of a box. A normal Sudoku has the order 3.
    digit_emb: np.ndarray  # The vector of each digit (side + 1, D). The digit 0 is an empty cell.
    cell_emb: np.ndarray  # The vector of each cell (cells, D).
    encoder: np.ndarray  # The weights from the vector of a token to the neurons (D, n).

    @property
    def side(self):
        return self.order * self.order

    @property
    def cells(self):
        return self.side * self.side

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


class Builder:
    """Collects the neurons and the edges of a model."""

    def __init__(self, order):
        self.order = order
        self.count = 0
        self.groups = {}
        self._gx = ([], [], [])
        self._gy = ([], [], [])
        self._gs = ([], [], [])
        self._encoder = ([], [], [])
        # Without `embed`, each token has the vector 0: the model reads its tokens and nothing
        # becomes active.
        side = order * order
        self._digit_emb = np.zeros((side + 1, 1), dtype=np.int64)
        self._cell_emb = np.zeros((side * side, 1), dtype=np.int64)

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

    def embed(self, digit_emb, cell_emb):
        """Set the two tables that give the vector of a token.

        `digit_emb` has one line for each digit from 0 to the side of the grid. `cell_emb` has
        one line for each cell. The lines of the two tables have the same size.
        """
        digit_emb, cell_emb = np.asarray(digit_emb), np.asarray(cell_emb)
        side = self.order * self.order
        for table in (digit_emb, cell_emb):
            if table.ndim != 2 or not np.issubdtype(table.dtype, np.integer):
                raise ValueError("An embedding is a table of whole numbers.")
        if len(digit_emb) != side + 1 or len(cell_emb) != side * side:
            raise ValueError("The tables need one line for each digit and one for each cell.")
        if digit_emb.shape[1] != cell_emb.shape[1] or not digit_emb.shape[1]:
            raise ValueError("The lines of the two tables must have the same size.")
        self._digit_emb = _whole(digit_emb, "A number of an embedding")
        self._cell_emb = _whole(cell_emb, "A number of an embedding")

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
        size = self._digit_emb.shape[1]
        error = "The encoder names a position or a neuron that the model has not."
        positions, targets, weights = _coalesce(*self._encoder, size, count, error)
        encoder = np.zeros((size, self.count), dtype=np.int64)
        encoder[positions, targets] = weights
        tables = (self._digit_emb, self._cell_emb, encoder)
        graphs = (*gx, *gy, gs_value, gs_key)
        return Model(self.count, dict(self.groups), drive, *graphs, self.order, *tables)
