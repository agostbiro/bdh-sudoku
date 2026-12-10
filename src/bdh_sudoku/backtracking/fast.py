"""The fast kernel in C and the function that solves puzzles with it.

The C code is in `kernel.c`. The module compiles it with `gcc` when a process first needs it. The
C code does the same round as `kernel.py` and gives the same numbers. `FastKernel.checksums` and
`reference_checksums` let a test compare the two, round by round.

A run gets a sequence of tokens, one token in each round. It has no limit of rounds if the
caller gives none. It ends when a round with no token changes nothing.
"""

import ctypes
import dataclasses
import functools
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from bdh_sudoku.backtracking import kernel

SOURCE = Path(__file__).with_name("kernel.c")

_POINTERS = (
    "xs_ptr xs_target xs_weight ys_ptr ys_target ys_weight sk_ptr sk_value sv_ptr sv_key sv_pos"
).split()
_READ_POINTERS = "in_ptr in_neuron in_value".split()


class _Graph(ctypes.Structure):
    _fields_ = (
        [("n", ctypes.c_int32), ("bias", ctypes.c_int32)]
        + [(name, ctypes.POINTER(ctypes.c_int32)) for name in _POINTERS]
        + [("places", ctypes.c_int32), ("vocab", ctypes.c_int32)]
        + [(name, ctypes.POINTER(ctypes.c_int32)) for name in _READ_POINTERS]
    )


@functools.cache
def _library():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "kernel.so"
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-o", path, SOURCE], check=True)
        library = ctypes.CDLL(str(path))

    def array(dtype, ndim=1):
        return np.ctypeslib.ndpointer(dtype, ndim=ndim, flags="C_CONTIGUOUS")

    graph = ctypes.POINTER(_Graph)
    int32, int64 = array(np.int32), array(np.int64)
    count, size = ctypes.c_int64, ctypes.c_int32
    table = array(np.int64, 2)
    tokens = array(np.uint8)
    library.bdh_run.argtypes = [graph, count, array(np.uint8, 2), count, int64, count]
    library.bdh_run.argtypes += [size, int32, size, int32, size, int64, table]
    library.bdh_run.argtypes += [array(np.uint8, 2), table]
    library.bdh_trace.argtypes = [graph, tokens, count, count, array(np.uint64, 2)]
    library.bdh_record.argtypes = [graph, tokens, count, count, size, int32, size, int64, int32]
    library.bdh_record.argtypes += [size, table, table]
    library.bdh_firings.argtypes = [graph, tokens, count, count, size, int32, size, count]
    library.bdh_firings.argtypes += [table, ctypes.POINTER(ctypes.c_int64)]
    functions = (library.bdh_run, library.bdh_trace, library.bdh_record, library.bdh_firings)
    for function in functions:
        function.restype = ctypes.c_int
    return library


def _check(status):
    """Raise the error of a status of `kernel.c`."""
    if status == 1:
        raise MemoryError("The C kernel has no memory for the state of a run.")
    if status == 2:
        raise OverflowError("A number of the run does not fit into 64 bits.")
    if status:
        raise RuntimeError(f"The C kernel returned the unknown status {status}.")


def _grouped(keys, count):
    """Return the stable order that groups the entries by key, and the start of each group."""
    order = np.argsort(keys, kind="stable")
    starts = np.zeros(count + 1, dtype=np.int32)
    np.cumsum(np.bincount(keys, minlength=count), out=starts[1:])
    return order, starts


def _mix(count):
    """Return the multiplier of each position in a checksum. `kernel.c` has the same function."""
    with np.errstate(over="ignore"):
        z = np.arange(count, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


@dataclasses.dataclass(frozen=True)
class Runs:
    """The result of the runs of some token sequences. The arrays have one line for each run."""

    rounds: np.ndarray  # The first round with no token that did not change the state, or -1.
    watched: np.ndarray  # For each watched neuron, the number of rounds with an output.
    active: np.ndarray  # For each read neuron, True if it has an output at the end.
    x_active: np.ndarray  # The sum, on the rounds, of the number of neurons with x > 0.
    y_active: np.ndarray  # The same for y.
    max_sigma: np.ndarray  # The largest synapse.
    x_peak: np.ndarray  # The largest number of neurons with x > 0 in one round.
    y_peak: np.ndarray  # The same for y.
    wipes: np.ndarray  # The number of times that the run set each y to 0.


class FastKernel:
    """The graphs of a model in the form that `kernel.c` reads."""

    def __init__(self, model):
        n = model.count
        # A list of the C kernel can hold three entries for each neuron, and its counter has 32
        # bits.
        if not 1 <= n < 2**29:
            raise ValueError("The C kernel needs a model with 1 to 2**29 - 1 neurons.")
        # The place of the 1 in `drive` becomes the number of the bias neuron in C. Thus `drive`
        # must have exactly one number for each neuron.
        if np.shape(model.drive) != (n,):
            raise ValueError("The constant input must have one number for each neuron.")
        if (model.drive == 1).sum() != 1 or (model.drive != 0).sum() != 1:
            raise ValueError("The C kernel needs exactly one neuron with the constant input 1.")
        ends = (model.gx_target, model.gx_source, model.gy_target, model.gy_value)
        for numbers in (*ends, model.gs_value, model.gs_key):
            if len(numbers) >= 2**31:
                raise ValueError("The C kernel needs less than 2**31 edges in a graph.")
            if len(numbers) and not 0 <= numbers.min() <= numbers.max() < n:
                raise ValueError("An edge of the model has a neuron that is not in the model.")
        for numbers in (*ends, model.gs_value, model.gs_key, model.gx_weight, model.gy_weight):
            # C gets whole numbers. A weight such as 2.5 would lose its fraction on the way.
            if not np.issubdtype(np.asarray(numbers).dtype, np.integer):
                raise ValueError("The C kernel needs whole numbers for the edges and the weights.")
        for weights in (model.gx_weight, model.gy_weight):
            # The check is on the smallest and the largest weight, not on absolute values: the
            # absolute value of the most negative 64-bit number does not fit into 64 bits.
            if len(weights) and not -(2**31) <= weights.min() <= weights.max() < 2**31:
                raise ValueError("The C kernel needs weights that fit into 32 bits.")
        self.model = model
        # The sizes that C gets. The checks of the tokens use these numbers and not the tables
        # of the model: C reads a token as an index of the lists that are made here.
        self._count, self._places, self._vocab = n, model.places, model.vocab
        reading = self._reading(model)
        if len(reading[0]) != self._places * self._vocab + 1:
            raise ValueError("The embeddings need one line for each token and for each place.")
        by_source, xs_ptr = _grouped(model.gx_source, n)
        by_value, ys_ptr = _grouped(model.gy_value, n)
        # The order of sigma in C: by key neuron, then by value neuron.
        self.sigma_order = np.lexsort((model.gs_value, model.gs_key))
        _, sk_ptr = _grouped(model.gs_key, n)
        position = np.empty(len(self.sigma_order), dtype=np.int64)
        position[self.sigma_order] = np.arange(len(self.sigma_order))
        of_value, sv_ptr = _grouped(model.gs_value, n)
        arrays = {
            "xs_ptr": xs_ptr,
            "xs_target": model.gx_target[by_source],
            "xs_weight": model.gx_weight[by_source],
            "ys_ptr": ys_ptr,
            "ys_target": model.gy_target[by_value],
            "ys_weight": model.gy_weight[by_value],
            "sk_ptr": sk_ptr,
            "sk_value": model.gs_value[self.sigma_order],
            "sv_ptr": sv_ptr,
            "sv_key": model.gs_key[of_value],
            "sv_pos": position[of_value],
        }
        arrays |= dict(zip(_READ_POINTERS, reading, strict=True))
        # The structure has pointers into these arrays. Thus the object keeps the arrays.
        self._arrays = {
            name: np.ascontiguousarray(array, dtype=np.int32) for name, array in arrays.items()
        }
        pointer = ctypes.POINTER(ctypes.c_int32)
        self._graph = _Graph(
            n,
            int(np.flatnonzero(model.drive)[0]),
            *(self._arrays[name].ctypes.data_as(pointer) for name in _POINTERS),
            self._places,
            self._vocab,
            *(self._arrays[name].ctypes.data_as(pointer) for name in _READ_POINTERS),
        )

    @staticmethod
    def _reading(model):
        """Return the activity that the encoder gives for each token, as lists for C.

        The entry `place * vocab + token` of the first array is the start of the list of that
        token at that place. The other two arrays have the neurons and the sizes of their
        activity: relu((token_emb[token] + place_emb[place]) @ encoder), without the neurons at
        0.
        """
        n, places, vocab = model.count, model.places, model.vocab
        tables = tuple(np.asarray(t) for t in (model.token_emb, model.place_emb, model.encoder))
        for table in tables:
            if table.ndim != 2 or not np.issubdtype(table.dtype, np.integer):
                raise ValueError("The embeddings and the encoder must be tables of whole numbers.")
        size = tables[2].shape[0]
        if tables[0].shape != (vocab, size) or tables[1].shape != (places, size):
            raise ValueError("The embeddings need one line for each token and for each place.")
        if not vocab or not places:
            raise ValueError("The embeddings need one or more tokens and one or more places.")
        if tables[2].shape != (size, n) or not size:
            raise ValueError("The encoder needs one column for each neuron.")
        if vocab > 256:
            raise ValueError("The C kernel needs tokens that fit into 8 bits.")
        if places * vocab >= 2**31:
            raise ValueError("The C kernel needs less than 2**31 pairs of a place and a token.")
        # The sums and the products below use 64-bit numbers. This bound shows that they do not
        # wrap. It uses Python numbers, which have no overflow.
        largest = [max(int(t.max(initial=0)), -int(t.min(initial=0))) for t in tables]
        if (largest[0] + largest[1]) * largest[2] * size >= 2**63:
            raise ValueError("The embeddings and the encoder must have smaller numbers.")
        token_emb, place_emb, encoder = (table.astype(np.int64) for table in tables)
        starts, neurons, values = [0], [], []
        for place in range(places):
            activity = np.maximum((token_emb + place_emb[place]) @ encoder, 0)
            if activity.max(initial=0) >= 2**31:
                message = "The C kernel needs activities of the tokens that fit into 32 bits."
                raise ValueError(message)
            for line in activity:
                active = np.flatnonzero(line)
                neurons.append(active)
                values.append(line[active])
                starts.append(starts[-1] + len(active))
        if starts[-1] >= 2**31:
            raise ValueError("The C kernel needs less than 2**31 activities of the tokens.")
        empty = np.zeros(0, dtype=np.int64)
        return np.array(starts), np.concatenate([*neurons, empty]), np.concatenate([*values, empty])

    def _neurons(self, numbers):
        """Return the numbers of some neurons in the form of C. An unknown number is an error."""
        numbers = np.asarray(numbers, dtype=np.int64).ravel()
        if len(numbers) and not 0 <= numbers.min() <= numbers.max() < self._count:
            raise ValueError("A neuron number is not in the model.")
        return np.ascontiguousarray(numbers, dtype=np.int32)

    def _tokens(self, tokens, ndim):
        """Return the tokens of some runs in the form of C, after a check.

        The result is a copy. C uses a token as an index with no check of its own, thus the
        caller must not be able to change the tokens after this check.
        """
        places, vocab = self._places, self._vocab
        tokens = np.array(tokens)
        if tokens.ndim != ndim or (places > 1 and tokens.shape[-1] != places):
            raise ValueError(f"A run needs {places} tokens, one for each place.")
        if tokens.size and not np.issubdtype(tokens.dtype, np.integer):
            raise ValueError("A token must be a whole number.")
        if tokens.size and not 0 <= tokens.min() <= tokens.max() < vocab:
            raise ValueError(f"A token must be a number from 0 to {vocab - 1}.")
        return np.ascontiguousarray(tokens, dtype=np.uint8)

    def _lengths(self, lengths, tokens):
        """Return the number of tokens of each run in the form of C, after a check."""
        runs, width = tokens.shape
        if lengths is None:
            return np.full(runs, width, dtype=np.int64)
        lengths = np.array(lengths)
        if lengths.shape != (runs,) or (runs and not np.issubdtype(lengths.dtype, np.integer)):
            raise ValueError("The lengths must be one whole number for each run.")
        if runs and not 0 <= lengths.min() <= lengths.max() <= width:
            raise ValueError("A length must be from 0 to the number of tokens of a line.")
        if runs and self._places > 1 and lengths.min() != width:
            raise ValueError(f"A run needs {self._places} tokens, one for each place.")
        return np.ascontiguousarray(lengths, dtype=np.int64)

    def run(
        self,
        tokens,
        max_rounds=None,
        watch=(),
        read=(),
        threads=None,
        batch=64,
        wipe=None,
        lengths=None,
    ):
        """Run each token sequence until a round with no token changes nothing.

        `tokens` (runs, width) has one line of tokens for each run. `lengths` is for a model
        that reads sequences of any length: the run k reads the first `lengths[k]` tokens of its
        line. With None, each run reads its full line. `max_rounds` is a limit of rounds for
        each run. With None, there is no limit. `wipe` is a neuron for a test of the memory.
        Each time it starts to have an output, the run sets each y to 0, but not two times in a
        row.
        """
        tokens = self._tokens(tokens, 2)
        lengths = self._lengths(lengths, tokens)
        if max_rounds is not None and max_rounds < 1:
            raise ValueError("The limit of rounds must be 1 or more.")
        watch, read = self._neurons(watch), self._neurons(read)
        wipe = -1 if wipe is None else int(self._neurons(wipe)[0])
        library = _library()

        def work(start):
            part = tokens[start : start + batch]
            rounds = np.empty(len(part), dtype=np.int64)
            watched = np.empty((len(part), len(watch)), dtype=np.int64)
            active = np.empty((len(part), len(read)), dtype=np.uint8)
            totals = np.empty((len(part), 6), dtype=np.int64)
            inputs = (len(part), part, part.shape[1], lengths[start : start + batch])
            inputs += (max_rounds or 0,)
            sizes = (len(watch), watch, len(read), read, wipe)
            outputs = (rounds, watched, active, totals)
            _check(library.bdh_run(ctypes.byref(self._graph), *inputs, *sizes, *outputs))
            return rounds, watched, active.astype(bool), totals

        # ctypes lets the other threads work during the C function.
        with ThreadPoolExecutor(threads or os.cpu_count()) as pool:
            parts = list(pool.map(work, range(0, len(tokens), batch)))
        if not parts:
            empty = np.zeros(0, dtype=np.int64)
            watched = np.zeros((0, len(watch)), dtype=np.int64)
            return Runs(empty, watched, np.zeros((0, len(read)), dtype=bool), *(empty,) * 6)
        joined = (np.concatenate(part) for part in zip(*parts, strict=True))
        rounds, watched, active, totals = joined
        return Runs(rounds, watched, active, *totals.T)

    def checksums(self, tokens, rounds):
        """Return the checksums of x, y and sigma after each round (rounds, 3) for one run."""
        tokens = self._tokens(tokens, 1)
        sums = np.empty((rounds, 3), dtype=np.uint64)
        inputs = (tokens, len(tokens), rounds)
        _check(_library().bdh_trace(ctypes.byref(self._graph), *inputs, sums))
        return sums

    def record(self, tokens, rounds, neurons=(), sets=(), wipe=None):
        """Return what some neurons do after each round, for the tokens of one run.

        The result is the y of each neuron of `neurons` (rounds, neurons) and, for each group of
        neurons of `sets`, the number of its neurons with y > 0 (rounds, sets). `wipe` is the
        neuron of the test of the memory, as in `run`. The numbers of a round are from before
        its wipe.
        """
        tokens = self._tokens(tokens, 1)
        neurons = self._neurons(neurons)
        wipe = -1 if wipe is None else int(self._neurons(wipe)[0])
        sets = [self._neurons(members) for members in sets]
        starts = np.zeros(len(sets) + 1, dtype=np.int64)
        np.cumsum([len(members) for members in sets], out=starts[1:])
        members = np.concatenate([*sets, np.zeros(0, dtype=np.int32)])
        y = np.empty((rounds, len(neurons)), dtype=np.int64)
        counts = np.empty((rounds, len(sets)), dtype=np.int64)
        inputs = (tokens, len(tokens), rounds, len(neurons), neurons, len(sets), starts, members)
        _check(_library().bdh_record(ctypes.byref(self._graph), *inputs, wipe, y, counts))
        return y, counts

    def firings(self, tokens, rounds, neurons, wipe=None):
        """Return the outputs of some neurons that are not 0, for the tokens of one run.

        The result has a line of three numbers for each such output, in the order of the
        rounds: the round (from 0), the place of the neuron in `neurons` and its y. This is
        what the y of `record` says, in a list. For neurons that are silent in most rounds, the
        list needs much less memory than a number for each neuron and each round. `wipe` is the
        neuron of the test of the memory, as in `run`.
        """
        tokens = self._tokens(tokens, 1)
        neurons = self._neurons(neurons)
        wipe = -1 if wipe is None else int(self._neurons(wipe)[0])
        inputs = (tokens, len(tokens), rounds, len(neurons), neurons, wipe)
        capacity = rounds // 4 + 16
        while True:
            lines = np.empty((capacity, 3), dtype=np.int64)
            found = ctypes.c_int64()
            function = _library().bdh_firings
            _check(function(ctypes.byref(self._graph), *inputs, capacity, lines, found))
            if found.value <= capacity:
                return lines[: found.value].copy()
            # The list was too short. The second run has room for each output.
            capacity = found.value


def reference_checksums(fast, tokens, rounds):
    """Return the same checksums as `FastKernel.checksums`, from the reference kernel."""
    model = fast.model
    neuron_mix, synapse_mix = _mix(model.count), _mix(len(model.gs_value))
    state = kernel.sparse_start(model, tokens)
    sums = np.empty((rounds, 3), dtype=np.uint64)
    for number in range(rounds):
        state = kernel.sparse_step(model, state)
        sigma = state.sigma[fast.sigma_order]
        for column, (values, mix) in enumerate(
            ((state.x, neuron_mix), (state.y, neuron_mix), (sigma, synapse_mix))
        ):
            sums[number, column] = (values.astype(np.uint64) * mix).sum(dtype=np.uint64)
    return sums


@dataclasses.dataclass(frozen=True)
class Solutions:
    """The result of the model for some puzzles. The arrays have one line for each puzzle."""

    digits: np.ndarray  # The answer (n, cells), uint8. The digit 0 is a cell with no answer.
    rounds: np.ndarray  # The round in which the model stopped changing, or -1 for none.
    done: np.ndarray  # True if the neuron `done` is active at the end.
    failed: np.ndarray  # True if the neuron `failed` is active at the end.
    pushes: np.ndarray  # The number of guesses.
    pops: np.ndarray  # The number of guesses that the model took back.
    x_active: np.ndarray  # The mean part of the neurons with x > 0 in a round.
    y_active: np.ndarray  # The same for y.
    max_sigma: np.ndarray  # The largest synapse.
    x_peak: np.ndarray  # The largest part of the neurons with x > 0 in one round.
    y_peak: np.ndarray  # The same for y.
    wipes: np.ndarray  # The number of times that the run set each y to 0 (see `solve`).


def solve(fast, clues, max_rounds=None, threads=None, wipe=False):
    """Run the model on each puzzle (puzzles, cells) and return its `Solutions`.

    The model gets only the tokens of a puzzle: the digit of each cell, 0 for an empty cell.
    `max_rounds` is a limit of rounds for each puzzle. With None, there is no limit: each run
    goes on until a round with no token changes nothing. With `wipe`, the run sets the y of all
    neurons to 0 at each rest of the search. The model must then go on from the synapses alone.
    """
    model = fast.model
    groups = model.groups
    clues = kernel.checked_clues(model, clues)
    watch = [groups["push"][0], groups["pop"][0]]
    read = np.concatenate([groups["answer"].ravel(), [groups["done"], groups["failed"]]])
    wipe = groups["quiet"] if wipe else None
    runs = fast.run(clues, max_rounds, watch, read, threads, wipe=wipe)
    return solutions(runs, model.places, model.vocab - 1, model.count, max_rounds)


def solutions(runs, cells, side, count, max_rounds=None):
    """Return the `Solutions` of some runs of a model with `count` neurons, for puzzles with
    this number of cells and of digits.

    The runs watch the first `push` neuron and the first `pop` neuron. They read the answer
    neurons, then `done` and `failed`.
    """
    answer = runs.active[:, :-2].reshape(len(runs.rounds), cells, side)
    digits = np.where(answer.sum(axis=2) == 1, answer.argmax(axis=2) + 1, 0).astype(np.uint8)
    # A run that the limit ended has no round without a change. It did `max_rounds` rounds.
    rounds = np.where(runs.rounds < 0, max_rounds or 0, runs.rounds)
    return Solutions(
        digits,
        runs.rounds,
        runs.active[:, -2],
        runs.active[:, -1],
        runs.watched[:, 0],
        runs.watched[:, 1],
        runs.x_active / rounds / count,
        runs.y_active / rounds / count,
        runs.max_sigma,
        runs.x_peak / count,
        runs.y_peak / count,
        runs.wipes,
    )
