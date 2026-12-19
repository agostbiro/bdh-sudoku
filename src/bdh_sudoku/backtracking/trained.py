"""The rules of the three tasks, learned from the normal programs.

`shared.py` has one model for three tasks, and a program writes each of its weights. This module
learns a part of these weights from examples. It writes the other part by hand, as before.

Written by hand:

- the reading of a text,
- the search: the stack of levels, the detector of a rest, the pulses of a guess and of a step
  back,
- the memory of each task: the facts in the synapses, and the neurons that write a fact and
  cancel it.

Learned: the input weights (the edges of gx) of the rule neurons of each task. These neurons
say what follows from a state, if a state has a conflict, and which guess is the next one. The
hand-written code gets these weights from tables of the task: which cells of a Sudoku are in one
unit, which cells of a maze are neighbors, which two literals are one variable, and the order
of the guesses. Here a neuron gets no such table. It can read each neuron of its source groups,
and it learns which ones it needs.

The teacher is the normal program of the task. A **role** is the number that a group of neurons
must have in a state of the program. The functions `sudoku_roles`, `maze_roles` and `sat_roles`
give the roles: they are the rule of the program, one step at a time. `sudoku_steps`,
`maze_steps` and `sat_steps` are the search of the program with these steps. They make the same
guesses as `search.search`, `maze.escape` and `sat.dpll`, and they give the states for the
training. An example is a state: the roles of the source groups are the input, and the role of
the neuron is the target.

The examples of a task come from three places:

- the states of the searches of made-up problems (`search_states`),
- random states, which are mostly no states of a search (`random_states`). They show each
  case of a rule often,
- for some blocks, practice examples (`practice`): made-up values of the source neurons,
  with the value that the rule of the program gives for them. In a state, one cell at most
  is the place of the search or the cell of the guess. A neuron can then learn a wrong rule
  that is right in each state. In most practice examples, many cells have this mark at a
  time, and only the real rule is right. Some practice examples are equal to the values of a
  state: see `sudoku_picks`, `sudoku_digits` and `maze_places`.

A `Block` is a set of neurons that learn together. A neuron of a block learns one line of
weights, w, from its inputs s to its target t:

- For most blocks, the target is the input x of the neuron: t = relu(w @ s).
- For a block with `value`, the target is a sum with no relu: t = w @ s. The neurons that
  write to the memory have such a block, and the neurons `force` of SAT. In Sudoku and in the
  maze, a neuron that writes has other inputs too: the pulses of the search and a large
  threshold. They stay written by hand, and the sum is then a part of the input x.

The training is gradient descent on the squared error, with a small cost for each weight that
is not 0 (`learn`). Then each weight is rounded to a whole number. `wrong` counts the examples
that the rounded weights do not give exactly. `wire` puts the weights into the model: it takes
out the hand-written edges of each block and puts in the learned ones.

The catch: the program names the role of each neuron. The model learns the connections of the
rules, and not the idea of a rule.

Run the module as a script to train the weights and to compare the trained model with the
three normal programs. The comparison is the one of `shared.py`, with the same problems:

    python -m bdh_sudoku.backtracking.trained

The training uses the GPU if there is one (about 10 minutes). The script writes the weights to
`results/trained/weights.npz`, the facts of the training to `results/trained/training.json` and
the counts of the comparison to `results/trained/summary.json`. If the weights file has the
weights of a model, the script does not train them again.

`--train` trains each weight again. The new weights and their facts then go to files with
`.new` at the end of the name. They get the names of the two files when the comparison ends: a
run that does not end leaves the old files as they are.

A training can end with weights that are not exact, for example with few steps. Such a model
can run with no end. Thus the script ends each run of a maze or of a formula after
`shared.ROUNDS` rounds, as for a Sudoku puzzle, and counts it as a run that did not stop. The
longest run of the comparison is much shorter.

With `--kinds`, the script does an experiment and no comparison. It trains each block with a
part of the kinds of examples, tests it on each kind (`kinds`), and writes the counts to
`results/trained/kinds.json`.
"""

import dataclasses
import functools
import json
import math
import pathlib
import time

import numpy as np

from bdh_sudoku.backtracking import graph, maze, relayed, sat, shared
from bdh_sudoku.paths import REPO_DIR

WEIGHTS_FILE = "results/trained/weights.npz"
TRAINING_FILE = "results/trained/training.json"
SUMMARY_FILE = "results/trained/summary.json"
KINDS_FILE = "results/trained/kinds.json"

# The names of the tasks. In the model for three tasks, the groups of a task have its name in
# front: `sudoku.naked`.
TASKS = shared.TASKS

# The numbers of the training of the script: the made-up problems, the random states and the
# practice examples of a task, the steps of the first part of the training of a block, and the
# seed. See `train`.
TRAINING = {"searches": 2000, "random": 600_000, "practice": 600_000, "steps": 3000, "seed": 0}

# The largest size of the examples of one block in the memory of the device, in bytes. A block
# with more examples uses a random part of them.
MEMORY = 8_000_000_000


@dataclasses.dataclass(frozen=True)
class Block:
    """Some neurons of a task that learn their input weights from the same source groups."""

    name: str
    targets: tuple[str, ...]  # The groups that learn.
    sources: tuple[str, ...]  # The groups whose outputs they read.
    # True if the neurons also learn a threshold: a weight from the neuron `on` of the task.
    bias: bool = False
    # The role that each target must have, if it is not the role with the name of its group.
    # Then the block learns a sum with no relu.
    value: str = ""
    # The name of the practice examples of the block, if it has some (see `practice`).
    practice: str = ""

    @property
    def linear(self):
        return bool(self.value)


BLOCKS = {
    "sudoku": (
        Block("naked", ("naked",), ("cand",)),
        Block("hidden", ("hidden_row", "hidden_column", "hidden_box"), ("cand",)),
        Block("empty_cell", ("empty_cell",), ("cand",), bias=True),
        Block("no_place", ("no_place",), ("cand",), bias=True),
        Block("sound", ("sound",), ("empty_cell", "no_place"), bias=True),
        Block("counters", ("two_up", "three_up"), ("cand",), bias=True),
        Block("kinds", ("pair", "open"), ("two_up", "three_up")),
        Block("pick_pair", ("pick_pair",), ("pair",), practice="picks"),
        Block("pick_open", ("pick_open",), ("open", "pair"), practice="picks"),
        Block(
            "branch",
            ("branch",),
            ("cand", "pick_pair", "pick_open"),
            bias=True,
            practice="digits",
        ),
        Block("can_branch", ("can_branch",), ("branch",)),
        Block(
            "writes",
            ("elim", "trail"),
            ("naked", "hidden_row", "hidden_column", "hidden_box", "recall", "decide"),
            value="causes",
        ),
    ),
    "maze": (
        Block("option", ("option",), ("here", "free"), bias=True, practice="places"),
        Block("move", ("move",), ("option",), practice="places"),
        Block("can_move", ("can_move",), ("move",)),
        Block("arrived", ("arrived",), ("arrive",)),
        Block("enters", ("visit", "step"), ("move",), value="enters"),
    ),
    "sat": (
        Block("free", ("free",), ("alive",), bias=True),
        Block("force", ("force",), ("free",), value="force_input"),
        Block("empty", ("empty",), ("tight",), bias=True),
        Block("sound", ("sound",), ("empty",), bias=True),
        Block("pick", ("pick",), ("free",)),
        Block("can_branch", ("can_branch",), ("pick",)),
        Block("writes", ("false", "trail"), ("force", "decide", "undecide"), value="falsify"),
    ),
}


# The blocks of the net of `relayed.py`, in a model whose Sudoku chooses its guess with this
# net (`shared.build` with a form). Each reads the neuron `on` as its last source. A table of
# such a block is large and has few weights: it is a `graph.Sparse`.
NET = tuple(
    Block(name, targets, sources, bias=True)
    for name, (targets, sources) in relayed.BLOCKS.items()
)
# The blocks of Sudoku that such a model does not have: the neurons of `relayed.wire` choose
# its guess, and its neurons `branch` and `can_branch` have other inputs.
NO_NET = ("counters", "kinds", "pick_pair", "pick_open", "branch", "can_branch")


def block_of(task, name):
    """Return the block of a task with this name: one of `BLOCKS`, or for Sudoku one of
    `NET`. A name of no block is a `ValueError`."""
    known = BLOCKS[task] + (NET if task == "sudoku" else ())
    for block in known:
        if block.name == name:
            return block
    raise ValueError(f"The task {task} has no block {name}.")


def _first(values, axis=1):
    """Return True for the first True of each line along the axis."""
    values = np.asarray(values) > 0
    return values & (np.cumsum(values, axis=axis) == 1)


def _named(values):
    """Return each role as a table (states, neurons) of whole numbers."""
    return {name: _table(value) for name, value in values.items()}


def _table(value):
    """Return a role as a table (states, neurons) of the smallest type of whole numbers that
    has each of its numbers. Most roles are 0 or 1. A count can be larger than 127: the number
    of clauses that force a literal, for example. A role of no state is a table of no line."""
    value = np.asarray(value)
    value = value.reshape(len(value), math.prod(value.shape[1:]))
    if value.dtype == bool or not value.size:
        return value.astype(np.int8)
    low, high = value.min(), value.max()
    for kind in (np.int8, np.int16, np.int32):
        if np.iinfo(kind).min <= low and high <= np.iinfo(kind).max:
            return value.astype(kind)
    raise ValueError("A number of a role is too large.")


# ---- Sudoku ------------------------------------------------------------------------------------


@functools.cache
def _sudoku_tables(order):
    """Return what the program knows of the grid: the unit of each kind of each cell (3, cells),
    the cells of each unit of each kind (3, side, cells) and the peers of each cell.

    The kinds are the row, the column and the box. The tables come from the row and the column
    of a cell. They do not use the tables of the model.
    """
    side = order * order
    cell = np.arange(side * side)
    row, column = cell // side, cell % side
    unit_of = np.stack([row, column, (row // order) * order + column // order])
    member = (np.arange(side)[None, :, None] == unit_of[:, None, :]).astype(np.float32)
    together = (unit_of[:, :, None] == unit_of[:, None, :]).any(axis=0)
    peer = (together & ~np.eye(len(cell), dtype=bool)).astype(np.float32)
    return unit_of, member, peer


def sudoku_roles(alive, recall=None, decide=None, order=3):
    """Return the roles of the rule neurons of Sudoku in some states of the program.

    `alive` (states, cells, side) is the state: True if the digit is a candidate of the cell.
    `recall` has the clues of the puzzle, in the first state of a search only. `decide` has
    the guess, in the state after a guess only. Both have the form of `alive`.

    The roles, each one a table (states, neurons):

    - `cand`: the candidate is alive.
    - `naked`: the candidate is the only one of its cell.
    - `hidden_row`, `hidden_column`, `hidden_box`: the candidate is the only place of its digit
      in its row, its column or its box.
    - `empty_cell`: the cell has no candidate. `no_place`: the unit has no place for the digit.
      `sound`: there is no such cell and no such unit.
    - `two_up`, `three_up`: the number of candidates of the cell less 1 and less 2, or 0.
      `pair`: the cell has 2 candidates. `open`: it has 2 or more.
    - `pick_pair`: the first cell with 2 candidates. `pick_open`: the first open cell, if no
      cell has 2 candidates. `branch`: the smallest candidate of the cell that was picked.
      `can_branch`: there is such a candidate.
    - `causes`: the number of causes that remove the candidate. A cause is: a peer cell gets
      the digit by one of the four rules, or the own cell gets another digit by a hidden
      single, a clue or a guess.
    """
    alive = np.asarray(alive, dtype=np.float32)
    recall = np.zeros_like(alive) if recall is None else np.asarray(recall, dtype=np.float32)
    decide = np.zeros_like(alive) if decide is None else np.asarray(decide, dtype=np.float32)
    unit_of, member, peer = _sudoku_tables(order)
    count = alive.sum(axis=2)
    naked = alive * (count == 1)[:, :, None]
    hidden, no_place = [], []
    for kind in range(3):
        places = np.matmul(member[kind][None], alive)  # (states, units, digits)
        hidden.append(alive * (places[:, unit_of[kind]] == 1))
        no_place.append(places == 0)
    empty_cell = count == 0
    no_place = np.concatenate(no_place, axis=1)
    conflict = empty_cell.any(axis=1) | no_place.any(axis=(1, 2))
    pair, opened = count == 2, count >= 2
    pick_pair, pick_open = _picks(pair, opened)
    branch = _digit(alive, pick_pair | pick_open)
    own = hidden[0] + hidden[1] + hidden[2] + recall + decide
    placed = naked + hidden[0] + hidden[1] + hidden[2]
    causes = np.matmul(peer[None], placed) + own.sum(axis=2, keepdims=True) - own
    return _named(
        {
            "cand": alive,
            "naked": naked,
            "hidden_row": hidden[0],
            "hidden_column": hidden[1],
            "hidden_box": hidden[2],
            "empty_cell": empty_cell,
            "no_place": no_place,
            "sound": ~conflict,
            "two_up": np.maximum(count - 1, 0),
            "three_up": np.maximum(count - 2, 0),
            "pair": pair,
            "open": opened,
            "pick_pair": pick_pair,
            "pick_open": pick_open,
            "branch": branch,
            "can_branch": branch.any(axis=(1, 2)),
            "recall": recall,
            "decide": decide,
            "causes": causes,
        }
    )


def _picks(pair, opened):
    """Return the cell that the search picks for a guess, as two tables (states, cells): the
    first cell of `pair`, and the first cell of `opened` if `pair` has no cell."""
    return _first(pair), _first(opened) & ~pair.any(axis=1, keepdims=True)


def _digit(alive, picked):
    """Return the guess (states, cells, side): the smallest candidate of each picked cell."""
    return picked[:, :, None] & _first(alive, axis=2)


def sudoku_steps(clues, order=3, events=None):
    """Run the search of Sudoku with the steps of `sudoku_roles`.

    Return the solution (cells,), or None, and the states of the search: a dictionary with
    `alive`, `recall` and `decide`, each one (steps, cells, side). If `events` is a list, the
    search adds its guesses and the guesses that it takes back, in the form of the events of
    `search.search`.
    """
    side = order * order
    clues = np.asarray(clues).reshape(side * side)
    alive = np.ones((side * side, side), dtype=bool)
    recall = np.zeros_like(alive)
    recall[np.flatnonzero(clues), clues[clues > 0] - 1] = True
    decide = np.zeros_like(alive)
    states = {"alive": [], "recall": [], "decide": []}
    stack = []  # For each level: the state before the guess, and the guess.
    while True:
        roles = sudoku_roles(alive[None], recall[None], decide[None], order)
        for name, value in (("alive", alive), ("recall", recall), ("decide", decide)):
            states[name].append(value.copy())
        recall, decide = np.zeros_like(alive), np.zeros_like(alive)
        remove = (roles["causes"][0].reshape(alive.shape) > 0) & alive
        if remove.any():
            alive &= ~remove
        elif not roles["sound"][0, 0]:
            if not stack:
                return None, _stacked(states)
            alive, (cell, digit) = stack.pop()
            if events is not None:
                events.append(("back", cell, digit))
            # The guess failed: its digit is no candidate of its cell.
            alive[cell, digit] = False
        elif roles["can_branch"][0, 0]:
            cell, digit = divmod(int(roles["branch"][0].argmax()), side)
            stack.append((alive.copy(), (cell, digit)))
            if events is not None:
                events.append(("guess", cell, digit))
            decide[cell, digit] = True
        else:
            return (alive.argmax(axis=1) + 1).astype(np.uint8), _stacked(states)


def _stacked(states):
    return {name: np.stack(values) for name, values in states.items()}


def sudoku_puzzles(count, order, seed, least=0.25, most=0.45):
    """Return made-up puzzles (count, cells) and their grids, for the training.

    A grid is a correct Sudoku: the rows, the columns and the digits of one fixed grid in a
    random order. A puzzle keeps a random share of its cells as clues, from `least` to `most`.
    Such a puzzle can have more than one solution. The search then finds one of them, and its
    states are states of a search all the same. The puzzles of the dataset are not used.
    """
    rng = np.random.default_rng(seed)
    side = order * order
    puzzles = np.zeros((count, side * side), dtype=np.uint8)
    grids = np.zeros_like(puzzles)
    for number in range(count):
        # The rows inside a band and the bands, and the same for the columns.
        lines = [
            np.concatenate(
                [band * order + rng.permutation(order) for band in rng.permutation(order)]
            )
            for _ in range(2)
        ]
        base = (order * (lines[0][:, None] % order) + lines[0][:, None] // order + lines[1]) % side
        grid = rng.permutation(side)[base] + 1
        grids[number] = grid.ravel()
        share = rng.uniform(least, most)
        puzzles[number] = np.where(rng.random(side * side) < share, grids[number], 0)
    return puzzles, grids


def _some(rng, count, size):
    """Return random sets of items (count, size), as a table of True and False.

    A half of the sets have a random share of the items. The other half have about 0, 1 or 2
    items. A set with one item shows what this item does alone, and a rule mostly needs such
    examples: with many items at a time, the examples do not tell the items apart.
    """
    share = np.where(
        rng.random((count, 1)) < 0.5,
        rng.random((count, 1)),
        rng.integers(0, 3, size=(count, 1)) / size,
    )
    return rng.random((count, size)) < share


def _two(rng, count, size):
    """Return two random items for each of `count` states, the smaller one first (count, 1)."""
    items = rng.integers(size, size=(2, count, 1))
    return items.min(axis=0), items.max(axis=0)


def choice_states(count, order, rng):
    """Return random states of a Sudoku for the choice of the cell of a guess (count, cells,
    side): the kind 3 of `sudoku_random`. Two random cells are open, or one where the draw
    gives the same cell twice: each has 2 candidates, or 3 or more. No cell before the first
    of them is open. The cells between them and after them have random numbers of
    candidates, in some states with no cell with 2 candidates.

    A state is random numbers of candidates: the function reads no puzzle, no answer and no
    rule of Sudoku. `rng` is the generator of the random numbers."""
    side = order * order
    cells = side * side
    # `number` is the number of candidates of each cell: 0 or 1 (`few`: the cell is not
    # open), 3 or more (`wide`), one of these two (`no_pair`), or any number.
    first, second = _two(rng, count, cells)
    few = (rng.random((count, cells)) < 0.9).astype(np.int64)
    wide = rng.integers(3, side + 1, size=(count, cells))
    no_pair = np.where(rng.random((count, cells)) < 0.5, few, wide)
    between = np.where(rng.random((count, 1)) < 0.5, few, no_pair)
    after = np.where(
        rng.random((count, 1)) < 0.5, no_pair, rng.integers(0, side + 1, size=(count, cells))
    )
    position = np.arange(cells)
    number = np.where(position < first, few, np.where(position < second, between, after))
    two = rng.random((count, cells)) < 0.5
    chosen = (position == first) | (position == second)
    number = np.where(chosen, np.where(two, 2, wide), number)
    place = rng.random((count, cells, side)).argsort(axis=2).argsort(axis=2)
    return place < number[:, :, None]


def sudoku_random(count, order, seed, part=50_000):
    """Return random states of a Sudoku, which are mostly no states of a search: `alive`,
    `recall` and `decide` (count, cells, side).

    The states of a search do not show each case of a rule equally often. For example, the
    first cell with 2 candidates is seldom one of the last cells. The random states have four
    kinds, and each kind shows some cases often:

    0. Random candidates, each cell with its own share. Most of these states have many
       conflicts.
    1. A correct grid with random more candidates. Such a state has no conflict.
    2. A state of the kind 1 with one fault: one cell has no candidate, or one unit has no
       place for one digit. Such a state has mostly one conflict.
    3. A state for the choice of the guess. Two random cells are open: they have 2 candidates,
       or 3 or more. No cell before the first of them is open. The cells between them and
       after them have random numbers of candidates, in some states with no cell with 2
       candidates.

    A half of the states are of the kind 3, and a sixth of each other kind. Some states have
    random clues, and some have a random guess.
    """
    parts = [
        _sudoku_random(min(part, count - begin), order, np.random.default_rng([seed, begin]))
        for begin in range(0, count, part)
    ]
    return joined(*parts)


def _sudoku_random(count, order, rng):
    side = order * order
    cells = side * side
    kind = np.minimum(np.arange(count) % 6, 3)[:, None, None]
    digits = np.arange(side)
    states = np.arange(count)
    alive = rng.random((count, cells, side)) < rng.random((count, cells, 1)) ** 2

    _, grids = sudoku_puzzles(count, order, int(rng.integers(2**31)))
    sound = (digits + 1 == grids[:, :, None]) | (
        rng.random((count, cells, side)) < rng.random((count, 1, 1))
    )
    alive = np.where(kind == 1, sound, alive)

    _, member, _ = _sudoku_tables(order)
    in_unit = member[rng.integers(3, size=count), rng.integers(side, size=count)] > 0
    fault = in_unit[:, :, None] & (digits == rng.integers(side, size=(count, 1, 1)))
    whole_cell = rng.random(count) < 0.5
    fault[whole_cell] = False
    fault[states[whole_cell], rng.integers(cells, size=count)[whole_cell]] = True
    alive = np.where(kind == 2, sound & ~fault, alive)

    alive = np.where(kind == 3, choice_states(count, order, rng), alive)

    recall = np.zeros_like(alive)
    some = np.flatnonzero(rng.random(count) < 0.1)
    digit = rng.integers(side, size=(len(some), cells))
    given = rng.random((len(some), cells)) < 0.3
    recall[some] = (digits == digit[:, :, None]) & given[:, :, None]
    decide = np.zeros_like(alive)
    some = np.flatnonzero(rng.random(count) < 0.3)
    decide[some, rng.integers(cells, size=len(some)), rng.integers(side, size=len(some))] = True
    return {"alive": alive, "recall": recall, "decide": decide}


def sudoku_picks(count, order, seed):
    """Return practice examples for the choice of the cell of a guess: the roles `pair`,
    `open`, `pick_pair` and `pick_open` (count, cells).

    The marks `open` and `pair` are made up: they do not come from candidates. Most examples
    have 0 to 3 open cells at random places. With two open cells, an example shows what the
    first one does to the second one. The states of a search seldom show this for two cells
    that are far from each other.

    An example has one picked cell at most, as a state. Some examples are equal to the marks of
    a state: a solved Sudoku has no open cell, for example. Most of them are the marks of no
    state of a search.
    """
    rng = np.random.default_rng(seed)
    cells = (order * order) ** 2
    number = rng.choice((0, 1, 2, 2, 2, 3), size=(count, 1))
    dense = rng.integers(cells + 1, size=(count, 1))
    number = np.where(rng.random((count, 1)) < 0.8, number, dense)
    opened = rng.random((count, cells)).argsort(axis=1).argsort(axis=1) < number
    pair = opened & (rng.random((count, cells)) < 0.5)
    pick_pair, pick_open = _picks(pair, opened)
    roles = {"pair": pair, "open": opened, "pick_pair": pick_pair, "pick_open": pick_open}
    return _named(roles)


def sudoku_digits(count, order, seed):
    """Return practice examples for the choice of the digit of a guess: the roles `cand`,
    `pick_pair`, `pick_open` and `branch`.

    In a state of a search, one cell at most is picked. Thus a neuron could learn a wrong
    rule that is right in each such state: "the cell is picked if no other cell is picked".
    Here the picked cells are made up, and in most examples many cells are picked at a time.
    Only the real rule is right in these examples. The candidates are random: a picked cell
    can have one candidate, and this digit is then the guess, also if it is the largest
    digit. An example with one picked cell or with none can be equal to the values of a state.
    """
    rng = np.random.default_rng(seed)
    side = order * order
    cells = side * side
    alive = rng.random((count, cells, side)) < rng.random((count, cells, 1))
    mark = rng.random((count, cells))
    share = rng.random((count, 1)) ** 2
    pick_pair, pick_open = mark < share / 2, (mark >= share / 2) & (mark < share)
    roles = {"cand": alive, "pick_pair": pick_pair, "pick_open": pick_open}
    return _named(roles | {"branch": _digit(alive, pick_pair | pick_open)})


# ---- The maze ----------------------------------------------------------------------------------


def maze_roles(here, free, arrive, rows, columns, directions=maze.DIRECTIONS):
    """Return the roles of the rule neurons of the maze in some states of the program.

    Each argument is a table (states, cells). `here` is the place of the search, `free` has
    the cells that are no wall and that the search did not enter, and `arrive` is the place of
    the search if it is the goal.

    - `option` (cells, 4): the search is in the cell, and its neighbor in the direction is
      free. The directions are up, right, down and left. `move`: the first option of the cell.
    - `can_move`: there is a move. `arrived`: the search is in the goal.
    - `enters`: the cell that the move enters.

    The program finds the neighbor of a cell from its row and its column. With `directions`,
    the four directions have another order, and `option` and `move` have them in it: the
    check of a training from mazes and their ways has the order of the cells
    (`maze.CELL_ORDER`).
    """
    directions = tuple(directions)
    here, free = np.asarray(here, dtype=np.float32), np.asarray(free, dtype=np.float32)
    arrive = np.asarray(arrive, dtype=np.float32)
    cell = np.arange(rows * columns)
    row, column = cell // columns, cell % columns
    option = np.zeros((len(here), len(cell), len(directions)), dtype=np.float32)
    near = []
    for direction, (down, right) in enumerate(directions):
        other_row, other_column = row + down, column + right
        inside = (0 <= other_row) & (other_row < rows)
        inside &= (0 <= other_column) & (other_column < columns)
        other = (other_row * columns + other_column)[inside]
        option[:, inside, direction] = here[:, inside] * free[:, other]
        near.append((inside, other))
    move = option * _first(option, axis=2)
    enters = np.zeros_like(here)
    for direction, (inside, other) in enumerate(near):
        # A cell is the neighbor of one cell in a direction.
        enters[:, other] += move[:, inside, direction]
    return _named(
        {
            "here": here,
            "free": free,
            "arrive": arrive,
            "option": option,
            "move": move,
            "can_move": move.any(axis=(1, 2)),
            "arrived": arrive.any(axis=1),
            "enters": enters,
        }
    )


def maze_steps(grid, events=None, directions=maze.DIRECTIONS):
    """Run the search of the maze with the steps of `maze_roles`.

    Return the way as a list of cells, or None, and the states of the search: a dictionary
    with `here`, `free` and `arrive`, each one (steps, cells). If `events` is a list, the
    search adds its moves and the moves that it takes back, in the form of the events of
    `maze.escape`. `directions` is the order of the directions of the search.
    """
    grid, directions = np.asarray(grid), tuple(directions)
    rows, columns = grid.shape
    tokens = grid.ravel()
    way = [int(np.flatnonzero(tokens == maze.START)[0])]
    free = tokens != maze.WALL
    free[way[0]] = False
    states = {"here": [], "free": [], "arrive": []}
    while True:
        here = np.zeros(len(tokens), dtype=bool)
        here[way[-1]] = True
        arrive = here & (tokens == maze.GOAL)
        roles = maze_roles(here[None], free[None], arrive[None], rows, columns, directions)
        for name, value in (("here", here), ("free", free), ("arrive", arrive)):
            states[name].append(value.copy())
        if roles["arrived"][0, 0]:
            return way, _stacked(states)
        if roles["can_move"][0, 0]:
            way.append(int(roles["enters"][0].argmax()))
            free[way[-1]] = False
            if events is not None:
                events.append(("move", way[-1]))
        elif len(way) == 1:
            return None, _stacked(states)
        elif events is not None:
            events.append(("back", way.pop()))
        else:
            way.pop()


def maze_random(count, rows, columns, seed):
    """Return random states of a maze: `here`, `free` and `arrive` (count, cells). Each state
    has its own share of free cells, and the place of the search is a random cell."""
    rng = np.random.default_rng(seed)
    cells = rows * columns
    free = rng.random((count, cells)) < rng.random((count, 1))
    here = np.zeros((count, cells), dtype=bool)
    here[np.arange(count), rng.integers(cells, size=count)] = True
    arrive = here & (rng.random((count, 1)) < 0.2)
    return {"here": here, "free": free, "arrive": arrive}


def maze_places(count, rows, columns, seed):
    """Return practice examples for the move of the maze: the roles of `maze_roles` for
    made-up places.

    In a state of a search, the search is in one cell. Here it is in a random share of the
    cells: in most examples in many cells at a time. Thus a neuron cannot learn "the search is
    here if it is in no other cell", and each cell is the place of the search in many
    examples. An example with one place can be equal to the values of a state.

    The result has only the roles `here`, `free`, `option` and `move`. The other roles of
    `maze_roles` are for one place of the search.
    """
    rng = np.random.default_rng(seed)
    cells = rows * columns
    here = rng.random((count, cells)) < rng.random((count, 1))
    free = rng.random((count, cells)) < rng.random((count, 1))
    states = {"here": here, "free": free, "arrive": np.zeros_like(here)}
    roles = roles_of("maze", states, {"rows": rows, "columns": columns})
    return {name: roles[name] for name in ("here", "free", "option", "move")}


# ---- SAT ---------------------------------------------------------------------------------------


def sat_roles(alive, tight, force, decide, undecide):
    """Return the roles of the rule neurons of SAT in some states of the program.

    `alive` (states, literals) is the state: True if the literal is not false. The literal
    2 * v is the variable v, and 2 * v + 1 is its opposite. `tight` (states, clauses) is 1 for
    a clause with one alive literal and 2 for a clause with none. `force` (states, literals)
    is the number of tight clauses with the literal, for a variable with no value. `decide`
    and `undecide` (states, variables) have the guess and the guess that the search takes back.
    The model reads `tight` and `force` from the formula in its synapses (see `sat_state`).

    - `free`: the variable has no value: its two literals are alive. `force_input`: the same,
      for each of its two literals.
    - `empty`: the clause has no alive literal. `sound`: there is no such clause.
    - `pick`: the first variable with no value. `can_branch`: there is one.
    - `falsify`: the number of causes that make the literal false. A cause is: a clause
      forces its opposite, a guess makes its variable true (for the opposite literal), or the
      guess for its variable failed (for the variable itself).
    """
    alive, tight = np.asarray(alive, dtype=np.float32), np.asarray(tight, dtype=np.float32)
    force = np.asarray(force, dtype=np.float32)
    decide, undecide = np.asarray(decide, dtype=np.float32), np.asarray(undecide, dtype=np.float32)
    pairs = alive.reshape(len(alive), -1, 2)
    free = pairs[:, :, 0] * pairs[:, :, 1]
    empty = np.maximum(tight - 1, 0)
    pick = free * _first(free)
    opposite = np.arange(alive.shape[1]) ^ 1
    falsify = force[:, opposite] + np.stack([undecide, decide], axis=2).reshape(alive.shape)
    return _named(
        {
            "alive": alive,
            "tight": tight,
            "force": force,
            "decide": decide,
            "undecide": undecide,
            "free": free,
            "force_input": np.repeat(free, 2, axis=1),
            "empty": empty,
            "sound": ~empty.any(axis=1),
            "pick": pick,
            "can_branch": pick.any(axis=1),
            "falsify": falsify,
        }
    )


def sat_state(counts, alive):
    """Return `tight` and `force` of `sat_roles` for one state of a formula.

    `counts` (clauses of the formula, literals) says how many times a literal is in a clause.
    `alive` (literals,) is the state.
    """
    tight = np.maximum(2 - counts @ alive, 0)
    free = np.repeat(alive.reshape(-1, 2).all(axis=1), 2)
    return tight, free * (tight @ counts)


def sat_steps(formula, variables, clauses, events=None):
    """Run the search of SAT with the steps of `sat_roles`.

    Return the values of the variables, or None, and the states of the search: a dictionary
    with the arguments of `sat_roles`, each one (steps, neurons), for a model with this number
    of variables and of clauses. If `events` is a list, the search adds its guesses and the
    guesses that it takes back, in the form of the events of `sat.dpll`.
    """
    lines = sat.literals_of(formula, variables)
    if len(lines) > clauses:
        raise ValueError(f"A formula must have {clauses} clauses at most.")
    counts = np.zeros((len(lines), 2 * variables), dtype=np.int64)
    for number, line in enumerate(lines):
        np.add.at(counts[number], list(line), 1)
    alive = np.ones(2 * variables, dtype=bool)
    decide, undecide = np.zeros(variables, dtype=bool), np.zeros(variables, dtype=bool)
    states = {name: [] for name in ("alive", "tight", "force", "decide", "undecide")}
    stack = []  # For each level: the state before the guess, and the variable of the guess.
    while True:
        tight = np.zeros(clauses, dtype=np.int64)
        tight[: len(lines)], force = sat_state(counts, alive)
        roles = sat_roles(alive[None], tight[None], force[None], decide[None], undecide[None])
        values = (alive, tight, force, decide, undecide)
        for name, value in zip(states, values, strict=True):
            states[name].append(value.copy())
        decide, undecide = np.zeros_like(decide), np.zeros_like(undecide)
        false = (roles["falsify"][0] > 0) & alive
        if false.any():
            alive &= ~false
        elif not roles["sound"][0, 0]:
            if not stack:
                return None, _stacked(states)
            alive, variable = stack.pop()
            if events is not None:
                events.append(("back", variable))
            undecide[variable] = True
        elif roles["can_branch"][0, 0]:
            variable = int(roles["pick"][0].argmax())
            stack.append((alive.copy(), variable))
            if events is not None:
                events.append(("guess", variable))
            decide[variable] = True
        else:
            return alive[0::2].tolist(), _stacked(states)


def sat_random(count, variables, clauses, seed):
    """Return random states of SAT, in the form of the arguments of `sat_roles`. The numbers of
    `tight` and of `force` are random too: they do not come from a formula.

    In a half of the states, each literal is alive with the share of the state. In the other
    half, two random variables have no value, and each variable before the first of them is
    not free: one of its literals is false, and the other one is alive or false at random. In a
    half of these states, each variable between the two is not free too.
    """
    rng = np.random.default_rng(seed)
    alive = rng.random((count, 2 * variables)) < rng.random((count, 1))
    first, second = _two(rng, count, variables)
    position = np.arange(variables)
    valued = (position < first) | ((position < second) & (rng.random((count, 1)) < 0.5))
    chosen = (position == first) | (position == second)
    false = rng.integers(2, size=(count, variables))
    pairs = alive.reshape(count, variables, 2).copy()
    for side in range(2):
        value = np.where(valued, pairs[:, :, side] & (false != side), pairs[:, :, side])
        pairs[:, :, side] = np.where(chosen, True, value)
    front = (np.arange(count) % 2 == 1)[:, None]
    alive = np.where(front, pairs.reshape(count, 2 * variables), alive)
    tight = rng.integers(1, 3, size=(count, clauses)) * _some(rng, count, clauses)
    force = rng.integers(1, 4, size=alive.shape) * _some(rng, count, 2 * variables)
    guess = np.zeros((2, count, variables), dtype=bool)
    for kind in range(2):
        some = np.flatnonzero(rng.random(count) < 0.3)
        guess[kind, some, rng.integers(variables, size=len(some))] = True
    names = ("alive", "tight", "force", "decide", "undecide")
    return dict(zip(names, (alive, tight, force, *guess), strict=True))


# ---- The examples of a task --------------------------------------------------------------------


def roles_of(task, states, sizes, chunk=20_000):
    """Return the roles of a task in some states: a table (states, neurons) for each role.

    `states` has the arguments of the role function of the task, as `sudoku_random`, `maze_random`
    and `sat_random` give them. `sizes` has what the function needs more: the order of a
    Sudoku, or the rows and the columns of a maze.
    """
    function = {"sudoku": sudoku_roles, "maze": maze_roles, "sat": sat_roles}[task]
    count = len(next(iter(states.values())))
    parts = []
    for begin in range(0, max(count, 1), chunk):
        part = {name: value[begin : begin + chunk] for name, value in states.items()}
        parts.append(function(**part, **sizes))
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def joined(*sets):
    """Return some sets of states of one task as one set."""
    return {name: np.concatenate([part[name] for part in sets]) for name in sets[0]}


def practice(task, block, size, count, seed):
    """Return the roles of `count` practice examples of a block, or None if it has none.

    A practice example has made-up values of the source neurons, and the value that the rule
    of the program gives for them. Most practice examples are the values of no state of a
    search. See `sudoku_picks`, `sudoku_digits` and `maze_places`.
    """
    if not block.practice:
        return None
    if task == "sudoku":
        make = {"picks": sudoku_picks, "digits": sudoku_digits}[block.practice]
        return make(count, size.order, seed)
    return maze_places(count, size.rows, size.columns, seed)


def examples(block, roles):
    """Return the inputs (examples, sources) and the targets (examples, neurons) of a block.

    The last input of a block with `bias` is the neuron `on`, which is 1.
    """
    inputs = [roles[name] for name in block.sources]
    if block.bias:
        inputs.append(np.ones((len(inputs[0]), 1), dtype=np.int8))
    targets = [roles[block.value or name] for name in block.targets]
    return np.concatenate(inputs, axis=1), np.concatenate(targets, axis=1)


def problems(task, size, count, seed):
    """Return made-up problems of a task for the training, for a model with the sizes `size`
    (a `shared.Sizes`).

    - Sudoku: the puzzles of `sudoku_puzzles`.
    - The maze: mazes with random walls in the full grid, mazes with random walls in a smaller
      grid, and mazes of corridors. A smaller maze is in the corner of the grid with walls
      around it.
    - SAT: formulas with 3 literals in a clause and formulas with clauses of 0 to 4 literals,
      for a random number of the variables of the model.

    The problems are made up: no puzzle is from the dataset, and the seeds are not the seeds
    of the sets of `maze.SETS` and `sat.SETS`. A made-up problem can still be equal to a
    problem of the comparison. This is so for some short formulas: the empty formula is in
    both. `trained_report.overlap_text` counts these problems.
    """
    rng = np.random.default_rng(seed)
    if task == "sudoku":
        return list(sudoku_puzzles(count, size.order, seed)[0])
    result = []
    for number in range(count):
        own = int(rng.integers(2**31))
        if task == "maze":
            rows, columns = size.rows, size.columns
            if number % 3:
                rows, columns = int(rng.integers(1, rows + 1)), int(rng.integers(1, columns + 1))
            odd = (rows - 1) | 1, (columns - 1) | 1
            if number % 3 == 2 and min(odd) >= 3 and max(odd) >= 5:
                grid = maze.corridor_mazes(1, *odd, own)[0]
            elif rows * columns >= 2:
                grid = maze.random_mazes(1, rows, columns, own)[0]
            else:
                grid = maze.random_mazes(1, size.rows, size.columns, own)[0]
            result.append(maze.fit(grid, size.rows, size.columns))
        else:
            variables = int(rng.integers(1, size.variables + 1))
            most = min(size.clauses, 6 * variables)
            if number % 2 and variables >= 3:
                least = min(most, 2 * variables)
                result.append(sat.random_formulas(1, variables, least, most, own)[0])
            else:
                result.append(sat.mixed_formulas(1, variables, 0, most, own)[0])
    return result


def search_states(task, size, count, seed, keep=48, directions=maze.DIRECTIONS):
    """Return states of the searches of `count` made-up problems of a task. A search gives
    `keep` of its states at most, at random: a long search does not fill the set.
    `directions` is the order of the directions of the searches of the maze."""
    rng, directions = np.random.default_rng(seed + 1), tuple(directions)
    sets = []
    for problem in problems(task, size, count, seed):
        if task == "sudoku":
            _, states = sudoku_steps(problem, size.order)
        elif task == "maze":
            _, states = maze_steps(problem, directions=directions)
        else:
            _, states = sat_steps(problem, size.variables, size.clauses)
        steps = len(next(iter(states.values())))
        if steps > keep:
            chosen = np.sort(rng.choice(steps, size=keep, replace=False))
            states = {name: value[chosen] for name, value in states.items()}
        sets.append(states)
    return joined(*sets)


def random_states(task, size, count, seed):
    """Return `count` random states of a task (see `sudoku_random`, `maze_random` and
    `sat_random`)."""
    if task == "sudoku":
        return sudoku_random(count, size.order, seed)
    if task == "maze":
        return maze_random(count, size.rows, size.columns, seed)
    return sat_random(count, size.variables, size.clauses, seed)


def _sizes(task, size):
    """Return the sizes that the role function of a task needs (see `roles_of`)."""
    more = {"sudoku": {"order": size.order}, "maze": {"rows": size.rows, "columns": size.columns}}
    return more.get(task, {})


def task_roles(task, size, searches, random, seed):
    """Return the roles of a task in the states of `searches` made-up problems and in `random`
    random states."""
    states = search_states(task, size, searches, seed)
    if random:
        states = joined(states, random_states(task, size, random, seed + 2))
    return roles_of(task, states, _sizes(task, size))


# ---- The training ------------------------------------------------------------------------------


def _device(device):
    import torch

    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def learn(
    inputs,
    targets,
    linear,
    steps=3000,
    batch=4096,
    rate=0.02,
    cost=1e-4,
    check=250,
    patience=6,
    seed=0,
    device=None,
):
    """Return the weights (neurons, sources) of a block as whole numbers.

    The training is gradient descent (Adam) from weights of 0. z = w @ s is the sum of a
    neuron, before relu. The loss of an example is the squared error of z. For a positive
    target, each difference between z and the target is an error. For a target of 0, only a z
    above 0 is an error: relu makes each other z right. For a block with `linear`, the target
    is a sum with no relu, and each difference is an error.

    The training has two parts:

    1. The weights are fractions, for `steps` steps. `cost` is the cost of the size of each
       weight: it makes a weight 0 if the examples do not need it. The rate of the steps
       goes down to 0.
    2. The model needs whole numbers. The loss now uses the rounded weights, and the gradient
       goes to the weights before the rounding. There is no cost. This part stops when the
       rounded weights give each example exactly, or after `patience` times `steps` steps.

    Some cases of a rule are in few examples, and a step with random examples learns them
    slowly. Thus the training looks at its mistakes: each `check` steps, it finds the examples
    that the rounded weights get wrong. A half of each batch then comes from these examples.
    """
    import torch

    device = _device(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    inputs = torch.as_tensor(inputs, device=device)
    targets = torch.as_tensor(targets, device=device)
    weights = torch.zeros((targets.shape[1], inputs.shape[1]), device=device, requires_grad=True)
    for whole in (False, True):
        optimizer = torch.optim.Adam([weights], lr=rate)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
        mistakes = torch.zeros(0, dtype=torch.int64, device=device)
        for step in range(patience * steps if whole else steps):
            if step % check == 0 and (step or whole):
                counts = _mistakes(weights.detach().round(), inputs, targets, linear)
                mistakes = torch.nonzero(counts).ravel()
                if whole and not len(mistakes):
                    break
            index = torch.randint(len(inputs), (batch,), device=device, generator=generator)
            if len(mistakes):
                size = (batch // 2,)
                hard = torch.randint(len(mistakes), size, device=device, generator=generator)
                index[: batch // 2] = mistakes[hard]
            used = weights + (weights.round() - weights).detach() if whole else weights
            goal = targets[index].float()
            x = inputs[index].float() @ used.T
            error = x - goal if linear else torch.where(goal > 0, x - goal, torch.relu(x))
            loss = (error**2).sum() / batch
            if not whole:
                loss = loss + cost * weights.abs().sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if not whole:
                schedule.step()
    return weights.detach().round().cpu().numpy().astype(np.int64)


def _mistakes(weights, inputs, targets, linear, chunk=16_384):
    """Return for each example how many of its targets the weights do not give exactly, as a
    tensor. The arguments are tensors on one device."""
    import torch

    counts = []
    for begin in range(0, len(inputs), chunk):
        x = inputs[begin : begin + chunk].float() @ weights.T
        goal = targets[begin : begin + chunk].float()
        counts.append(((x if linear else torch.relu(x)) != goal).sum(dim=1))
    return torch.cat(counts) if counts else torch.zeros(0, dtype=torch.int64, device=weights.device)


def wrong(weights, inputs, targets, linear, device=None, part=65_536):
    """Return the number of examples for which the weights do not give each target exactly,
    and the number of wrong targets.

    The examples go to the device `part` at a time: a set can be larger than the memory of the
    device. The check uses numbers of the type float32. They are exact for whole numbers below
    2**24. If a sum can be larger, there is no exact check, and this is a ValueError.
    """
    import torch

    device = _device(device)
    weights = np.asarray(weights)
    size = int(np.abs(weights).sum(axis=1).max(initial=0))
    weights = torch.as_tensor(weights, device=device).float()
    examples = values = 0
    for begin in range(0, len(inputs), part):
        chosen = np.asarray(inputs[begin : begin + part])
        if size * max(int(chosen.max(initial=0)), -int(chosen.min(initial=0))) >= 2**24:
            raise ValueError("The numbers are too large for an exact check.")
        counts = _mistakes(
            weights,
            torch.as_tensor(chosen, device=device),
            torch.as_tensor(np.asarray(targets[begin : begin + part]), device=device),
            linear,
        )
        examples += int((counts > 0).sum())
        values += int(counts.sum())
    return examples, values


def _practice_examples(task, block, size, count, seed):
    """Return `count` practice examples of a block as inputs and targets, or None if the
    block has none."""
    more = practice(task, block, size, count, seed) if count else None
    return None if more is None else examples(block, more)


def _block_examples(task, block, size, roles, count, seed):
    """Return the examples of a block: the ones of the states, and `count` practice examples
    if the block has some. If they are larger than `MEMORY`, return a random part of them."""
    inputs, targets = examples(block, roles)
    more = _practice_examples(task, block, size, count, seed)
    if more is not None:
        inputs = np.concatenate([inputs, more[0]])
        targets = np.concatenate([targets, more[1]])
    most = MEMORY // (inputs[:1].nbytes + targets[:1].nbytes)
    if len(inputs) > most:
        chosen = np.sort(np.random.default_rng(seed).choice(len(inputs), size=most, replace=False))
        inputs, targets = inputs[chosen], targets[chosen]
    return inputs, targets


def train(
    size,
    tasks=TASKS,
    searches=2000,
    random=100_000,
    practice=100_000,
    seed=0,
    report=None,
    **options,
):
    """Learn the weights of each block of the tasks, for a model with the sizes `size`.

    The examples of a task are the states of `searches` made-up problems and `random` random
    states. Some blocks get `practice` practice examples more. A second set, a fifth as
    large, is the test. It is made in the same way with another seed, and the training does
    not use it. An example of the test can be equal to an example of the training: a small
    problem or a simple state can come up in both sets.

    Return the weights, a dictionary from (task, name of the block) to a table (neurons,
    sources), and the facts of each block: a list of dictionaries with the number of weights
    that are not 0 and the number of wrong examples in the two sets. `options` goes to
    `learn`. `report` is a function that gets each dictionary when it is ready.
    """
    if searches < 1 or random < 0 or practice < 0:
        raise ValueError("A training needs 1 made-up problem or more, and no negative number.")
    learned, facts = {}, []
    for task in tasks:
        number = TASKS.index(task)
        roles = task_roles(task, size, searches, random, seed + 10 * number)
        fresh = task_roles(task, size, max(1, searches // 5), random // 5, seed + 10 * number + 5)
        for place, block in enumerate(BLOCKS[task]):
            start_time = time.monotonic()
            own = seed + 1000 * (number + 1) + 10 * place
            inputs, targets = _block_examples(task, block, size, roles, practice, own)
            weights = learn(inputs, targets, block.linear, seed=seed, **options)
            learned[task, block.name] = weights
            fact = {"task": task, "block": block.name, "neurons": len(weights)}
            fact |= {"sources": weights.shape[1], "weights": int(np.count_nonzero(weights))}
            fact |= {"examples": len(inputs)}
            fact["wrong_examples"], fact["wrong_values"] = wrong(
                weights, inputs, targets, block.linear, options.get("device")
            )
            inputs, targets = _block_examples(task, block, size, fresh, practice // 5, own + 5)
            fact["test_examples"] = len(inputs)
            fact["test_wrong_examples"], fact["test_wrong_values"] = wrong(
                weights, inputs, targets, block.linear, options.get("device")
            )
            fact["seconds"] = round(time.monotonic() - start_time, 1)
            facts.append(fact)
            if report is not None:
                report(fact)
    return learned, facts


# The kinds of examples, and the sets of kinds of the experiment of `kinds`.
KINDS = ("searches", "random", "practice")
SETS = (("searches",), ("searches", "random"), ("searches", "random", "practice"))


def kinds(
    size,
    tasks=TASKS,
    searches=2000,
    random=100_000,
    practice=100_000,
    seed=0,
    report=None,
    **options,
):
    """Train each block with a part of the kinds of examples, and test it on each kind.

    The experiment shows what each kind of example is for. A block is trained with the states
    of searches only, then with the random states too, then with its practice examples too
    (`SETS`). A block with no practice examples has two trainings. Each training is tested on
    examples that no training uses: the states of other searches, other random states, and
    other practice examples. They are made as the test examples of `train`, and each kind is a
    test of its own. An example of a test can be equal to an example of a training.

    Return a dictionary for each training of a block: the kinds of its examples (`with`), the
    number of the examples and how many of them the weights get wrong, and for each kind of
    the test the number of examples and of wrong examples (`tests`). A training with wrong
    examples of its own did not end: it used each of its steps and found no exact weights.
    `options` goes to `learn`. `report` is a function that gets each dictionary when it is
    ready.
    """
    if searches < 1 or random < 5 or practice < 5:
        text = "The experiment needs 1 made-up problem, 5 random states and 5 practice examples"
        raise ValueError(f"{text} or more: a fifth of them is the test.")
    facts = []
    device = options.get("device")
    for task in tasks:
        number = TASKS.index(task)
        first = seed + 10 * number
        states = {
            False: task_roles(task, size, searches, 0, first),
            True: task_roles(task, size, searches, random, first),
        }
        other = random_states(task, size, random // 5, first + 7)
        fresh = {
            "searches": task_roles(task, size, max(1, searches // 5), 0, first + 5),
            "random": roles_of(task, other, _sizes(task, size)),
        }
        for place, block in enumerate(BLOCKS[task]):
            own = seed + 1000 * (number + 1) + 10 * place
            tests = {name: examples(block, roles) for name, roles in fresh.items()}
            more = _practice_examples(task, block, size, practice // 5, own + 5)
            if more is not None:
                tests["practice"] = more
            for chosen in SETS:
                if "practice" in chosen and not block.practice:
                    continue
                count = practice if "practice" in chosen else 0
                roles = states["random" in chosen]
                inputs, targets = _block_examples(task, block, size, roles, count, own)
                weights = learn(inputs, targets, block.linear, seed=seed, **options)
                fact = {"task": task, "block": block.name, "with": list(chosen)}
                fact["examples"] = len(inputs)
                fact["wrong_examples"] = wrong(weights, inputs, targets, block.linear, device)[0]
                fact["tests"] = {}
                for name, (test_inputs, test_targets) in tests.items():
                    count = wrong(weights, test_inputs, test_targets, block.linear, device)[0]
                    fact["tests"][name] = {"examples": len(test_inputs), "wrong_examples": count}
                facts.append(fact)
                if report is not None:
                    report(fact)
    return facts


# ---- The weights in the model ------------------------------------------------------------------


def neurons(model, task, block):
    """Return the numbers of the target neurons and of the source neurons of a block in a model
    for three tasks. The last source of a block with `bias` is the neuron `on` of the task."""
    groups = model.groups
    targets = [groups[f"{task}.{name}"].ravel() for name in block.targets]
    sources = [groups[f"{task}.{name}"].ravel() for name in block.sources]
    if block.bias:
        sources.append(groups[f"{task}.on"].ravel())
    return np.concatenate(targets), np.concatenate(sources)


def _edges(model, targets, sources):
    """Return which edges of gx go from a source to a target, and the place of each end."""
    row = np.full(model.count, -1, dtype=np.int64)
    row[targets] = np.arange(len(targets))
    column = np.full(model.count, -1, dtype=np.int64)
    column[sources] = np.arange(len(sources))
    inside = (row[model.gx_target] >= 0) & (column[model.gx_source] >= 0)
    return inside, row[model.gx_target[inside]], column[model.gx_source[inside]]


def hand(model, task, block):
    """Return the hand-written weights (neurons, sources) of a block of a model."""
    targets, sources = neurons(model, task, block)
    inside, rows, columns = _edges(model, targets, sources)
    weights = np.zeros((len(targets), len(sources)), dtype=np.int64)
    weights[rows, columns] = model.gx_weight[inside]
    return weights


def other_inputs(model, task, block):
    """Return the number of edges of gx to the neurons of a block from a neuron that is no
    source of the block. They stay written by hand."""
    targets, sources = neurons(model, task, block)
    inside, _, _ = _edges(model, targets, np.arange(model.count))
    return int(inside.sum() - _edges(model, targets, sources)[0].sum())


def wire(model, learned):
    """Return the model with the learned weights in the place of the hand-written ones.

    `learned` has the weights (neurons, sources) of blocks: a dictionary from (task, name of
    the block) to a table of whole numbers, or to a `graph.Sparse`. Each edge of gx from a
    source of a block to one of its neurons leaves the model, and each learned weight that is
    not 0 becomes an edge. A block of the net of `relayed.py` (`NET`) is for a model that has
    the neurons of this net: for another model it is a `ValueError`. So is a block of
    `NO_NET` for a model with this net: its neurons `branch` and `can_branch` have other
    inputs, and the weights of such a block would come on top of them.
    """
    keep = np.ones(len(model.gx_weight), dtype=bool)
    first, second, weight = [], [], []
    for (task, name), weights in learned.items():
        block = block_of(task, name)
        if task == "sudoku" and name in NO_NET and "sudoku.count_cause" in model.groups:
            raise ValueError(f"A model with the net of `relayed.py` has no block {name}.")
        groups = [f"{task}.{one}" for one in block.targets + block.sources]
        missing = [one for one in groups if one not in model.groups]
        if missing:
            raise ValueError(f"The model has no group {missing[0]} for the block {name}.")
        targets, sources = neurons(model, task, block)
        if np.shape(weights) != (len(targets), len(sources)):
            raise ValueError(f"The weights of the block {name} of {task} have a wrong form.")
        keep &= ~_edges(model, targets, sources)[0]
        if isinstance(weights, graph.Sparse):
            rows, columns, values = weights.rows, weights.columns, weights.values
        else:
            rows, columns = np.nonzero(weights)
            values = np.asarray(weights)[rows, columns]
        first.append(targets[rows])
        second.append(sources[columns])
        weight.append(values.astype(np.int64))
    first.append(model.gx_target[keep])
    second.append(model.gx_source[keep])
    weight.append(model.gx_weight[keep])
    error = "An edge names a neuron that the model has not."
    gx = graph._coalesce(first, second, weight, model.count, model.count, error)
    names = ("gx_target", "gx_source", "gx_weight")
    return dataclasses.replace(model, **dict(zip(names, gx, strict=True)))


# ---- The weights file and the script -----------------------------------------------------------


def key(task, size):
    """Return the name of the weights of a task in a store, for a model with the sizes `size`.
    The weights of a task depend on the sizes of this task only."""
    if task == "sudoku":
        return f"sudoku-{size.order}"
    if task == "maze":
        return f"maze-{size.rows}x{size.columns}"
    return f"sat-{size.variables}x{size.clauses}"


def save(path, store):
    """Write a store of weights to a file.

    A store is a dictionary from the name of `key` to the weights of the blocks of the task: a
    dictionary from the name of a block to a table (neurons, sources), or to a `graph.Sparse`.
    The file has the place and the value of each weight that is not 0.
    """
    arrays = {}
    for name, blocks in store.items():
        for block, weights in blocks.items():
            if isinstance(weights, graph.Sparse):
                rows, columns, values = weights.rows, weights.columns, weights.values
            else:
                rows, columns = np.nonzero(weights)
                values = weights[rows, columns]
            arrays[f"{name}/{block}/shape"] = np.array(weights.shape, dtype=np.int64)
            # 32 bits for the places, if each place of the table fits into them.
            kind = np.int32 if max(weights.shape) <= 2**31 else np.int64
            arrays[f"{name}/{block}/rows"] = rows.astype(kind)
            arrays[f"{name}/{block}/columns"] = columns.astype(kind)
            arrays[f"{name}/{block}/values"] = values.astype(np.int64)
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # An open file keeps the name: with a name, numpy adds `.npz` to a name without it.
    with open(path, "wb") as file:
        np.savez_compressed(file, **arrays)


def load(path):
    """Return the store of weights of a file of `save`. The table of a block of the net of
    `relayed.py` (`NET`) is a `graph.Sparse`, and each other table has each of its numbers."""
    store = {}
    sparse = {block.name for block in NET}
    with np.load(path) as data:
        for name in data.files:
            if not name.endswith("/shape"):
                continue
            task, block, _ = name.split("/")
            start = name[: -len("shape")]
            shape = tuple(int(one) for one in data[name])
            rows, columns = (data[start + one].astype(np.int64) for one in ("rows", "columns"))
            weights = graph.Sparse.of(shape, [rows], [columns], [data[start + "values"]])
            if not (task.startswith("sudoku-") and block in sparse):
                weights = weights.dense()
            store.setdefault(task, {})[block] = weights
    return store


def weights_of(store, size, net=False):
    """Return the weights of a store for a model with the sizes `size`, in the form of `wire`.

    The store must have the weights of each task, and each block of the task: with a part of
    the blocks, `wire` would keep the hand-written weights of the other blocks, and a text
    would call them learned. A store with a part of them is a ValueError. With `net`, the
    weights are for a model whose Sudoku has the net of `relayed.py`: the blocks that such a
    model does not have (`NO_NET`) are left out.
    """
    learned = {}
    for task in TASKS:
        name = key(task, size)
        if name not in store:
            raise ValueError(f"There are no trained weights with the name {name}.")
        if set(store[name]) != {block.name for block in BLOCKS[task]}:
            raise ValueError(f"The trained weights {name} do not have each block of the task.")
        for block in BLOCKS[task]:
            if not (net and task == "sudoku" and block.name in NO_NET):
                learned[task, block.name] = store[name][block.name]
    return learned


def trained_model(store, rows, columns, variables, clauses, order=3):
    """Return the model of `shared.build` for these sizes with the learned weights of a store
    in the place of the hand-written ones.

    `weights_of` checks that the store has each block. `shared.sizes` reads the grid of the
    maze from the weights of the block `option`. Weights that do not show this grid are a
    ValueError: the comparison cannot run such a model.
    """
    size = shared.Sizes(order, rows, columns, variables, clauses)
    model = wire(shared.build(rows, columns, variables, clauses, order), weights_of(store, size))
    if shared.sizes(model) != size:
        raise ValueError(
            f"The weights of the block `option` of {key('maze', size)} do not show the grid of "
            "the maze. They are not exact: train them again, with more steps."
        )
    return model


def against_hand(model, task, blocks):
    """Compare the learned weights of the blocks of a task with the hand-written weights of a
    model. Return a dictionary for each block: the number of hand-written weights that are
    not 0, the number of places where the two tables differ, and the number of inputs of the
    neurons of the block that stay written by hand."""
    facts = []
    for block in BLOCKS[task]:
        written = hand(model, task, block)
        fact = {"task": task, "block": block.name, "hand_weights": int(np.count_nonzero(written))}
        fact["differ"] = int((written != blocks[block.name]).sum())
        facts.append(fact | {"other_inputs": other_inputs(model, task, block)})
    return facts


def _line(fact):
    """Return the facts of the training of a block as one line of text."""
    return (
        f"{fact['task']} {fact['block']}: {fact['weights']} weights, "
        f"{fact['wrong_examples']} of {fact['examples']} examples wrong, "
        f"{fact['test_wrong_examples']} of {fact['test_examples']} test examples wrong, "
        f"{fact['seconds']} s"
    )


def _kinds_line(fact):
    """Return the facts of one training of the experiment with the kinds of examples as a
    line of text."""
    tests = ", ".join(
        f"{part['wrong_examples']} of {part['examples']} {name}"
        for name, part in fact["tests"].items()
    )
    used = " + ".join(fact["with"])
    return (
        f"{fact['task']} {fact['block']} with {used}: {fact['wrong_examples']} of "
        f"{fact['examples']} training examples wrong; wrong in the test: {tests}"
    )


def _show(fact):
    print(_line(fact), flush=True)


def _show_kinds(fact):
    print(_kinds_line(fact), flush=True)


def _stored(weights_file, training_file):
    """Return the store of a weights file and the facts of its training, after a check: the
    two files must be for the same weights, and each task of the store must have each of its
    blocks. A file that does not fit is a `shared.WrongArgument`."""
    store = load(weights_file)
    again = "Train the weights again with --train."
    if not training_file.exists():
        text = "The weights file has no file with the facts of its training."
        raise shared.WrongArgument(f"{text} {again}")
    training = json.loads(training_file.read_text())
    if set(training.get("weights", {})) != set(store):
        text = "The file with the facts of the training is not for the weights of the weights file."
        raise shared.WrongArgument(f"{text} {again}")
    for name, blocks in store.items():
        names = {block.name for block in BLOCKS.get(name.split("-")[0], ())}
        if set(blocks) != names:
            text = f"The weights `{name}` of the weights file do not have each block of their task."
            raise shared.WrongArgument(f"{text} {again}")
    return store, training


def _run(arguments):
    """Do the work of the script with the arguments of `main`. A wrong argument is a
    `shared.WrongArgument`."""
    options = {name: getattr(arguments, name) for name in TRAINING}
    if options["searches"] < 1 or options["steps"] < 1:
        raise shared.WrongArgument("--searches and --steps must be 1 or more.")
    if min(options["random"], options["practice"]) < 0:
        raise shared.WrongArgument("--random and --practice must be 0 or more.")
    if arguments.kinds:
        if min(options["random"], options["practice"]) < 5:
            text = "With --kinds, --random and --practice must be 5 or more: a fifth is the test."
            raise shared.WrongArgument(text)
        size = shared.Sizes(3, **shared.BASE)
        result = {"options": options, "sizes": dataclasses.asdict(size)}
        result["blocks"] = kinds(size, report=_show_kinds, **options)
        kinds_file = REPO_DIR / arguments.kinds_file
        kinds_file.parent.mkdir(parents=True, exist_ok=True)
        kinds_file.write_text(json.dumps(result, indent=2) + "\n")
        return
    files = (REPO_DIR / arguments.weights_file, REPO_DIR / arguments.training_file)
    store, training = {}, {"options": options, "weights": {}}
    if files[0].exists() and not arguments.train:
        store, training = _stored(*files)
    # With --train, the new weights go to other files first. They replace the files of the
    # script when the comparison ends: a run that does not end leaves the old files.
    written = files
    if arguments.train:
        written = tuple(path.with_name(path.name + ".new") for path in files)

    def make(rows, columns, variables, clauses, order=3):
        """Return the trained model for these sizes. Train the weights that the store has not."""
        size = shared.Sizes(order, rows, columns, variables, clauses)
        model = shared.build(rows, columns, variables, clauses, order)
        for task in TASKS:
            name = key(task, size)
            if name in store:
                continue
            if training["options"] != options:
                raise shared.WrongArgument(
                    f"The weights file has no weights `{name}`, and its weights were trained "
                    "with other numbers. Give these numbers, or train each weight again with "
                    "--train."
                )
            start_time = time.monotonic()
            learned, facts = train(size, (task,), report=_show, **options)
            store[name] = {block: weights for (_, block), weights in learned.items()}
            for fact, more in zip(facts, against_hand(model, task, store[name]), strict=True):
                fact |= more
            seconds = round(time.monotonic() - start_time)
            training["weights"][name] = {"seconds": seconds, "blocks": facts}
            save(written[0], store)
            written[1].parent.mkdir(parents=True, exist_ok=True)
            written[1].write_text(json.dumps(training, indent=2) + "\n")
        try:
            return trained_model(store, rows, columns, variables, clauses, order)
        except ValueError as error:
            raise shared.WrongArgument(str(error)) from error

    # A model with weights that are not exact can run with no end: each run has a limit.
    summary = shared.compare(arguments, make, shared.ROUNDS)
    if arguments.train:
        for new, final in zip(written, files, strict=True):
            new.replace(final)
    summary_file = REPO_DIR / arguments.summary_file
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = shared.parser(__doc__.split("\n")[0], SUMMARY_FILE)
    parser.add_argument("--weights-file", default=WEIGHTS_FILE)
    parser.add_argument("--training-file", default=TRAINING_FILE)
    help_text = "Train each weight again. The files then have only the weights of this run."
    parser.add_argument("--train", action="store_true", help=help_text)
    help_text = "Only do the experiment with the kinds of examples, and write its file."
    parser.add_argument("--kinds", action="store_true", help=help_text)
    parser.add_argument("--kinds-file", default=KINDS_FILE)
    texts = {
        "searches": "The made-up problems of a task whose searches give states",
        "random": "The random states of a task",
        "practice": "The practice examples of a block",
        "steps": "The steps of the first part of the training of a block",
        "seed": "The seed of the random numbers of the training",
    }
    for name, value in TRAINING.items():
        help_text = f"{texts[name]} ({value})."
        parser.add_argument(f"--{name}", type=int, default=value, help=help_text)
    arguments = parser.parse_args()
    try:
        _run(arguments)
    except shared.WrongArgument as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
