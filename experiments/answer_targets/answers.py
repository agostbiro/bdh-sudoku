"""States of a Sudoku with a target that comes from a puzzle and its answer.

The chain `conflict` of Sudoku says if a state of a search has a conflict. A state says which
digits are still candidates of each cell. In the trainings of `inner.py`, the teacher gives the
target of each state: the rule of the normal program (a cell with no candidate, or a row, a
column or a box with no place for a digit). The targets here use no such rule. They need a
puzzle that has one answer, and the answer:

- A state **fits** the answer if the digit of the answer is a candidate in each cell. The
  answer is then still there: the state has no conflict, and the target of `sound` is 1.
- A state is **inside** the puzzle if each of its candidates is a candidate of the puzzle: a
  cell with a clue has its clue only. A state inside the puzzle that does not fit the answer
  is **dead**: a grid that fits it would be a second answer of the puzzle. The target of
  `sound` is 0.
- A state that is not inside the puzzle and does not fit the answer has no target: another
  grid can fit it.

A dead state does not always show that it is dead. With the candidates 3 and 7 in a cell and
the answer 7, the state with 3 alone is dead, and each cell still has a candidate. So the
dead states are of two kinds:

- An **end** is a state in which no cell has two or more candidates: the search can make no
  guess there. A dead end always shows that it is dead: it has a cell with no candidate, or
  it is a full grid that is not the answer, and such a grid has a digit twice in a row, a
  column or a box, because the puzzle has one answer. The target of a dead end is a normal
  target.
- Each other dead state is a **soft** example (`inner.SOFT`): the training wants its target
  and does not need it.

The states come from two places: random states made from the answer (`random_states`), and
the states of the searches of the normal program (`search_states`). The normal program runs
the search there, with its rules of Sudoku: it gives these states, and no target. The model
with the present rules makes the same states. A training with no state of a search gets
nothing from the normal program.

The answers also give the causes of a conflict (`causes`): the sets of candidates of which
each answer has exactly one. With them, a state has a second target that needs no puzzle:
`sound` is 0 if a cause is 0 in the state, and 1 else (`cause_examples`).

For 16 cells the puzzles are made up (`unique_puzzles`). For 81 cells they are puzzles of
`data/train.csv`, which have one answer each (`dataset_puzzles`). No function reads
`data/test.csv`.
"""

import math

import numpy as np

from bdh_sudoku.backtracking import inner, trained

# The functions that `inner.py` uses too are in the package. The scripts and the tests of the
# tries reach them under the names of this module.
from bdh_sudoku.backtracking.answers import (  # noqa: F401
    TRAIN_FILE,
    alone_states,
    cause_off,
    cause_roles,
    causes,
    dataset_puzzles,
    known_causes,
    marks,
    misfits,
    one_hot,
    puzzles_of,
    random_states,
    solutions,
    unique_puzzles,
)


def candidates(puzzles, grids, side):
    """Return the candidates of each puzzle (puzzles, cells, side): the clue of a cell with a
    clue, and each digit of each other cell."""
    clue = np.asarray(puzzles) > 0
    return np.where(clue[:, :, None], one_hot(grids, side), True)


def search_states(puzzles, grids, order, seed, keep=48):
    """Return states of the searches of the normal program for the puzzles, and the number
    of the puzzle of each state. A search gives `keep` of its states at most, at random, as
    in `trained.search_states`. The program must find the answer of each puzzle."""
    rng = np.random.default_rng(seed)
    states, owners = [], []
    for number, (puzzle, grid) in enumerate(zip(puzzles, grids, strict=True)):
        found, steps = trained.sudoku_steps(puzzle, order)
        if found is None or not np.array_equal(found, grid):
            raise ValueError("The search did not find the answer of a puzzle with one answer.")
        alive = steps["alive"]
        if len(alive) > keep:
            alive = alive[np.sort(rng.choice(len(alive), size=keep, replace=False))]
        states.append(alive)
        owners.append(np.full(len(alive), number))
    return np.concatenate(states), np.concatenate(owners)


def labels(states, owners, puzzles, grids, order):
    """Return what the answer says of each state: `fits`, `inside` and `end` (see the module
    text), each one a table (states,) of True and False."""
    side = order * order
    states = np.asarray(states, dtype=bool)
    fits = np.zeros(len(states), dtype=bool)
    inside = np.zeros(len(states), dtype=bool)
    for begin in range(0, len(states), 100_000):
        piece = slice(begin, begin + 100_000)
        answer, puzzle = np.asarray(grids)[owners[piece]], np.asarray(puzzles)[owners[piece]]
        hot, within = one_hot(answer, side), candidates(puzzle, answer, side)
        fits[piece] = (states[piece] & hot).any(axis=2).all(axis=1)
        inside[piece] = (~states[piece] | within).all(axis=(1, 2))
    end = (states.sum(axis=2) <= 1).all(axis=1)
    return {"fits": fits, "inside": inside, "end": end}


def kinds(facts):
    """Return the kind of each state: "alive" (it fits the answer), "end" (a dead end),
    "soft" (another dead state) or "none" (no target)."""
    kind = np.full(len(facts["fits"]), "none", dtype=object)
    dead = ~facts["fits"] & facts["inside"]
    kind[dead] = "soft"
    kind[dead & facts["end"]] = "end"
    kind[facts["fits"]] = "alive"
    return kind


def examples(states, facts, soft):
    """Return the examples of the chain `conflict` of Sudoku with the targets of the answer:
    the given outputs (the candidates) and the targets (`sound`, and the factor of each
    example under `inner.SOFT`). `soft` is the weight of the squared error of a soft example,
    from 0 to 1: with 0, the examples have no soft example, and with 1 each soft example
    is a normal example. A weight below 1 whose factor is 1 in the numbers of a training
    (float32) is a `ValueError`: the checks could not tell its examples from normal ones. A
    state with no target is no example."""
    if not 0 <= soft <= 1:
        raise ValueError("The weight of a soft example is from 0 to 1.")
    if soft < 1 and np.float32(math.sqrt(soft)) == 1:
        raise ValueError("The weight of a soft example is too near to 1.")
    kind = kinds(facts)
    keep = kind != "none"
    if not soft:
        keep &= kind != "soft"
    factor = np.where(kind == "soft", math.sqrt(soft), 1.0)
    states = np.asarray(states)[keep]
    given = {"cand": states.reshape(len(states), -1).astype(np.float32)}
    targets = {
        "sound": facts["fits"][keep, None].astype(np.float32),
        inner.SOFT: factor[keep, None].astype(np.float32),
    }
    return given, targets


def cause_sites(source, found, width):
    """Return the sites of a chain whose sites are causes, in the form of
    `inner._cause_sites`: the number of a site is the number of its cause, and the kind of a
    given neuron in a site is its number among the neurons of the cause. `source` is the
    name of the given group, with `width` neurons. Causes of more than one size, and a
    neuron in no cause, are a `ValueError`: the sites would not fit the model."""
    if len({len(cause) for cause in found}) != 1:
        raise ValueError("The causes do not have the same number of neurons.")
    members = np.array(found)
    if len(np.unique(members)) < width:
        raise ValueError("A given neuron is in no cause.")
    most = int(np.bincount(members.ravel(), minlength=width).max())
    site = np.full((width, most), -1, dtype=np.int64)
    kind = np.full((width, most), -1, dtype=np.int64)
    filled = np.zeros(width, dtype=np.int64)
    for number, cause in enumerate(members):
        site[cause, filled[cause]] = number
        kind[cause, filled[cause]] = np.arange(len(cause))
        filled[cause] += 1
    return inner.Sites(np.arange(len(members))[:, None], {source: site}, {source: kind})


def cause_examples(states, found, order):
    """Return the examples of the chain `conflict` of Sudoku with the targets of the causes:
    the target of `sound` is 0 if a cause is 0 in the state, and 1 else. Each state is an
    example, and the states of `alone_states` come after them. No example is soft."""
    side = order * order
    states = np.asarray(states).reshape(len(states), -1)
    alone, off = alone_states(found, side * side * side)
    states = np.concatenate([states.astype(bool), alone])
    sound = ~np.concatenate([cause_off(states[: len(states) - len(alone)], found), off])
    given = {"cand": states.astype(np.float32)}
    return given, {"sound": sound[:, None].astype(np.float32)}


def write_states(puzzles, grids, order, random, few, seed):
    """Return states for a training of the chain `writes` with no teacher: `alive`, `recall`
    and `decide` (states, cells, side), as `trained.sudoku_random` gives them.

    `random` states are those of `random_states`, made from the puzzles and their answers,
    with the clues and the guess of `marks`. `few` states are those of `inner.sudoku_few`:
    random candidates, few of them, with random clues and guesses. No state comes from a
    search, and no rule of Sudoku makes one."""
    alive, _ = random_states(puzzles, grids, order, random, seed)
    recall, decide = marks(len(alive), order, seed + 1)
    sets = [{"alive": alive, "recall": recall, "decide": decide}]
    if few:
        sets.append(inner.sudoku_few(few, order, seed + 2))
    return trained.joined(*sets)


def write_roles(states, found, order):
    """Return the roles that a training of the chain `writes` reads, from the causes of the
    answers: the given groups `cand`, `recall` and `decide` of the states, the given group
    `naked` and the targets `causes` of `cause_roles`. `states` has the form of
    `write_states`. Each table has the smallest type of whole numbers that has its numbers,
    as the roles of the teacher have: the examples of 81 cells then fit on a graphics card
    of 16 GiB."""
    flat = {name: np.asarray(table).reshape(len(table), -1) for name, table in states.items()}
    roles = cause_roles(flat["alive"], flat["recall"], flat["decide"], found, order)
    result = {"cand": flat["alive"], "recall": flat["recall"], "decide": flat["decide"]}
    result |= {"naked": roles["naked"], "causes": roles["causes"]}
    return trained._named(result)


def teacher_sound(states, order, part=100_000):
    """Return what the rule of the normal program says of each state: True if the state has
    no conflict. This is for the checks of a result. No training here gets it."""
    states = np.asarray(states, dtype=bool)
    sound = [
        trained.sudoku_roles(states[begin : begin + part], order=order)["sound"][:, 0] > 0
        for begin in range(0, len(states), part)
    ]
    return np.concatenate(sound) if sound else np.zeros(0, dtype=bool)
